# -*- coding: utf-8 -*-
"""
train_virtual_cluster_cohi_proto_adapter.py

Virtual-Cluster Constrained Cortico-Hippocampal Prototype Adapter training script.

Core idea
---------
This script keeps the original one-stage MKG prototype retrieval pipeline:

    image -> frozen CLIP image encoder -> CoHi-ProtoAdapter -> L2-normalized embedding

and adds an open-set routing constraint inspired by virtual task / virtual sample
augmentation. The 42 visually similar disease/pest classes are still grouped into
real confusion communities by the confusion graph. The router is expanded from K
real communities to K+1 outputs. The last output is a virtual cluster that represents
images outside the 42-class training scope.

Training behavior
-----------------
Real 42-class samples:
    - use adapted embeddings for prototype retrieval;
    - optimize prototype CE, weighted SupCon, confusing-neighbor ranking, and real
      community route supervision.

Virtual samples:
    - do not have a disease/pest entity label;
    - do not participate in prototype CE, SupCon, or ranking;
    - only supervise the router to choose the virtual cluster;
    - optionally enforce that the adapted embedding remains close to frozen CLIP.

Virtual data can come from:
    1. feature-level manifold mixup in frozen CLIP space, generated inside the
       training loop from real samples;
    2. optional image-level virtual CSV files containing non-42-class disease/pest
       images or strongly augmented proxy images.

Inference behavior
------------------
At inference time, use the router's virtual-cluster score q_virtual. If it is above
an OOD threshold, bypass the adapter and use the frozen CLIP embedding with a frozen
CLIP prototype bank. Otherwise, use the adapted embedding with the adapted prototype
bank.

Expected CSV formats
--------------------
train_csv / val_csv:
    filepath, caption

prototype_csv:
    disease_name, full_path

virtual_train_csv / virtual_val_csv, optional:
    filepath[, caption]
The caption column is ignored for virtual samples. Virtual samples are assigned
entity label -1 and router label virtual_community_id.

confusion_json:
    {
        "class_name_a": ["class_name_b", "class_name_c", ...],
        ...
    }

Example
-------
python train_virtual_cluster_cohi_proto_adapter.py \
  --clip_weights /path/to/ViT-B-16.pt \
  --train_csv /path/to/train.csv \
  --val_csv /path/to/val.csv \
  --prototype_csv /path/to/prototype.csv \
  --confusion_json /path/to/confusion.json \
  --virtual_train_csv /path/to/non_42_or_virtual_train.csv \
  --virtual_val_csv /path/to/non_42_or_virtual_val.csv \
  --virtual_ratio 0.25 \
  --output_dir /path/to/output
"""
import os

import argparse
import csv
import json
import logging
import math
import os
import random
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import clip
except ImportError as exc:
    raise ImportError(
        "The package 'clip' is required. Install OpenAI CLIP or make sure it is available "
        "in your Python environment, as in your previous training script."
    ) from exc


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a virtual-cluster constrained CoHi-ProtoAdapter for one-stage "
            "MKG prototype retrieval."
        )
    )

    # Paths
    parser.add_argument(
        "--clip_weights",
        type=str,
        default='../../weights/ViT-B-16.pt',
        help="Path to CLIP weights, e.g. ViT-B-16.pt.",
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default=(
            'train.csv'
        ),
        help="Real 42-class training query CSV with filepath/caption columns.",
    )
    parser.add_argument(
        "--val_csv",
        type=str,
        default=(
            'val.csv'
        ),
        help="Real 42-class validation query CSV with filepath/caption columns.",
    )
    parser.add_argument(
        "--prototype_csv",
        type=str,
        default='prototype.csv',
        help="Fixed 42-class MKG prototype CSV.",
    )
    parser.add_argument(
        "--confusion_json",
        type=str,
        default="confusion.json",
        help="Visual confusion prior JSON.",
    )
    parser.add_argument(
        "--virtual_train_csv",
        type=str,
        default="",
        help=(
            "Optional CSV for image-level virtual samples. Expected column: filepath. "
            "caption is optional and ignored."
        ),
    )
    parser.add_argument(
        "--virtual_val_csv",
        type=str,
        default="",
        help=(
            "Optional validation CSV for virtual/OOD proxy samples. Expected column: filepath. "
            "caption is optional and ignored."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            'train_output'
        ),
    )

    # Data
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--proto_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=32)
    parser.add_argument(
        "--virtual_ratio",  # 训练时虚拟样本占真实样本比例。决定每个 batch 中虚拟样本数量。
        type=float,
        default=0.25,
        help=(
            "Virtual/real ratio. For feature mixup, n_virtual ~= n_real * virtual_ratio. "
            "For virtual_train_csv, the mixed dataset contains roughly this many virtual "
            "samples per real sample."
        ),
    )
    parser.add_argument(
        "--virtual_val_ratio",  # 验证时虚拟样本占比
        type=float,
        default=0.50,
        help="Virtual/real ratio for virtual_val_csv when building the validation dataset.",
    )

    # Optimization
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.98)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--precision", type=str, default="amp", choices=["amp", "fp32"])
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["cosine", "none"])
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)

    # CoHi-ProtoAdapter architecture
    parser.add_argument("--cortical_bottleneck", type=int, default=64)
    parser.add_argument(
        "--shared_bottleneck",  # 已废弃
        type=int,
        default=256,
        help="Deprecated compatibility argument. The shared adapter is not used.",
    )
    parser.add_argument("--expert_bottleneck", type=int, default=128)
    parser.add_argument("--router_hidden", type=int, default=256)
    parser.add_argument("--router_topk", type=int, default=1)
    parser.add_argument("--router_temperature", type=float, default=1.0)
    parser.add_argument("--cortical_scale_init", type=float, default=0.02)
    parser.add_argument("--hippocampal_scale_init", type=float, default=0.10)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--use_sparse_real_expert_fusion",  # --use_sparse_real_expert_fusion：是否只融合top-k 实际专家，虚拟簇不参与。
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "If true, use top-k sparse routing over the real experts only. The virtual "
            "router output is never used as an expert."
        ),
    )

    # Main losses for real samples
    parser.add_argument("--lambda_ce", type=float, default=0.5)
    parser.add_argument("--lambda_sup", type=float, default=1.0)
    parser.add_argument("--lambda_rank", type=float, default=1.0)

    # Auxiliary losses
    parser.add_argument("--lambda_route", type=float, default=0.2)
    parser.add_argument("--lambda_align", type=float, default=0.5)
    parser.add_argument("--lambda_router_balance", type=float, default=0.0)

    # Virtual-cluster losses
    parser.add_argument("--lambda_virtual_route", type=float, default=0.2)  # --lambda_virtual_route：虚拟样本路由损失权重。
    parser.add_argument("--lambda_virtual_margin", type=float, default=0.05)  # --lambda_virtual_margin: 虚拟 margin 损失权重。
    parser.add_argument(
        "--lambda_virtual_id",  # 虚拟样本身份对齐损失权重（可选)。
        type=float,
        default=0.0,
        help=(
            "Optional identity loss on virtual samples: 1 - cos(z_adapt, z_frozen). "
            "Default 0 keeps virtual samples router-only."
        ),
    )
    parser.add_argument("--virtual_margin_delta", type=float, default=1.0)  # --virtual_margin_delta：margin 损失阈值
    parser.add_argument(  # --virtual_start_epoch：从哪一轮开始启用虚拟簇损失。
        "--virtual_start_epoch",
        type=int,
        default=4,
        help="Epoch from which virtual-cluster losses become active.",
    )
    parser.add_argument(
        "--virtual_loss_warmup_epochs",  # --virtual_loss_warmup_epochs：虚拟簇损失线性 warmup 的轮数。
        type=int,
        default=3,
        help="Linearly warm up virtual loss weights after virtual_start_epoch.",
    )

    # Feature-level virtual sample generation
    parser.add_argument(
        "--use_feature_virtual_mixup",  # --use_feature_virtual_mixup：是否在 frozen CLIP 特征空间做 mixup。
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate virtual samples by manifold mixup in frozen CLIP feature space.",
    )
    parser.add_argument("--virtual_mix_beta", type=float, default=0.5)  # --virtual_mix_beta：Beta 分布参数，用于生成mix比例。
    parser.add_argument(
        "--virtual_pair_mode",  # --virtual_pair_mode：选择配对策略（不同社区/不同类别/任意)。
        type=str,
        default="different_community",
        choices=["different_community", "different_class", "any"],
        help="Pairing rule for feature-level virtual mixup.",
    )
    parser.add_argument("--min_virtual_per_batch", type=int, default=1)  # --min_virtual_per_batch：每个 batch 最少虚拟样本数。

    # Loss hyperparameters
    parser.add_argument("--proto_logit_scale", type=float, default=30.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--hard_neg_weight", type=float, default=2.0)
    parser.add_argument("--rank_margin", type=float, default=0.05)

    # Inference / path selection parameters saved into checkpoints
    parser.add_argument(
        "--ood_threshold",  # --ood_threshold：虚拟簇概率阈值，高于该值使用frozen CLIP fallback。
        type=float,
        default=0.50,
        help="Use frozen CLIP fallback path if q_virtual >= this threshold.",
    )
    parser.add_argument(
        "--ood_margin_threshold",  # --ood_margin_threshold：margin 阈值（虛拟簇概率vs最大真实簇概率)。
        type=float,
        default=0.0,
        help=(
            "Optional margin rule. Use frozen CLIP fallback if "
            "q_virtual - max(q_real) >= this threshold."
        ),
    )
    parser.add_argument(
        "--save_final_proto_banks",  # --save_final_proto_banks：是否保存最终 adapted 和 frozen 原型库
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save final adapted and frozen CLIP prototype banks at the end of training.",
    )

    # Training stage schedule
    parser.add_argument(
        "--stage1_epochs",
        type=int,
        default=3,
        help="Epochs for global stabilization. Rank/SupCon/Route can be disabled or weakened here.",
    )
    parser.add_argument(
        "--stage2_epochs",
        type=int,
        default=5,
        help="After stage1, community specialization runs until this many epochs before rank refinement.",
    )
    parser.add_argument(
        "--disable_rank_before_stage3",
        action="store_true",
        help="If set, rank loss is disabled until epoch > stage1_epochs + stage2_epochs.",
    )
    parser.add_argument(
        "--disable_supcon_in_stage1",
        action="store_true",
        help="If set, SupCon loss is disabled in the first stage.",
    )
    parser.add_argument(
        "--disable_route_in_stage1",
        action="store_true",
        help="If set, route loss is disabled in the first stage.",
    )

    # Metaplasticity-inspired gradient modulation
    parser.add_argument("--use_metaplasticity", action="store_true")
    parser.add_argument("--meta_m", type=float, default=1.0, help="Strength m in exp(-m * |w|).")
    parser.add_argument("--meta_start_epoch", type=int, default=1)
    parser.add_argument(
        "--meta_modules",
        type=str,
        default="experts,router,vector_gate,cortical_branch",
        help="Comma-separated module keywords whose gradients are modulated.",
    )

    # Saving and logging
    parser.add_argument("--save_frequency", type=int, default=50)
    parser.add_argument("--log_interval", type=int, default=50)

    parser.add_argument("--device",default='auto')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Reproducibility and logging
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(output_dir: Path) -> Tuple[logging.Logger, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("virtual_cluster_cohi_proto_adapter")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_file


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    scheduler_type: str,
) -> Optional[torch.optim.lr_scheduler.LambdaLR]:
    if scheduler_type == "none":
        return None

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def get_autocast(device: torch.device, precision: str):
    enabled = precision == "amp" and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return lambda: torch.amp.autocast(device_type="cuda", enabled=enabled)
    return lambda: torch.cuda.amp.autocast(enabled=enabled)


def get_grad_scaler(device: torch.device, precision: str):
    enabled = precision == "amp" and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class QueryDataset(Dataset):
    """Real query image dataset with CSV columns: filepath, caption."""

    def __init__(
        self,
        csv_file: str,
        label2idx: Optional[Dict[str, int]] = None,
        transform: Optional[nn.Module] = None,
        strict_label: bool = True,
    ) -> None:
        self.csv_file = csv_file
        self.transform = transform
        self.samples: List[Tuple[str, int, str]] = []

        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CSV file does not exist: {csv_file}")

        raw_samples: List[Tuple[str, str]] = []
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "filepath" not in reader.fieldnames or "caption" not in reader.fieldnames:
                raise ValueError(f"{csv_file} must contain columns: filepath, caption. Got: {reader.fieldnames}")
            for row in reader:
                path = row["filepath"].strip()
                label = row["caption"].strip()
                if path and label:
                    raw_samples.append((path, label))

        if label2idx is None:
            labels = sorted({label for _, label in raw_samples})
            self.label2idx = {label: idx for idx, label in enumerate(labels)}
        else:
            self.label2idx = dict(label2idx)

        skipped = 0
        for path, label in raw_samples:
            if label not in self.label2idx:
                if strict_label:
                    raise ValueError(f"Label '{label}' is not in label2idx.")
                skipped += 1
                continue
            self.samples.append((path, self.label2idx[label], label))

        self.idx2label = {v: k for k, v in self.label2idx.items()}
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_idx, _ = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label_idx, path, False


class VirtualImageDataset(Dataset):
    """Image-level virtual/OOD proxy dataset. Only filepath is required."""

    def __init__(self, csv_file: str, transform: Optional[nn.Module] = None) -> None:
        self.csv_file = csv_file
        self.transform = transform
        self.samples: List[str] = []

        if not csv_file:
            raise ValueError("csv_file must be non-empty for VirtualImageDataset.")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Virtual CSV file does not exist: {csv_file}")

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "filepath" not in reader.fieldnames:
                raise ValueError(f"{csv_file} must contain at least the column: filepath. Got: {reader.fieldnames}")
            for row in reader:
                path = row["filepath"].strip()
                if path:
                    self.samples.append(path)

        if len(self.samples) == 0:
            raise RuntimeError(f"No virtual samples found in {csv_file}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, -1, path, True


class MixedRealVirtualDataset(Dataset):
    """
    A simple mixed dataset that appends a configurable number of virtual-image slots
    to the real dataset. Feature-level virtual mixup is generated separately in the
    training loop.
    功能：在真实样本数据集上附加一定数量的虚拟图像槽位，用于训练虚拟簇。
    注意：特征级虚拟mixup不在这里生成，而是在训练循环中动态生成。
    """

    def __init__(self, real_dataset: QueryDataset, virtual_dataset: Optional[VirtualImageDataset], virtual_ratio: float) -> None:
        self.real_dataset = real_dataset
        self.virtual_dataset = virtual_dataset
        self.virtual_ratio = max(0.0, float(virtual_ratio))  # virtual_ratio转成浮点数并确保非负
        if self.virtual_dataset is None or self.virtual_ratio <= 0:  # 如果没有提供虚拟数据集，或者虚拟比例小于等于0，则不使用虚拟样本，虚拟槽位数为0。
            self.num_virtual_slots = 0  # 这里只是说不会使用虚拟图片/不会使用42种以外的真实图像作为虚拟数据，事实上，后续仍会用特征生成虚拟样本
        else:
            self.num_virtual_slots = int(round(len(self.real_dataset) * self.virtual_ratio))
            self.num_virtual_slots = max(1, self.num_virtual_slots)

    def __len__(self) -> int:
        return len(self.real_dataset) + self.num_virtual_slots

    def __getitem__(self, idx: int):  # 获取单个样本
        if idx < len(self.real_dataset) or self.num_virtual_slots == 0 or self.virtual_dataset is None:
            return self.real_dataset[idx % len(self.real_dataset)]
        virtual_idx = (idx - len(self.real_dataset)) % len(self.virtual_dataset)
        return self.virtual_dataset[virtual_idx]


class PrototypeDataset(Dataset):
    """Fixed MKG prototype dataset with CSV columns: disease_name, full_path."""

    def __init__(
        self,
        csv_file: str,
        label2idx: Dict[str, int],
        transform: Optional[nn.Module] = None,
        strict_label: bool = True,
    ) -> None:
        self.csv_file = csv_file
        self.transform = transform
        self.label2idx = dict(label2idx)
        self.samples: List[Tuple[str, int, str]] = []

        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Prototype CSV does not exist: {csv_file}")

        skipped = 0
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "disease_name" not in reader.fieldnames or "full_path" not in reader.fieldnames:
                raise ValueError(
                    f"{csv_file} must contain columns: disease_name, full_path. Got: {reader.fieldnames}"
                )
            for row in reader:
                label = row["disease_name"].strip()
                path = row["full_path"].strip()
                if not label or not path:
                    continue
                if label not in self.label2idx:
                    if strict_label:
                        raise ValueError(f"Prototype label '{label}' is not in query label2idx.")
                    skipped += 1
                    continue
                self.samples.append((path, self.label2idx[label], label))

        self.idx2label = {v: k for k, v in self.label2idx.items()}
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_idx, _ = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label_idx, path


def build_transform(image_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size,scale=(0.65,1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomApply([transforms.ColorJitter(.22,.22,.18,.035)],p=.7),
                transforms.RandomGrayscale(p=.06),
                transforms.RandomApply([transforms.GaussianBlur(7,(.1,1.5))],p=.12),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
                transforms.RandomErasing(p=.18,scale=(.02,.12),value=0),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Confusion graph and communities
# ---------------------------------------------------------------------------

def load_confusion_neighbors(
    confusion_json: str,
    label2idx: Dict[str, int],
) -> Dict[int, Set[int]]:
    if not os.path.exists(confusion_json):
        raise FileNotFoundError(f"confusion_json does not exist: {confusion_json}")

    with open(confusion_json, "r", encoding="utf-8") as f:
        raw = json.load(f)

    neighbor_map: Dict[int, Set[int]] = defaultdict(set)
    for label_name, neighbors in raw.items():
        if label_name not in label2idx:
            continue
        src = label2idx[label_name]
        for nb_name in neighbors:
            if nb_name not in label2idx:
                continue
            dst = label2idx[nb_name]
            if src == dst:
                continue
            neighbor_map[src].add(dst)
            neighbor_map[dst].add(src)

    for cid in range(len(label2idx)):
        neighbor_map.setdefault(cid, set())

    return neighbor_map


def build_communities_from_neighbors(
    neighbor_map: Dict[int, Set[int]],
    num_classes: int,
) -> Tuple[Dict[int, int], List[List[int]]]:
    """Connected components of the confusion graph. Singleton classes are retained."""
    visited: Set[int] = set()
    communities: List[List[int]] = []
    class_to_community: Dict[int, int] = {}

    for cid in range(num_classes):
        if cid in visited:
            continue
        queue = deque([cid])
        visited.add(cid)
        comp: List[int] = []
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in neighbor_map.get(u, set()):
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        comp = sorted(comp)
        community_id = len(communities)
        communities.append(comp)
        for cls_id in comp:
            class_to_community[cls_id] = community_id

    return class_to_community, communities


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class BottleneckMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        bottleneck: int,
        dropout: float = 0.0,
        zero_last: bool = False,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )
        if zero_last:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CorticalBranch(nn.Module):
    """A small low-rank residual branch for global calibration."""

    def __init__(self, dim: int, bottleneck: int, scale_init: float = 0.02, dropout: float = 0.0) -> None:
        super().__init__()
        self.proj = BottleneckMLP(dim, bottleneck, dropout=dropout, zero_last=True)
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(scale_init, 1e-6)), dtype=torch.float32))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = self.log_scale.exp().clamp(max=1.0)
        out = self.norm(x + scale * self.proj(x))
        out = F.normalize(out, dim=-1)
        return out, scale.detach()


class Router(nn.Module):
    """Input-conditioned router over real communities plus one virtual cluster."""

    def __init__(
        self,
        dim: int,
        num_outputs: int,
        hidden: int = 256,
        topk: int = 2,
        temperature: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_outputs <= 0:
            raise ValueError("num_outputs must be positive.")
        self.num_outputs = num_outputs
        self.topk = max(1, min(topk, num_outputs))
        self.temperature = max(temperature, 1e-6)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.net(x) / self.temperature
        dense_probs = F.softmax(logits, dim=-1)

        if self.topk < self.num_outputs:
            top_values, top_indices = torch.topk(dense_probs, k=self.topk, dim=-1)
            sparse_probs = torch.zeros_like(dense_probs)
            sparse_probs.scatter_(dim=-1, index=top_indices, src=top_values)
            sparse_probs = sparse_probs / sparse_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            sparse_probs = dense_probs

        return logits, dense_probs, sparse_probs


class CoHiProtoAdapter(nn.Module):
    """
    Cortico-Hippocampal Prototype Adapter with a virtual-cluster router.

    There are K real community experts and K+1 router outputs. The last router
    output is the virtual cluster. It is not an expert and is used only to trigger
    the frozen CLIP fallback path at inference time.这个模型叫Cortico-Hippocampal Prototype Adapter，可以理解为一个带有“皮层分支"和“海马专家分支"的原型检索适配器。
它有:
K个真实社区专家K + 1 个 router 输出
其中前K个router 输出对应真实社区，第K+1个输出是虚拟簇。
关键点是：虚拟簇不是专家。它不会参与特征适配，只用于判断输入是不是OOD∕开集样本。如果router认为样本更像虚拟簇，推理时就绕过Adapter，使用frozen CLIP的原始特征。
    """

    def __init__(
        self,
        clip_model: nn.Module,
        feature_dim: int,
        num_real_communities: int,  # # 真实混淆社区数量，记作K。
        cortical_bottleneck: int = 64,
        expert_bottleneck: int = 128,  # 每个真实社区expert 的瓶颈维度。
        router_hidden: int = 256,  # router 内部隐藏层维度。
        router_topk: int = 1,
        router_temperature: float = 1.0,  # router softmax 的温度参数。
        cortical_scale_init: float = 0.02,  # CorticalBranch残差缩放系数的初始值。
        hippocampal_scale_init: float = 0.10,  # 海马专家残差分支的缩放系数初始值。
        dropout: float = 0.0,
        use_sparse_real_expert_fusion: bool = True,  # 是否使用稀疏真实 expert 融合。如果为True，则只保留 top-k个真实社区expert 的权重，其余 expert权重置零。
    ) -> None:
        super().__init__()
        if num_real_communities <= 0:
            raise ValueError("num_real_communities must be positive.")

        self.clip = clip_model
        self.feature_dim = feature_dim
        self.num_real_communities = num_real_communities  # 保存真实社区数量K。
        self.virtual_community_id = num_real_communities  # 设置虚拟簇的ID。
        self.num_router_outputs = num_real_communities + 1  # router输出总数为:K个真实社区+1个虚拟簇
        self.use_sparse_real_expert_fusion = use_sparse_real_expert_fusion
        self.router_topk = max(1, min(router_topk, num_real_communities))

        self.cortical_branch = CorticalBranch(
            dim=feature_dim,
            bottleneck=cortical_bottleneck,
            scale_init=cortical_scale_init,
            dropout=dropout,
        )

        self.experts = nn.ModuleList(
            [
                BottleneckMLP(
                    dim=feature_dim,
                    bottleneck=expert_bottleneck,
                    dropout=dropout,
                    zero_last=True,
                )
                for _ in range(num_real_communities)
            ]
        )

        self.router = Router(
            dim=feature_dim,
            num_outputs=self.num_router_outputs,  # router 输出维度是K+1。前Κ个输出对应真实社区。最后一个输出对应虚拟簇。
            hidden=router_hidden,
            topk=router_topk,
            temperature=router_temperature,
            dropout=dropout,
        )

        self.vector_gate = nn.Linear(feature_dim, feature_dim)
        nn.init.zeros_(self.vector_gate.weight)  # 把vector_gate的权重初始化为 0。
        nn.init.constant_(self.vector_gate.bias, -2.0)  # 把vector_gate的 bias 初始化为-2。后面会做 sigmoid:  sigmoid(-2) ≈ 0.119  训练一开始expertresidual 只以较小比例进入最终特征。

        self.final_norm = nn.LayerNorm(feature_dim)
        self.hippocampal_log_scale = nn.Parameter(  # 创建一个可训练参数。这个参数表示 hippocampal residual 的缩放因子，不过保存的是 log 形式。使用log 形式的好处是：后面通过exp（）可以保证 scale为正数。
            torch.tensor(math.log(max(hippocampal_scale_init, 1e-6)), dtype=torch.float32)
        )

    def encode_image_frozen(self, image: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.training):
            feat = self.clip.encode_image(image)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.float()

    def _real_expert_probs_from_logits(self, router_logits: torch.Tensor) -> torch.Tensor:  # 这个函数是返回topk个真实expert的融合权重，因为我的是top1，就会返回[0,...,1,...,0]
        real_logits = router_logits[:, : self.num_real_communities]
        real_probs = F.softmax(real_logits, dim=-1)
        if self.use_sparse_real_expert_fusion and self.router_topk < self.num_real_communities:
            top_values, top_indices = torch.topk(real_probs, k=self.router_topk, dim=-1)
            sparse = torch.zeros_like(real_probs)
            sparse.scatter_(dim=-1, index=top_indices, src=top_values)
            real_probs = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return real_probs

    # 原方案：去掉海马分支中的共享适配器，路由器的输入是冻结图像编码器的输出x，专家网络的输入是冻结图像编码器的输出x，门控向量的输入是冻结图像编码器的输出x，最终是皮层分支的输出c和海马分支的输出求和
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    # # 方案改1：去掉海马分支中的共享适配器，路由器的输入是冻结图像编码器的输出x，专家网络的输入是冻结图像编码器的输出x，门控向量的输入是冻结图像编码器的输出x，最终是皮层分支的输出c和海马分支的输出求和
    # # （）
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    # # 方案改2：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出x，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # （）
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }

    # # 方案改3：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出x，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # （）
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    # # 方案改4：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出x，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }

    #
    # # 方案改5：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出x，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }



    # 方案改6：去掉海马分支中的共享适配器，
    # 路由器的输入是冻结图像编码器的输出x，
    # 专家网络的输入是冻结图像编码器的输出c，
    # 门控向量的输入是冻结图像编码器的输出c，
    # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # ()
    def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = F.normalize(frozen_feature.float(), dim=-1)
        c, cortical_scale = self.cortical_branch(x)

        router_logits, route_probs, route_sparse_probs = self.router(x)
        real_route_probs = self._real_expert_probs_from_logits(router_logits)

        expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
        hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)

        # vector_gate = torch.sigmoid(self.vector_gate(x))
        vector_gate = torch.sigmoid(self.vector_gate(c))
        hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
        # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
        z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
        z_adapt = F.normalize(z_adapt, dim=-1)

        q_virtual = route_probs[:, self.virtual_community_id]
        q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values

        return {
            "frozen": x,
            "embedding": z_adapt,
            "adapted_embedding": z_adapt,
            "cortical": c,
            "hippocampal_residual": hippocampal_residual,
            "router_logits": router_logits,
            "route_probs": route_probs,
            "route_sparse_probs": route_sparse_probs,
            "real_route_probs": real_route_probs,
            "vector_gate": vector_gate,
            "cortical_scale": cortical_scale,
            "hippocampal_scale": hippocampal_scale.detach(),
            "q_virtual": q_virtual,
            "q_real_max": q_real_max,
            "router_margin_virtual_vs_real": q_virtual - q_real_max,
        }


    # # 方案改7：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出x，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(x)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    #
    # # 方案改8：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }
    #


    #
    # # 方案改9：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }



    # # 方案改10：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    #
    # # 方案改11：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出x，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    #
    # # 方案改12：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     # vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    # # 方案改13：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出x，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     vector_gate = torch.sigmoid(self.vector_gate(x))
    #     # vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }



    #
    # # 方案改14：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出x和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     # z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }


    # # 方案改15：去掉海马分支中的共享适配器，
    # # 路由器的输入是冻结图像编码器的输出c，
    # # 专家网络的输入是冻结图像编码器的输出c，
    # # 门控向量的输入是冻结图像编码器的输出c，
    # # 最终是冻结图像编码器的输出c和海马分支的输出求和
    # # ()
    # def encode_from_frozen_feature(self, frozen_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
    #     x = F.normalize(frozen_feature.float(), dim=-1)
    #     c, cortical_scale = self.cortical_branch(x)
    #
    #     router_logits, route_probs, route_sparse_probs = self.router(c)
    #     real_route_probs = self._real_expert_probs_from_logits(router_logits)
    #
    #     # expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, K, D]
    #     expert_outputs = torch.stack([expert(c) for expert in self.experts], dim=1)  # [B, K, D]
    #     hippocampal_residual = torch.sum(real_route_probs.unsqueeze(-1) * expert_outputs, dim=1)
    #
    #     # vector_gate = torch.sigmoid(self.vector_gate(x))
    #     vector_gate = torch.sigmoid(self.vector_gate(c))
    #     hippocampal_scale = self.hippocampal_log_scale.exp().clamp(max=1.0)
    #     # z_adapt = self.final_norm(x + hippocampal_scale * vector_gate * hippocampal_residual)
    #     z_adapt = self.final_norm(c + hippocampal_scale * vector_gate * hippocampal_residual)
    #
    #     z_adapt = F.normalize(z_adapt, dim=-1)
    #
    #     q_virtual = route_probs[:, self.virtual_community_id]  # 它表示每个样本属于虚拟簇∕OOD 的概率。
    #     q_real_max = route_probs[:, : self.num_real_communities].max(dim=1).values  # 取每个样本在真实社区中的最大概率。
    #
    #     return {
    #         "frozen": x,
    #         "embedding": z_adapt,
    #         "adapted_embedding": z_adapt,
    #         "cortical": c,
    #         "hippocampal_residual": hippocampal_residual,
    #         "router_logits": router_logits,
    #         "route_probs": route_probs,
    #         "route_sparse_probs": route_sparse_probs,
    #         "real_route_probs": real_route_probs,
    #         "vector_gate": vector_gate,
    #         "cortical_scale": cortical_scale,
    #         "hippocampal_scale": hippocampal_scale.detach(),
    #         "q_virtual": q_virtual,
    #         "q_real_max": q_real_max,
    #         "router_margin_virtual_vs_real": q_virtual - q_real_max,
    #     }




    def encode_image(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.encode_image_frozen(image)
        return self.encode_from_frozen_feature(x)

    @torch.no_grad()
    def encode_image_for_inference(
        self,
        image: torch.Tensor,
        ood_threshold: float = 0.50,
        ood_margin_threshold: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encode_image(image)
        q_virtual = outputs["q_virtual"]
        q_real_max = outputs["q_real_max"]
        fallback_mask = (q_virtual >= ood_threshold) | ((q_virtual - q_real_max) >= ood_margin_threshold)
        selected = torch.where(fallback_mask.unsqueeze(-1), outputs["frozen"], outputs["adapted_embedding"])
        outputs["selected_embedding"] = F.normalize(selected.float(), dim=-1)
        outputs["fallback_mask"] = fallback_mask
        return outputs

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.encode_image(image)


# ---------------------------------------------------------------------------
# Prototype bank and scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_prototype_bank(
    model: CoHiProtoAdapter,
    prototype_dataset: PrototypeDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    bank_type: str = "adapted",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, List[int]]]:
    if bank_type not in {"adapted", "frozen"}:
        raise ValueError("bank_type must be either 'adapted' or 'frozen'.")

    loader = DataLoader(
        prototype_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    proto_features: List[torch.Tensor] = []
    proto_class_ids: List[int] = []
    class_to_proto_indices: Dict[int, List[int]] = defaultdict(list)

    model.eval()
    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        outputs = model.encode_image(images)
        feats = outputs["frozen"] if bank_type == "frozen" else outputs["adapted_embedding"]
        feats = feats.detach()

        for i, label_idx in enumerate(labels.tolist()):
            proto_idx = len(proto_features)
            proto_features.append(feats[i])
            proto_class_ids.append(label_idx)
            class_to_proto_indices[label_idx].append(proto_idx)

    if len(proto_features) == 0:
        raise RuntimeError("No prototype features were built. Please check prototype_csv.")

    proto_feats = torch.stack(proto_features, dim=0).to(device)
    proto_feats = F.normalize(proto_feats.float(), dim=-1)
    proto_class_ids_tensor = torch.tensor(proto_class_ids, dtype=torch.long, device=device)

    return proto_feats, proto_class_ids_tensor, dict(class_to_proto_indices)


def class_logits_from_prototypes(
    features: torch.Tensor,
    proto_feats: torch.Tensor,
    class_to_proto_indices: Dict[int, List[int]],
    num_classes: int,
    logit_scale: float = 30.0,
) -> torch.Tensor:
    features = F.normalize(features.float(), dim=-1)
    proto_feats = F.normalize(proto_feats.float(), dim=-1)
    sim_all = features @ proto_feats.T

    logits: List[torch.Tensor] = []
    for cls_id in range(num_classes):
        idxs = class_to_proto_indices.get(cls_id, [])
        if len(idxs) == 0:
            raise ValueError(f"Class {cls_id} has no prototype in prototype_csv.")
        cls_sim = sim_all[:, idxs].max(dim=1).values
        logits.append(cls_sim)

    return torch.stack(logits, dim=1) * logit_scale


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def zero_loss(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(0.0, device=device, dtype=dtype)


def weighted_supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    neighbor_map: Dict[int, Set[int]],
    temperature: float = 0.07,
    hard_neg_weight: float = 2.0,
) -> torch.Tensor:
    features = F.normalize(features.float(), dim=-1)
    device = features.device
    batch_size = features.size(0)

    if batch_size <= 1:
        return zero_loss(device, features.dtype)

    sim = (features @ features.T) / temperature
    logits_mask = 1.0 - torch.eye(batch_size, device=device, dtype=features.dtype)

    labels_col = labels.view(-1, 1)
    positive_mask = (labels_col == labels_col.T).float() * logits_mask

    neg_weight = torch.ones((batch_size, batch_size), device=device, dtype=features.dtype)
    labels_list = labels.detach().cpu().tolist()
    for i in range(batch_size):
        yi = labels_list[i]
        hard_neighbors = neighbor_map.get(yi, set())
        if not hard_neighbors:
            continue
        for j in range(batch_size):
            if i != j and labels_list[j] in hard_neighbors:
                neg_weight[i, j] = hard_neg_weight

    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(sim) * logits_mask
    weighted_exp = exp_logits * neg_weight

    log_prob = sim - torch.log(weighted_exp.sum(dim=1, keepdim=True).clamp_min(1e-12))

    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if valid.sum() == 0:
        return zero_loss(device, features.dtype)

    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positive_count.clamp_min(1e-12)
    return -mean_log_prob_pos[valid].mean()


def ranking_loss_against_confusing_classes(
    features: torch.Tensor,
    labels: torch.Tensor,
    proto_feats: torch.Tensor,
    class_to_proto_indices: Dict[int, List[int]],
    neighbor_map: Dict[int, Set[int]],
    num_classes: int,
    margin: float = 0.05,
) -> torch.Tensor:
    if features.size(0) == 0:
        return zero_loss(features.device, features.dtype)

    logits = class_logits_from_prototypes(
        features=features,
        proto_feats=proto_feats,
        class_to_proto_indices=class_to_proto_indices,
        num_classes=num_classes,
        logit_scale=1.0,
    )

    losses: List[torch.Tensor] = []
    labels_list = labels.detach().cpu().tolist()

    for i, yi in enumerate(labels_list):
        neighbors = sorted(neighbor_map.get(yi, set()))
        if len(neighbors) == 0:
            continue
        pos_score = logits[i, yi]
        neg_scores = logits[i, neighbors]
        max_neg_score = neg_scores.max()
        losses.append(F.relu(margin - pos_score + max_neg_score))

    if len(losses) == 0:
        return zero_loss(features.device, features.dtype)

    return torch.stack(losses).mean()


def route_supervision_loss(
    router_logits: torch.Tensor,
    labels: torch.Tensor,
    class_to_community: Dict[int, int],
) -> torch.Tensor:
    if labels.numel() == 0:
        return zero_loss(router_logits.device, router_logits.dtype)
    targets = torch.tensor(
        [class_to_community[int(label.item())] for label in labels],
        dtype=torch.long,
        device=labels.device,
    )
    return F.cross_entropy(router_logits.float(), targets)


def virtual_route_supervision_loss(
    router_logits: torch.Tensor,
    virtual_community_id: int,
) -> torch.Tensor:
    if router_logits.size(0) == 0:
        return zero_loss(router_logits.device, router_logits.dtype)  # 如果 batch 中没有虚拟样本（B=0)，返回一个零损失张量，防止报错。
    targets = torch.full(  # 创建目标标签张量targets，长度为 batch 大小，每个元素都是virtual_community_id。
        (router_logits.size(0),),  # • 作用：告诉交叉熵损失，这些样本应该被router 分类到虚拟簇。
        int(virtual_community_id),
        dtype=torch.long,
        device=router_logits.device,
    )
    return F.cross_entropy(router_logits.float(), targets)


def virtual_router_margin_loss(  # 定义一个margin loss，用来让虚拟簇 logits 比真实社区 logits 高至少delta。
    router_logits: torch.Tensor,
    virtual_community_id: int,
    delta: float = 1.0,
) -> torch.Tensor:
    if router_logits.size(0) == 0:  # 如果 batch为空，返回零损失。
        return zero_loss(router_logits.device, router_logits.dtype)
    virtual_logit = router_logits[:, virtual_community_id]  # 提取每个样本虚拟簇的 logit，形状[B]
    real_max = router_logits[:, :virtual_community_id].max(dim=1).values  # •对每个样本，取前K个真实社区的最大logit，形状[B]
    return F.relu(delta - virtual_logit + real_max).mean()


def geometry_alignment_loss(embedding: torch.Tensor, frozen: torch.Tensor) -> torch.Tensor:
    if embedding.size(0) == 0:
        return zero_loss(embedding.device, embedding.dtype)
    embedding = F.normalize(embedding.float(), dim=-1)  # 先把adapted embedding 转成float32：,做L2归一化
    frozen = F.normalize(frozen.float(), dim=-1)  # 对frozenCLIPembedding做同样处理：
    return (1.0 - (embedding * frozen).sum(dim=-1)).mean()


def router_balance_loss(route_probs: torch.Tensor) -> torch.Tensor:
    if route_probs.size(1) <= 1:
        return zero_loss(route_probs.device, route_probs.dtype)
    mean_probs = route_probs.float().mean(dim=0)
    target = torch.full_like(mean_probs, 1.0 / mean_probs.numel())
    return F.mse_loss(mean_probs, target)


def get_epoch_loss_weights(args: argparse.Namespace, epoch: int) -> Dict[str, float]:
    weights = {
        "ce": args.lambda_ce,
        "sup": args.lambda_sup,
        "rank": args.lambda_rank,
        "route": args.lambda_route,
        "align": args.lambda_align,
        "balance": args.lambda_router_balance,
        "virtual_route": args.lambda_virtual_route,
        "virtual_margin": args.lambda_virtual_margin,
        "virtual_id": args.lambda_virtual_id,
    }

    if epoch <= args.stage1_epochs:
        weights["ce"] = max(args.lambda_ce, 0.5)
        if args.disable_supcon_in_stage1:
            weights["sup"] = 0.0
        if args.disable_route_in_stage1:
            weights["route"] = 0.0
        weights["rank"] = 0.0

    rank_start_epoch = args.stage1_epochs + args.stage2_epochs + 1
    if args.disable_rank_before_stage3 and epoch < rank_start_epoch:
        weights["rank"] = 0.0

    if epoch < args.virtual_start_epoch:
        weights["virtual_route"] = 0.0
        weights["virtual_margin"] = 0.0
        weights["virtual_id"] = 0.0
    elif args.virtual_loss_warmup_epochs > 0:
        warmup_progress = (epoch - args.virtual_start_epoch + 1) / max(args.virtual_loss_warmup_epochs, 1)
        warmup = min(max(warmup_progress, 0.0), 1.0)
        weights["virtual_route"] *= warmup
        weights["virtual_margin"] *= warmup
        weights["virtual_id"] *= warmup

    return weights


# ---------------------------------------------------------------------------
# Virtual feature construction
# ---------------------------------------------------------------------------

def generate_virtual_features_from_real_batch(  # 这段函数的作用是：从一个 batch 的真实样本 frozen CLIP特征中，两两随机抽样，然后在特征空间做线性插值，生成“特征级虚拟样本”。
    frozen_features: torch.Tensor,  # 是frozenCLIP编码后的真实样本特征，[n_real, D], n_real是当前batch中真实样本数量, D是clip特征维度
    labels: torch.Tensor,  # 它是这些真实样本对应的类别标签，形状通常是：[n_real]
    class_to_community: Dict[int, int],  # 这是一个字典，表示每个类别属于哪个混淆社区。
    virtual_ratio: float,  # 它控制生成多少个虚拟特征。假设当前 batch 有n_real=128个真实样本，virtual_ratio=0.25，那么大约生成: 128*0.25 = 32个虚拟特征。
    beta: float,  # beta控制混合比例的分布:如果beta=1.θ，混合比例大致均匀分布在0到1。如果beta<1.θ，比如默认的θ.5，更容易采到接近0或1的值，也就是虚拟特征更接近其中一个真实样本。如果beta>1.θ，更容易采到接近0.5 的值，也就是两个特征混得更均匀。
    min_virtual_per_batch: int,  # 表示每个batch至少生成多少个虚拟特征。例如virtual_ratio算出来只有0或1，但你希望至少生成4个，就可以设置这个值。
    pair_mode: str = "different_community",  # 输入参数 pair_mode。它控制两个真实样本如何配对。可选值在脚本参数里有三个："different_community""different_class""any"含义分别是:different_community：尽量选择来自不同混淆社区的两个样本进行混合。different_class：尽量选择不同类别的两个样本进行混合。any：不做限制，随机抽两个样本，可能同类，也可能不同类。
) -> Optional[torch.Tensor]:
    """Generate feature-level virtual samples via manifold mixup in frozen CLIP space."""
    device = frozen_features.device
    n_real = frozen_features.size(0)  # 获取当前真实样本数量。
    if n_real < 2 or virtual_ratio <= 0:  # 判断是否无法生成虚拟特征。两个条件:
        return None

    n_virtual = int(round(n_real * virtual_ratio))  # 根据真实样本数和虚拟比例计算虚拟样本数量。
    n_virtual = max(int(min_virtual_per_batch), n_virtual)  # 确保生成数量不少于min_virtual_per_batch(训练前人设定的参数)。
    if n_virtual <= 0:  # 再次检查虛拟样本数量是否小于等于0。
        return None

    labels_detached = labels.detach().cpu().tolist()  # 把labels从计算图中分离出来，移动到 CPU，并转成 Python list。
    communities = torch.tensor(  # 开始构造一个tensor，用来保存每个样本所属社区。
        [class_to_community[int(y)] for y in labels_detached],
        dtype=torch.long,
        device=device,
    )

    idx_i = torch.randint(0, n_real, (n_virtual,), device=device)  # torch.randint(e，n_real，（n_virtual,)）表示从[e，n_real）中随机采样n_virtual个整数。
    idx_j = torch.randint(0, n_real, (n_virtual,), device=device)

    if pair_mode in {"different_community", "different_class"}:  # 判断是否需要对样本配对施加约束。只有两种模式需要约束:"different_community'"different_class"如果pair_mode="any”，这里不会执行，idx_i和idx_j完全随机。
        labels_device = labels.to(device)  # pair_mode只是尽量以这种方式，而非一定。因为只循环了10次。
        for _ in range(10):  # 为什么需要循环?因为一开始idx_i和idx_j是随机生成的，可能抽到了同社区或同类别样本。代码会找出这些无效 pair，然后重新采样idx_j。最多尝试10次，避免死循环。
            if pair_mode == "different_community":
                invalid = communities[idx_i] == communities[idx_j]  # idx_i和idx_j是一一对应
            else:
                invalid = labels_device[idx_i] == labels_device[idx_j]
            if not bool(invalid.any().item()):  # invalid.any()  只要有一个 True，就表示还有无效 pair。在循环次数没耗尽的情况下，就会重新采样idx_j中无效的数据
                break
            idx_j[invalid] = torch.randint(0, n_real, (int(invalid.sum().item()),), device=device)  # 把无效位置替换成新的随机索引。

    beta = max(float(beta), 1e-6)
    dist = torch.distributions.Beta(beta, beta)  # 创建一个Beta分布。这是一个对称Beta分布:Beta(beta, beta)后面会从这个分布中采样mixup 系数rho。
    rho = dist.sample((n_virtual, 1)).to(device=device, dtype=frozen_features.dtype)  # 从 Beta 分布中采样n_virtual个混合系数。
    virtual_features = rho * frozen_features[idx_i].detach() + (1.0 - rho) * frozen_features[idx_j].detach()  # 这是核心mixup公式。对每一个虚拟样本，取两个真实特征：frozen_features[idx_i]frozen_features[idx_j]然后做线性插值:virtual_feature = rho * feature_i + (1 - rho) * feature_j
    virtual_features = F.normalize(virtual_features.float(), dim=-1)
    return virtual_features


# ---------------------------------------------------------------------------
# Metaplasticity-inspired gradient modulation
# ---------------------------------------------------------------------------

def apply_metaplasticity_to_gradients(
    model: CoHiProtoAdapter,
    meta_m: float,
    module_keywords: Sequence[str],
) -> None:
    keywords = tuple(k.strip() for k in module_keywords if k.strip())
    if not keywords:
        return

    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            if not any(keyword in name for keyword in keywords):
                continue
            factor = torch.exp(-meta_m * param.detach().abs()).to(param.grad.dtype)
            param.grad.mul_(factor)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, ks: Sequence[int] = (1, 5)) -> Dict[str, float]:
    if logits.size(0) == 0:
        return {f"top{k}": 0.0 for k in ks}
    max_k = min(max(ks), logits.size(1))
    _, pred = logits.topk(k=max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(labels.view(1, -1).expand_as(pred))

    result = {}
    for k in ks:
        k = min(k, logits.size(1))
        correct_k = correct[:k].reshape(-1).float().sum(0).item()
        result[f"top{k}"] = correct_k / max(labels.size(0), 1)
    return result


@torch.no_grad()
def confusing_neighbor_mrr(
    logits: torch.Tensor,
    labels: torch.Tensor,
    neighbor_map: Dict[int, Set[int]],
) -> float:
    values: List[float] = []
    labels_list = labels.detach().cpu().tolist()
    for i, yi in enumerate(labels_list):
        candidates = [yi] + sorted(neighbor_map.get(yi, set()))
        if len(candidates) <= 1:
            continue
        candidate_scores = logits[i, candidates]
        order = torch.argsort(candidate_scores, descending=True).detach().cpu().tolist()
        true_position = order.index(0) + 1
        values.append(1.0 / true_position)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


@torch.no_grad()
def route_targets_from_labels(labels: torch.Tensor, class_to_community: Dict[int, int]) -> torch.Tensor:
    return torch.tensor(
        [class_to_community[int(label.item())] for label in labels],
        dtype=torch.long,
        device=labels.device,
    )


@torch.no_grad()
def binary_ood_auroc(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """AUROC with target 1 as OOD/virtual. Returns -1.0 if undefined."""
    scores = scores.detach().float().cpu()
    targets = targets.detach().long().cpu()
    n_pos = int((targets == 1).sum().item())
    n_neg = int((targets == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return -1.0
    order = torch.argsort(scores, descending=False)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=torch.float32)
    sum_pos_ranks = ranks[targets == 1].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / max(n_pos * n_neg, 1)
    return float(auc.item())


@torch.no_grad()
def fpr_at_tpr95(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """FPR when 95% of virtual/OOD samples are accepted. Returns -1.0 if undefined."""
    scores = scores.detach().float().cpu()
    targets = targets.detach().long().cpu()
    pos_scores = scores[targets == 1]
    neg_scores = scores[targets == 0]
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return -1.0
    sorted_pos, _ = torch.sort(pos_scores, descending=True)
    index = min(max(int(math.ceil(0.95 * sorted_pos.numel())) - 1, 0), sorted_pos.numel() - 1)
    threshold = sorted_pos[index]
    fpr = (neg_scores >= threshold).float().mean()
    return float(fpr.item())


# ---------------------------------------------------------------------------
# Train and validate
# ---------------------------------------------------------------------------

def aggregate_weighted_loss(parts: List[Tuple[torch.Tensor, int]], device: torch.device) -> torch.Tensor:
    valid = [(loss, count) for loss, count in parts if count > 0]
    if not valid:
        return zero_loss(device)
    total_count = sum(count for _, count in valid)
    result = sum(loss * (count / total_count) for loss, count in valid)
    return result


def train_one_epoch(
    model: CoHiProtoAdapter,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    scaler,
    device: torch.device,
    epoch: int,
    args: argparse.Namespace,
    logger: logging.Logger,
    proto_feats: torch.Tensor,
    class_to_proto_indices: Dict[int, List[int]],
    neighbor_map: Dict[int, Set[int]],
    class_to_community: Dict[int, int],
    num_classes: int,
) -> Dict[str, float]:
    model.train()
    pre13 = os.environ.get("PRE14") == "1"
    if pre13:
        watch = [model.clip.visual.transformer.resblocks[i].attn.in_proj_weight for i in range(-N14,0)]+[model.vector_gate.weight]
        init13 = [p.detach().clone() for p in watch]
        valid13 = [False]*(N14+1)
    autocast_ctx = get_autocast(device, args.precision)
    ce_criterion = nn.CrossEntropyLoss()
    loss_weights = get_epoch_loss_weights(args, epoch)

    meters = defaultdict(float)
    total_real = 0  # 真实样本总数量
    correct_real = 0  # 分类正确数量
    real_route_total = 0  #
    real_route_correct = 0
    virtual_route_total = 0
    virtual_route_correct = 0
    start_time = time.time()

    for step, (images, labels, _paths, is_virtual) in enumerate(train_loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        is_virtual = is_virtual.to(device, non_blocking=True).bool()  # True表示虚拟样本
        real_mask = (~is_virtual) & (labels >= 0)  # ~是取反，   真实样本掩码（非虚拟且 label >=0)。
        image_virtual_mask = is_virtual | (labels < 0)

        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx():
            outputs = model(images)
            device_loss = outputs["router_logits"].device

            # Real-sample losses.
            if bool(real_mask.any().item()):  # 如果当前 batch 有真实样本，提取它们的 label 和 adapted embedding。
                real_labels = labels[real_mask]
                real_feat = outputs["adapted_embedding"][real_mask]
                logits_proto = class_logits_from_prototypes(
                    features=real_feat,
                    proto_feats=proto_feats,
                    class_to_proto_indices=class_to_proto_indices,
                    num_classes=num_classes,
                    logit_scale=args.proto_logit_scale,
                )
                loss_ce = ce_criterion(logits_proto, real_labels)
                loss_sup = weighted_supervised_contrastive_loss(
                    features=real_feat,
                    labels=real_labels,
                    neighbor_map=neighbor_map,
                    temperature=args.temperature,
                    hard_neg_weight=args.hard_neg_weight,
                )
                loss_rank = ranking_loss_against_confusing_classes(
                    features=real_feat,
                    labels=real_labels,
                    proto_feats=proto_feats,
                    class_to_proto_indices=class_to_proto_indices,
                    neighbor_map=neighbor_map,
                    num_classes=num_classes,
                    margin=args.rank_margin,
                )
                loss_route = route_supervision_loss(
                    outputs["router_logits"][real_mask],
                    real_labels,
                    class_to_community,
                )
                loss_align = geometry_alignment_loss(outputs["adapted_embedding"][real_mask], outputs["frozen"][real_mask].detach())
                loss_balance = router_balance_loss(outputs["route_probs"][real_mask])
            else:
                real_labels = labels.new_empty((0,))
                logits_proto = None
                loss_ce = zero_loss(device_loss)
                loss_sup = zero_loss(device_loss)
                loss_rank = zero_loss(device_loss)
                loss_route = zero_loss(device_loss)
                loss_align = zero_loss(device_loss)
                loss_balance = zero_loss(device_loss)

            # Image-level virtual losses from virtual_train_csv, if any.  # 13.虚拟样本损失初始化    每个元素是（1oss，样本数量），后面会加权平均。
            v_route_parts: List[Tuple[torch.Tensor, int]] = []  # 路由器监督损失
            v_margin_parts: List[Tuple[torch.Tensor, int]] = []  # margin损失
            v_id_parts: List[Tuple[torch.Tensor, int]] = []  # identity对齐损失

            if bool(image_virtual_mask.any().item()):  # 不执行，因为没有用来作为虚拟图像的csv数据
                v_logits_img = outputs["router_logits"][image_virtual_mask]
                v_count_img = int(v_logits_img.size(0))
                v_route_parts.append((virtual_route_supervision_loss(v_logits_img, model.virtual_community_id), v_count_img))
                v_margin_parts.append((virtual_router_margin_loss(v_logits_img, model.virtual_community_id, args.virtual_margin_delta), v_count_img))
                v_id_parts.append(
                    (
                        geometry_alignment_loss(
                            outputs["adapted_embedding"][image_virtual_mask],
                            outputs["frozen"][image_virtual_mask],
                        ),
                        v_count_img,
                    )
                )

            # Feature-level virtual losses generated from real frozen CLIP features.
            feature_virtual_outputs = None
            if (  # 我现在怀疑，前三轮没有运行，是因为权重条件没有达成！
                args.use_feature_virtual_mixup  # 如果启用特征级virtual mixup，且 batch 有真实样本，且虚拟损失权重非零，则生成特征级虚拟样本。
                and bool(real_mask.any().item())
                and loss_weights["virtual_route"] + loss_weights["virtual_margin"] + loss_weights["virtual_id"] > 0   # 第4轮时{'align': 0.0, 'balance': 0.0, 'ce': 0.5, 'rank': 1.0, 'route': 0.2, 'sup': 1.0, 'virtual_id': 0.0, 'virtual_margin': 0.016666666666666666, 'virtual_route': 0.06666666666666667}
            ):
                virtual_features = generate_virtual_features_from_real_batch(
                    frozen_features=outputs["frozen"][real_mask].detach(),
                    labels=labels[real_mask],
                    class_to_community=class_to_community,
                    virtual_ratio=args.virtual_ratio,
                    beta=args.virtual_mix_beta,
                    min_virtual_per_batch=args.min_virtual_per_batch,
                    pair_mode=args.virtual_pair_mode,
                )
                if virtual_features is not None and virtual_features.size(0) > 0:
                    feature_virtual_outputs = model.encode_from_frozen_feature(virtual_features)  # 用adapter对虚拟特征编码
                    v_logits_feat = feature_virtual_outputs["router_logits"]  # 提取 router logits
                    v_count_feat = int(v_logits_feat.size(0))  # 虚拟样本数量
                    v_route_parts.append((virtual_route_supervision_loss(v_logits_feat, model.virtual_community_id), v_count_feat))
                    v_margin_parts.append((virtual_router_margin_loss(v_logits_feat, model.virtual_community_id, args.virtual_margin_delta), v_count_feat))
                    v_id_parts.append(
                        (
                            geometry_alignment_loss(
                                feature_virtual_outputs["adapted_embedding"],
                                feature_virtual_outputs["frozen"],
                            ),
                            v_count_feat,
                        )
                    )

            loss_virtual_route = aggregate_weighted_loss(v_route_parts, device_loss)
            loss_virtual_margin = aggregate_weighted_loss(v_margin_parts, device_loss)
            loss_virtual_id = aggregate_weighted_loss(v_id_parts, device_loss)

            loss = (
                loss_weights["ce"] * loss_ce
                + loss_weights["sup"] * loss_sup
                + loss_weights["rank"] * loss_rank
                + loss_weights["route"] * loss_route
                + loss_weights["align"] * loss_align
                + loss_weights["balance"] * loss_balance
                + loss_weights["virtual_route"] * loss_virtual_route
                + loss_weights["virtual_margin"] * loss_virtual_margin
                + loss_weights["virtual_id"] * loss_virtual_id
            )

        if not loss.requires_grad:
            continue

        scaler.scale(loss).backward()

        if args.use_metaplasticity and epoch >= args.meta_start_epoch:
            scaler.unscale_(optimizer)
            apply_metaplasticity_to_gradients(
                model=model,
                meta_m=args.meta_m,
                module_keywords=args.meta_modules.split(","),
            )

        if pre13:
            assert torch.isfinite(loss).item()
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            for n,p in enumerate(watch):
                valid13[n] |= p.grad is not None and bool(torch.isfinite(p.grad).all() and p.grad.abs().max()>0)
        scaler.step(optimizer)
        scaler.update()
        if pre13 and step in (5,24):
            torch.cuda.synchronize()
            if step==5:
                start13=time.monotonic()
            else:
                speed=19*args.batch_size/(time.monotonic()-start13)
                diff=[(p.detach()-a).abs().max().item() for p,a in zip(watch,init13)]
                cap=torch.cuda.get_device_properties(0).total_memory
                peak=torch.cuda.max_memory_allocated()
                record=dict(speed=speed,grad=valid13,diff=diff,steps=int(optimizer.state[watch[0]]['step']),peak=peak,reserved=torch.cuda.max_memory_reserved(),capacity=cap,ram=ram13(),gpu=torch.cuda.get_device_name(),n=24)
                print(record)
                assert all(valid13) and all(0<v<float('inf') for v in diff)
                assert speed>=30 and peak<cap*.95
                save_json(record,Path("pre14.json"))
                raise SystemExit(0)

        if scheduler is not None:
            scheduler.step()

        # Metrics.
        if bool(real_mask.any().item()) and logits_proto is not None:
            preds = logits_proto.argmax(dim=1)
            batch_total = real_labels.size(0)
            batch_correct = (preds == real_labels).sum().item()
            total_real += batch_total
            correct_real += batch_correct

            real_targets = route_targets_from_labels(real_labels, class_to_community)
            real_route_preds = outputs["router_logits"][real_mask].argmax(dim=1)
            real_route_total += batch_total
            real_route_correct += (real_route_preds == real_targets).sum().item()
        else:
            batch_total = 0
            batch_correct = 0

        if bool(image_virtual_mask.any().item()):
            v_logits_img_det = outputs["router_logits"][image_virtual_mask].detach()
            virtual_route_total += int(v_logits_img_det.size(0))
            virtual_route_correct += (v_logits_img_det.argmax(dim=1) == model.virtual_community_id).sum().item()
        if feature_virtual_outputs is not None:
            v_logits_feat_det = feature_virtual_outputs["router_logits"].detach()
            virtual_route_total += int(v_logits_feat_det.size(0))
            virtual_route_correct += (v_logits_feat_det.argmax(dim=1) == model.virtual_community_id).sum().item()

        meters["loss"] += float(loss.item())
        meters["ce"] += float(loss_ce.item())
        meters["sup"] += float(loss_sup.item())
        meters["rank"] += float(loss_rank.item())
        meters["route"] += float(loss_route.item())
        meters["align"] += float(loss_align.item())
        meters["balance"] += float(loss_balance.item())
        meters["virtual_route"] += float(loss_virtual_route.item())
        meters["virtual_margin"] += float(loss_virtual_margin.item())
        meters["virtual_id"] += float(loss_virtual_id.item())
        meters["gate_mean"] += outputs["vector_gate"].detach().mean().item()
        meters["gate_std"] += outputs["vector_gate"].detach().std().item()
        meters["q_virtual_real"] += outputs["q_virtual"][real_mask].detach().mean().item() if bool(real_mask.any().item()) else 0.0
        meters["route_entropy"] += (
            -(
                outputs["route_probs"].detach().float()
                * torch.log(outputs["route_probs"].detach().float().clamp_min(1e-12))
            )
            .sum(dim=1)
            .mean()
            .item()
        )

        if step % args.log_interval == 0 or step == len(train_loader):
            lr = optimizer.param_groups[0]["lr"]
            real_acc = correct_real / max(total_real, 1)
            real_route_acc = real_route_correct / max(real_route_total, 1)
            virtual_route_acc = virtual_route_correct / max(virtual_route_total, 1)
            logger.info(
                f"[Train] Epoch {epoch:03d} | Step {step:04d}/{len(train_loader):04d} | "
                f"lr={lr:.8e} | loss={loss.item():.4f} | "
                f"ce={loss_ce.item():.4f} sup={loss_sup.item():.4f} rank={loss_rank.item():.4f} "
                f"route={loss_route.item():.4f} vroute={loss_virtual_route.item():.4f} "
                f"vmargin={loss_virtual_margin.item():.4f} vid={loss_virtual_id.item():.4f} | "
                f"real_acc_batch={(batch_correct / max(batch_total, 1)):.4f} real_acc={real_acc:.4f} | "
                f"real_route_acc={real_route_acc:.4f} virtual_route_acc={virtual_route_acc:.4f} | "
                f"q_virtual_real={(meters['q_virtual_real'] / step):.4f} "
                f"route_entropy={(meters['route_entropy'] / step):.4f} | weights={loss_weights}"
            )

    num_steps = max(len(train_loader), 1)
    return {
        "train_loss": meters["loss"] / num_steps,
        "train_ce": meters["ce"] / num_steps,
        "train_sup": meters["sup"] / num_steps,
        "train_rank": meters["rank"] / num_steps,
        "train_route": meters["route"] / num_steps,
        "train_align": meters["align"] / num_steps,
        "train_balance": meters["balance"] / num_steps,
        "train_virtual_route": meters["virtual_route"] / num_steps,
        "train_virtual_margin": meters["virtual_margin"] / num_steps,
        "train_virtual_id": meters["virtual_id"] / num_steps,
        "train_gate_mean": meters["gate_mean"] / num_steps,
        "train_gate_std": meters["gate_std"] / num_steps,
        "train_q_virtual_real": meters["q_virtual_real"] / num_steps,
        "train_route_entropy": meters["route_entropy"] / num_steps,
        "train_acc": correct_real / max(total_real, 1),
        "train_real_route_acc": real_route_correct / max(real_route_total, 1),
        "train_virtual_route_acc": virtual_route_correct / max(virtual_route_total, 1),
        "train_real_samples": float(total_real),
        "train_virtual_samples": float(virtual_route_total),
        "train_time_sec": time.time() - start_time,
    }


@torch.no_grad()
def validate(
    model: CoHiProtoAdapter,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    args: argparse.Namespace,
    proto_feats: torch.Tensor,
    class_to_proto_indices: Dict[int, List[int]],
    neighbor_map: Dict[int, Set[int]],
    class_to_community: Dict[int, int],
    num_classes: int,
) -> Dict[str, float]:
    model.eval()
    autocast_ctx = get_autocast(device, args.precision)
    ce_criterion = nn.CrossEntropyLoss()
    loss_weights = get_epoch_loss_weights(args, epoch)

    meters = defaultdict(float)
    total_real = 0
    correct_real = 0
    top5_correct = 0
    real_route_total = 0
    real_route_correct = 0
    virtual_route_total = 0
    virtual_route_correct = 0
    mrr_values: List[float] = []
    ood_scores: List[torch.Tensor] = []
    ood_targets: List[torch.Tensor] = []

    for images, labels, _paths, is_virtual in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        is_virtual = is_virtual.to(device, non_blocking=True).bool()
        real_mask = (~is_virtual) & (labels >= 0)
        virtual_mask = is_virtual | (labels < 0)

        with autocast_ctx():
            outputs = model(images)
            device_loss = outputs["router_logits"].device

            if bool(real_mask.any().item()):
                real_labels = labels[real_mask]
                real_feat = outputs["adapted_embedding"][real_mask]
                logits_proto = class_logits_from_prototypes(
                    features=real_feat,
                    proto_feats=proto_feats,
                    class_to_proto_indices=class_to_proto_indices,
                    num_classes=num_classes,
                    logit_scale=args.proto_logit_scale,
                )
                loss_ce = ce_criterion(logits_proto, real_labels)
                loss_sup = weighted_supervised_contrastive_loss(
                    features=real_feat,
                    labels=real_labels,
                    neighbor_map=neighbor_map,
                    temperature=args.temperature,
                    hard_neg_weight=args.hard_neg_weight,
                )
                loss_rank = ranking_loss_against_confusing_classes(
                    features=real_feat,
                    labels=real_labels,
                    proto_feats=proto_feats,
                    class_to_proto_indices=class_to_proto_indices,
                    neighbor_map=neighbor_map,
                    num_classes=num_classes,
                    margin=args.rank_margin,
                )
                loss_route = route_supervision_loss(outputs["router_logits"][real_mask], real_labels, class_to_community)
                loss_align = geometry_alignment_loss(outputs["adapted_embedding"][real_mask], outputs["frozen"][real_mask].detach())
                loss_balance = router_balance_loss(outputs["route_probs"][real_mask])
            else:
                real_labels = labels.new_empty((0,))
                logits_proto = None
                loss_ce = zero_loss(device_loss)
                loss_sup = zero_loss(device_loss)
                loss_rank = zero_loss(device_loss)
                loss_route = zero_loss(device_loss)
                loss_align = zero_loss(device_loss)
                loss_balance = zero_loss(device_loss)

            if bool(virtual_mask.any().item()):
                v_logits = outputs["router_logits"][virtual_mask]
                loss_virtual_route = virtual_route_supervision_loss(v_logits, model.virtual_community_id)
                loss_virtual_margin = virtual_router_margin_loss(v_logits, model.virtual_community_id, args.virtual_margin_delta)
                loss_virtual_id = geometry_alignment_loss(outputs["adapted_embedding"][virtual_mask], outputs["frozen"][virtual_mask])
            else:
                loss_virtual_route = zero_loss(device_loss)
                loss_virtual_margin = zero_loss(device_loss)
                loss_virtual_id = zero_loss(device_loss)

            loss = (
                loss_weights["ce"] * loss_ce
                + loss_weights["sup"] * loss_sup
                + loss_weights["rank"] * loss_rank
                + loss_weights["route"] * loss_route
                + loss_weights["align"] * loss_align
                + loss_weights["balance"] * loss_balance
                + loss_weights["virtual_route"] * loss_virtual_route
                + loss_weights["virtual_margin"] * loss_virtual_margin
                + loss_weights["virtual_id"] * loss_virtual_id
            )

        if bool(real_mask.any().item()) and logits_proto is not None:
            accs = topk_accuracy(logits_proto, real_labels, ks=(1, min(5, num_classes)))
            batch_total = real_labels.size(0)
            total_real += batch_total
            correct_real += int(accs["top1"] * batch_total)
            top5_key = f"top{min(5, num_classes)}"
            top5_correct += int(accs[top5_key] * batch_total)
            mrr_values.append(confusing_neighbor_mrr(logits_proto, real_labels, neighbor_map))

            real_targets = route_targets_from_labels(real_labels, class_to_community)
            real_route_preds = outputs["router_logits"][real_mask].argmax(dim=1)
            real_route_total += batch_total
            real_route_correct += (real_route_preds == real_targets).sum().item()

        if bool(virtual_mask.any().item()):
            v_logits_det = outputs["router_logits"][virtual_mask].detach()
            virtual_route_total += int(v_logits_det.size(0))
            virtual_route_correct += (v_logits_det.argmax(dim=1) == model.virtual_community_id).sum().item()

        ood_scores.append(outputs["q_virtual"].detach().float().cpu())
        ood_targets.append(virtual_mask.detach().long().cpu())

        meters["loss"] += float(loss.item())
        meters["ce"] += float(loss_ce.item())
        meters["sup"] += float(loss_sup.item())
        meters["rank"] += float(loss_rank.item())
        meters["route"] += float(loss_route.item())
        meters["align"] += float(loss_align.item())
        meters["balance"] += float(loss_balance.item())
        meters["virtual_route"] += float(loss_virtual_route.item())
        meters["virtual_margin"] += float(loss_virtual_margin.item())
        meters["virtual_id"] += float(loss_virtual_id.item())
        meters["gate_mean"] += outputs["vector_gate"].detach().mean().item()
        meters["gate_std"] += outputs["vector_gate"].detach().std().item()
        meters["q_virtual_real"] += outputs["q_virtual"][real_mask].detach().mean().item() if bool(real_mask.any().item()) else 0.0
        meters["q_virtual_virtual"] += outputs["q_virtual"][virtual_mask].detach().mean().item() if bool(virtual_mask.any().item()) else 0.0
        meters["route_entropy"] += (
            -(
                outputs["route_probs"].detach().float()
                * torch.log(outputs["route_probs"].detach().float().clamp_min(1e-12))
            )
            .sum(dim=1)
            .mean()
            .item()
        )

    num_steps = max(len(val_loader), 1)
    all_ood_scores = torch.cat(ood_scores, dim=0) if ood_scores else torch.empty(0)
    all_ood_targets = torch.cat(ood_targets, dim=0) if ood_targets else torch.empty(0, dtype=torch.long)
    ood_auroc = binary_ood_auroc(all_ood_scores, all_ood_targets) if all_ood_scores.numel() > 0 else -1.0
    ood_fpr95 = fpr_at_tpr95(all_ood_scores, all_ood_targets) if all_ood_scores.numel() > 0 else -1.0
    threshold_preds = (all_ood_scores >= args.ood_threshold).long() if all_ood_scores.numel() > 0 else torch.empty(0, dtype=torch.long)
    threshold_acc = (
        float((threshold_preds == all_ood_targets).float().mean().item())
        if all_ood_targets.numel() > 0 and int(all_ood_targets.max().item()) != int(all_ood_targets.min().item())
        else -1.0
    )

    return {
        "val_loss": meters["loss"] / num_steps,
        "val_ce": meters["ce"] / num_steps,
        "val_sup": meters["sup"] / num_steps,
        "val_rank": meters["rank"] / num_steps,
        "val_route": meters["route"] / num_steps,
        "val_align": meters["align"] / num_steps,
        "val_balance": meters["balance"] / num_steps,
        "val_virtual_route": meters["virtual_route"] / num_steps,
        "val_virtual_margin": meters["virtual_margin"] / num_steps,
        "val_virtual_id": meters["virtual_id"] / num_steps,
        "val_gate_mean": meters["gate_mean"] / num_steps,
        "val_gate_std": meters["gate_std"] / num_steps,
        "val_q_virtual_real": meters["q_virtual_real"] / num_steps,
        "val_q_virtual_virtual": meters["q_virtual_virtual"] / num_steps,
        "val_route_entropy": meters["route_entropy"] / num_steps,
        "val_acc": correct_real / max(total_real, 1),
        "val_top5": top5_correct / max(total_real, 1),
        "val_confusing_mrr": float(sum(mrr_values) / max(len(mrr_values), 1)),
        "val_real_route_acc": real_route_correct / max(real_route_total, 1),
        "val_virtual_route_acc": virtual_route_correct / max(virtual_route_total, 1),
        "val_ood_auroc": ood_auroc,
        "val_ood_fpr95": ood_fpr95,
        "val_ood_threshold_acc": threshold_acc,
        "val_real_samples": float(total_real),
        "val_virtual_samples": float(virtual_route_total),
    }


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_checkpoint(state: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_prototype_bank(
    path: Path,
    proto_feats: torch.Tensor,
    proto_class_ids: torch.Tensor,
    class_to_proto_indices: Dict[int, List[int]],
    idx2label: Dict[int, str],
    bank_type: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "bank_type": bank_type,
            "proto_feats": proto_feats.detach().cpu(),
            "proto_class_ids": proto_class_ids.detach().cpu(),
            "class_to_proto_indices": {int(k): [int(x) for x in v] for k, v in class_to_proto_indices.items()},
            "idx2label": {int(k): v for k, v in idx2label.items()},
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

N14=12
def resize14(m,size):
    v=m.visual
    p=v.positional_embedding.detach()
    assert p.shape==(197,768) and size in (224,336)
    if size==224:return
    x=p[1:].float().T.reshape(1,768,14,14)
    x=torch.nn.functional.interpolate(x,size=(size//16,size//16),mode="bicubic",align_corners=False)
    v.positional_embedding=nn.Parameter(torch.cat([p[:1],x.reshape(768,-1).T.to(p)]),requires_grad=False)
    v.input_resolution=size

def prepare_tail(model):
    tail = model.clip.visual.transformer.resblocks[-N14:]
    assert len(tail) == N14
    for block in tail:
        block.float().requires_grad_(True)
        block.register_forward_pre_hook(lambda m, args: (args[0].float(),))
        block.register_forward_hook(lambda m, args, out: out.to(model.clip.dtype))
    return list(tail.parameters())

def ram13():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    run_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger, log_file = setup_logging(run_dir)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device)
    logger.info(f"Device: {device}")
    logger.info(f"Run dir: {run_dir}")
    logger.info(f"Log file: {log_file}")

    for key, value in vars(args).items():
        logger.info(f"ARG | {key} = {value}")

    train_transform = build_transform(args.image_size, is_train=True)
    eval_transform = build_transform(args.image_size, is_train=False)

    real_train_dataset = QueryDataset(args.train_csv, transform=train_transform, strict_label=True)  # 加载真实训练集。训练集 CSV 应该包含图像路径和标签。strict_label=True表示如果标签不合法就直接报错。
    real_val_dataset = QueryDataset(
        args.val_csv,
        label2idx=real_train_dataset.label2idx,
        transform=eval_transform,
        strict_label=False,
    )
    prototype_dataset = PrototypeDataset(
        args.prototype_csv,
        label2idx=real_train_dataset.label2idx,
        transform=eval_transform,
        strict_label=True,
    )

    virtual_train_dataset: Optional[VirtualImageDataset] = None  # 先把虚拟训练集设为None。Optional[VirtualImageDataset]表示这个变量可以是:VirtualImageDataset也可以是:None
    if args.virtual_train_csv.strip():  # 判断是否提供用来作为虚拟数据的csv
        virtual_train_dataset = VirtualImageDataset(args.virtual_train_csv, transform=train_transform)  # 如果提供了，则会构建

    virtual_val_dataset: Optional[VirtualImageDataset] = None
    if args.virtual_val_csv.strip():
        virtual_val_dataset = VirtualImageDataset(args.virtual_val_csv, transform=eval_transform)

    train_dataset = MixedRealVirtualDataset(real_train_dataset, virtual_train_dataset, args.virtual_ratio)  # 把真实训练集和虚拟训练集合并成一个混合数据集。args.virtual_ratio控制虚拟样本比例。
    val_dataset = MixedRealVirtualDataset(real_val_dataset, virtual_val_dataset, args.virtual_val_ratio)

    num_classes = len(real_train_dataset.label2idx)
    logger.info(
        f"Real train queries: {len(real_train_dataset)} | Real val queries: {len(real_val_dataset)} | "
        f"Virtual train images: {len(virtual_train_dataset) if virtual_train_dataset is not None else 0} | "
        f"Virtual val images: {len(virtual_val_dataset) if virtual_val_dataset is not None else 0} | "
        f"Mixed train slots: {len(train_dataset)} | Mixed val slots: {len(val_dataset)} | "  # 第50 行：记录混合数据集长度
        f"Prototypes: {len(prototype_dataset)} | Num classes: {num_classes} | "
        f"Skipped val samples: {real_val_dataset.skipped} | Skipped prototype samples: {prototype_dataset.skipped}"  # 记录验证集和原型集中因为标签不匹配而被跳过的样本数量。
    )

    proto_classes = sorted({label_idx for _path, label_idx, _name in prototype_dataset.samples})
    missing_proto = [cid for cid in range(num_classes) if cid not in proto_classes]
    if missing_proto:
        missing_names = [real_train_dataset.idx2label[cid] for cid in missing_proto]
        raise ValueError(f"The following training classes have no prototype image: {missing_names}")

    neighbor_map = load_confusion_neighbors(args.confusion_json, real_train_dataset.label2idx)  # 第 61行：加载混淆邻居图
    class_to_community, communities = build_communities_from_neighbors(neighbor_map, num_classes)  # 根据混淆图的连通关系，把类别划分为多个“真实社区”。
    num_real_communities = len(communities)  # 第 63行：真实社区数量
    virtual_community_id = num_real_communities  # 虚拟簇ID 被设置为最后一个编号。没有+1是因为真实簇是从0开始编号
    num_router_outputs = num_real_communities + 1  # 第65行：计算路由器输出数量

    logger.info(
        f"Loaded confusion graph with {num_classes} classes, {num_real_communities} real communities, "
        f"and virtual community id {virtual_community_id}. Router outputs: {num_router_outputs}."
    )

    community_report = {  # 第72行：开始构建社区报告字典
        str(i): [real_train_dataset.idx2label[cid] for cid in comp]
        for i, comp in enumerate(communities)
    }
    community_report[str(virtual_community_id)] = ["__virtual_out_of_42_diseases_or_pests__"]  # 第 76 行：把虚拟簇加入社区报告，给虚拟簇添加一个说明性标签。它不是具体疾病/害虫类别，而是表示:不属于这42类的外部样本
    save_json(community_report, run_dir / "communities_with_virtual_cluster.json")
    save_json(
        {
            real_train_dataset.idx2label[k]: [real_train_dataset.idx2label[v] for v in sorted(vals)]
            for k, vals in neighbor_map.items()
        },
        run_dir / "confusion_neighbors_used.json",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    logger.info("Loading CLIP...")
    clip_model, _ = clip.load(args.clip_weights, device=device, jit=False)
    resize14(clip_model,args.image_size)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    with torch.no_grad():
        dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
        feature_dim = clip_model.encode_image(dummy).shape[-1]
    logger.info(f"Detected CLIP image feature dimension: {feature_dim}")

    model = CoHiProtoAdapter(
        clip_model=clip_model,
        feature_dim=feature_dim,
        num_real_communities=num_real_communities,
        cortical_bottleneck=args.cortical_bottleneck,
        expert_bottleneck=args.expert_bottleneck,
        router_hidden=args.router_hidden,
        router_topk=args.router_topk,
        router_temperature=args.router_temperature,
        cortical_scale_init=args.cortical_scale_init,
        hippocampal_scale_init=args.hippocampal_scale_init,
        dropout=args.dropout,
        use_sparse_real_expert_fusion=args.use_sparse_real_expert_fusion,
    ).to(device)

    tail_params = prepare_tail(model)
    head_params = [p for name,p in model.named_parameters() if not name.startswith('clip.') and p.requires_grad]
    assert sum(p.numel() for p in head_params)==2969814
    assert {id(p) for p in model.parameters() if p.requires_grad}=={id(p) for p in head_params+tail_params}
    print('head tail',sum(p.numel() for p in head_params),sum(p.numel() for p in tail_params))
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / Total parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(
        [dict(params=head_params,lr=args.lr)]+[dict(params=list(block.parameters()),lr=5e-5*.85**(11-i)) for i,block in enumerate(model.clip.visual.transformer.resblocks) if i>=12-N14],
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * max(len(train_loader), 1)
    scheduler = build_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=args.warmup_steps,
        scheduler_type=args.lr_scheduler,
    )
    scaler = get_grad_scaler(device, args.precision)

    save_json(vars(args), run_dir / "args.json")
    save_json(real_train_dataset.label2idx, run_dir / "label2idx.json")
    save_json({str(k): v for k, v in real_train_dataset.idx2label.items()}, run_dir / "idx2label.json")
    save_json({str(k): int(v) for k, v in class_to_community.items()}, run_dir / "class_to_community.json")
    save_json(
        {
            "num_real_communities": num_real_communities,
            "virtual_community_id": virtual_community_id,
            "num_router_outputs": num_router_outputs,
            "ood_threshold": args.ood_threshold,
            "ood_margin_threshold": args.ood_margin_threshold,
        },
        run_dir / "virtual_cluster_config.json",
    )

    best_val_acc = -1.0  # 用于记录目前为止最好的验证准确率。
    best_val_mrr = -1.0  # 记录目前最好的confusing neighbor MRR。MRR 越高，说明在易混淆类别集合中，正确类排名越靠前。
    best_val_ood_auroc = -1.0  # 记录目前最好的OOD检测AUROC。
    history: List[Dict[str, float]] = []  # 创建一个列表，用于保存每个epoch的训练和验证指标。

    logger.info("Building frozen CLIP prototype bank for fallback path...")
    frozen_proto_feats, frozen_proto_class_ids, frozen_class_to_proto_indices = build_prototype_bank(  # 第171 行：开始构建frozenCLIP 原型库
        model=model,
        prototype_dataset=prototype_dataset,
        batch_size=args.proto_batch_size,
        num_workers=args.num_workers,
        device=device,
        bank_type="frozen",
    )
    logger.info(
        f"Frozen CLIP prototype bank ready: total={frozen_proto_feats.size(0)}, "
        f"classes={len(frozen_class_to_proto_indices)}"
    )

    for epoch in range(1, args.epochs + 1):
        logger.info("=" * 80)
        logger.info(f"Epoch {epoch:03d}/{args.epochs:03d}")

        logger.info("Re-encoding fixed 42-class prototype.csv with current adapted path...")
        adapted_proto_feats, adapted_proto_class_ids, adapted_class_to_proto_indices = build_prototype_bank(  # 每个epoch 开始时，重新用当前Adapter 编码原型图像。原因是 Adapter 参数每个epoch 都在变，所以 adapted原型特征也要更新。
            model=model,
            prototype_dataset=prototype_dataset,
            batch_size=args.proto_batch_size,
            num_workers=args.num_workers,
            device=device,
            bank_type="adapted",
        )
        avg_proto = sum(len(v) for v in adapted_class_to_proto_indices.values()) / max(len(adapted_class_to_proto_indices), 1)
        logger.info(
            f"Adapted prototype bank ready: total={adapted_proto_feats.size(0)}, "
            f"classes={len(adapted_class_to_proto_indices)}, avg_proto_per_class={avg_proto:.2f}"
        )

        train_metrics = train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            epoch=epoch,
            args=args,
            logger=logger,
            proto_feats=adapted_proto_feats,
            class_to_proto_indices=adapted_class_to_proto_indices,
            neighbor_map=neighbor_map,
            class_to_community=class_to_community,
            num_classes=num_classes,
        )

        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            device=device,
            epoch=epoch,
            args=args,
            proto_feats=adapted_proto_feats,
            class_to_proto_indices=adapted_class_to_proto_indices,
            neighbor_map=neighbor_map,
            class_to_community=class_to_community,
            num_classes=num_classes,
        )

        epoch_metrics = {"epoch": epoch, **train_metrics, **val_metrics}
        epoch_metrics.update(peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),rss_mib=ram13(),tail_updates=int(optimizer.state[tail_params[0]]["step"]),head_updates=int(optimizer.state[head_params[0]]["step"]))
        history.append(epoch_metrics)
        save_json(history, run_dir / "history.json")

        logger.info(
            f"[Epoch Summary] Epoch {epoch:03d} | "
            f"train_loss={train_metrics['train_loss']:.4f} train_acc={train_metrics['train_acc']:.4f} "
            f"train_real_route_acc={train_metrics['train_real_route_acc']:.4f} "
            f"train_virtual_route_acc={train_metrics['train_virtual_route_acc']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} val_acc={val_metrics['val_acc']:.4f} "
            f"val_top5={val_metrics['val_top5']:.4f} val_confusing_mrr={val_metrics['val_confusing_mrr']:.4f} | "
            f"val_real_route_acc={val_metrics['val_real_route_acc']:.4f} "
            f"val_virtual_route_acc={val_metrics['val_virtual_route_acc']:.4f} "
            f"val_ood_auroc={val_metrics['val_ood_auroc']:.4f} "
            f"val_ood_fpr95={val_metrics['val_ood_fpr95']:.4f} | "
            f"q_virtual_real={val_metrics['val_q_virtual_real']:.4f} "
            f"q_virtual_virtual={val_metrics['val_q_virtual_virtual']:.4f}"
        )

        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "metrics": epoch_metrics,
            "label2idx": real_train_dataset.label2idx,
            "idx2label": real_train_dataset.idx2label,
            "neighbor_map": {int(k): sorted(int(v) for v in vals) for k, vals in neighbor_map.items()},
            "class_to_community": {int(k): int(v) for k, v in class_to_community.items()},
            "communities": [[int(x) for x in comp] for comp in communities],
            "prototype_csv": args.prototype_csv,
            "confusion_json": args.confusion_json,
            "feature_dim": feature_dim,
            "num_classes": num_classes,
            "num_real_communities": num_real_communities,
            "virtual_community_id": virtual_community_id,
            "num_router_outputs": num_router_outputs,
            "ood_threshold": args.ood_threshold,
            "ood_margin_threshold": args.ood_margin_threshold,
            "args": vars(args),
        }

        if epoch % args.save_frequency == 0:
            periodic_path = run_dir / f"checkpoint_epoch_{epoch:03d}.pth"
            save_checkpoint(checkpoint_state, periodic_path)
            logger.info(f"Saved periodic checkpoint: {periodic_path}")

        if val_metrics["val_acc"] > best_val_acc:
            best_val_acc = val_metrics["val_acc"]
            best_path = run_dir / "best_model_by_acc.pth"
            save_checkpoint(checkpoint_state, best_path)
            logger.info(f"Saved best_model_by_acc.pth at epoch {epoch}, val_acc={best_val_acc:.4f}")

        if val_metrics["val_confusing_mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["val_confusing_mrr"]
            best_mrr_path = run_dir / "best_model_by_confusing_mrr.pth"
            save_checkpoint(checkpoint_state, best_mrr_path)
            logger.info(
                f"Saved best_model_by_confusing_mrr.pth at epoch {epoch}, "
                f"val_confusing_mrr={best_val_mrr:.4f}"
            )

        if val_metrics["val_ood_auroc"] > best_val_ood_auroc:
            best_val_ood_auroc = val_metrics["val_ood_auroc"]
            if best_val_ood_auroc >= 0:
                best_ood_path = run_dir / "best_model_by_ood_auroc.pth"
                save_checkpoint(checkpoint_state, best_ood_path)
                logger.info(
                    f"Saved best_model_by_ood_auroc.pth at epoch {epoch}, "
                    f"val_ood_auroc={best_val_ood_auroc:.4f}"
                )

    final_state = {
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "history": history,
        "label2idx": real_train_dataset.label2idx,
        "idx2label": real_train_dataset.idx2label,
        "neighbor_map": {int(k): sorted(int(v) for v in vals) for k, vals in neighbor_map.items()},
        "class_to_community": {int(k): int(v) for k, v in class_to_community.items()},
        "communities": [[int(x) for x in comp] for comp in communities],
        "prototype_csv": args.prototype_csv,
        "confusion_json": args.confusion_json,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "num_real_communities": num_real_communities,
        "virtual_community_id": virtual_community_id,
        "num_router_outputs": num_router_outputs,
        "ood_threshold": args.ood_threshold,
        "ood_margin_threshold": args.ood_margin_threshold,
        "args": vars(args),
    }
    save_checkpoint(final_state, run_dir / "last_model.pth")
    save_json(history, run_dir / "history.json")

    if args.save_final_proto_banks:
        logger.info("Saving final adapted and frozen CLIP prototype banks...")
        final_adapted_proto_feats, final_adapted_proto_class_ids, final_adapted_class_to_proto_indices = build_prototype_bank(
            model=model,
            prototype_dataset=prototype_dataset,
            batch_size=args.proto_batch_size,
            num_workers=args.num_workers,
            device=device,
            bank_type="adapted",
        )
        final_frozen_proto_feats, final_frozen_proto_class_ids, final_frozen_class_to_proto_indices = build_prototype_bank(
            model=model,
            prototype_dataset=prototype_dataset,
            batch_size=args.proto_batch_size,
            num_workers=args.num_workers,
            device=device,
            bank_type="frozen",
        )
        save_prototype_bank(
            run_dir / "final_adapted_prototype_bank.pt",
            final_adapted_proto_feats,
            final_adapted_proto_class_ids,
            final_adapted_class_to_proto_indices,
            real_train_dataset.idx2label,
            bank_type="adapted",
        )
        save_prototype_bank(
            run_dir / "final_frozen_clip_prototype_bank.pt",
            final_frozen_proto_feats,
            final_frozen_proto_class_ids,
            final_frozen_class_to_proto_indices,
            real_train_dataset.idx2label,
            bank_type="frozen",
        )

    logger.info("Training finished.")
    logger.info(f"Best val_acc: {best_val_acc:.4f}")
    logger.info(f"Best val_confusing_mrr: {best_val_mrr:.4f}")
    logger.info(f"Best val_ood_auroc: {best_val_ood_auroc:.4f}")
    logger.info(f"Last checkpoint: {run_dir / 'last_model.pth'}")


if __name__ == "__main__":
    main()
