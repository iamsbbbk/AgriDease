# -*- coding: utf-8 -*-
"""
eval_virtual_cluster_cohi_prototype.py

Evaluation script for the Virtual-Cluster Constrained CoHi-ProtoAdapter.

This script is the evaluation counterpart of train_virtual_cluster_cohi_proto_adapter.py.
It keeps the original one-stage MKG image-prototype retrieval evaluation, and adds the
virtual-cluster routing / frozen-CLIP fallback mechanism required by the improved
research plan.

Core inference logic
--------------------
For each query image:
    1. Encode with frozen CLIP and the adapted CoHi model.
    2. Read the router's virtual-cluster probability q_virtual.
    3. If q_virtual is high enough, or its margin over the best real community is high
       enough, use the frozen CLIP feature and the frozen CLIP prototype bank.
    4. Otherwise, use the adapted feature and the adapted prototype bank.

The script also reports forced-adapted and forced-frozen retrieval performance so that
one can verify whether the automatic route selection preserves the frozen CLIP baseline
on samples outside the 42 training classes.

Expected CSV formats
--------------------
prototype_csv:
    disease_name, full_path
or compatible column names:
    class_id/class_name/label/caption and prototype_path/full_path/filepath/image_path/path

test_csv:
    filepath, caption
or compatible column names:
    filepath/image_path/full_path/path and caption/label/class_id/disease_name/gt_label

Optional OOD CSV:
    filepath[, caption]
Samples from --ood_test_csv are forced to OOD/virtual for route evaluation. The label,
if present and found in prototype_csv, is still used for retrieval metrics.

Typical usage
-------------
python eval_virtual_cluster_cohi_prototype.py \
  --clip_weights /path/to/ViT-B-16.pt \
  --checkpoint_path /path/to/output_virtual_cluster/best_model_by_acc.pth \
  --prototype_csv true_exist_kg_images.csv \
  --test_csv /path/to/42_or_full_mkg_test.csv \
  --ood_test_csv /path/to/non_42_or_virtual_test.csv \
  --confusion_json confusion.json \
  --output_dir /path/to/eval_output \
  --precision fp32
"""
import os

import argparse
import csv
import json
import logging
import math

import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import clip
    CLIP_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover
    clip = None
    CLIP_IMPORT_ERROR = exc


# -----------------------------------------------------------------------------
# Arguments and utilities
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate virtual-cluster CoHi-ProtoAdapter with dual prototype banks."
    )

    # Required paths.
    parser.add_argument(
        "--clip_weights",
        type=str,
        default='../../weights/ViT-B-16.pt',
        help="Path to CLIP weights, e.g. ViT-B-16.pt.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=(
            'approved_checkpoint.pth'  # 方案改6，增加几何保持和dropout，增加ood_margin_threshold
        ),
        help="Path to a checkpoint produced by train_virtual_cluster_cohi_proto_adapter.py.",
    )
    parser.add_argument(
        "--prototype_csv",
        type=str,
        default='prototype.csv',
        help="CSV containing MKG image prototype paths.",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        # default='test.csv',
        default='test.csv',


        help="Main query CSV. Labels inside checkpoint label2idx are treated as ID; other known labels are treated as OOD.",
    )
    parser.add_argument(
        "--ood_test_csv",
        type=str,
        default="",
        help="Optional extra CSV for non-42-class/OOD/virtual samples. These samples are forced to OOD for routing metrics.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default='eval_output',
        help="Root output directory. A timestamped subdirectory is created for each run.",
    )

    # Kept for compatibility with existing commands. Only image prototypes are supported.
    parser.add_argument("--prototype_source", type=str, default="image", choices=["image"])

    # Optional roots.
    parser.add_argument("--prototype_root", type=str, default="", help="Optional root for relative prototype paths.")
    parser.add_argument("--test_root", type=str, default="", help="Optional root for relative main test image paths.")
    parser.add_argument("--ood_test_root", type=str, default="", help="Optional root for relative OOD test image paths.")
    parser.add_argument("--confusion_json", type=str, default="confusion.json", help="Optional JSON file for 42-class confusion analysis.")

    # Optional CSV column hints.
    parser.add_argument("--test_image_column", type=str, default="", help="Override main test image path column name.")
    parser.add_argument("--test_label_column", type=str, default="", help="Override main test label column name.")
    parser.add_argument("--ood_image_column", type=str, default="", help="Override OOD test image path column name.")
    parser.add_argument("--ood_label_column", type=str, default="", help="Override OOD test label column name.")
    parser.add_argument("--test_is_ood_column", type=str, default="", help="Optional column marking samples as OOD/virtual.")
    parser.add_argument("--prototype_class_column", type=str, default="", help="Override prototype class column name.")
    parser.add_argument("--prototype_path_column", type=str, default="", help="Override prototype image path column name.")

    # Runtime options.
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--proto_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "amp"])
    parser.add_argument("--device", type=str, default='auto', help="cuda, cpu, cuda:0, ...")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=20)

    # Architecture hints. Negative values mean: recover from checkpoint args if possible.
    parser.add_argument("--image_size", type=int, default=-1)
    parser.add_argument("--cortical_bottleneck", type=int, default=-1)
    parser.add_argument("--expert_bottleneck", type=int, default=-1)
    parser.add_argument("--router_hidden", type=int, default=-1)
    parser.add_argument("--router_topk", type=int, default=-1)
    parser.add_argument("--router_temperature", type=float, default=-1.0)
    parser.add_argument("--cortical_scale_init", type=float, default=-1.0)
    parser.add_argument("--hippocampal_scale_init", type=float, default=-1.0)
    parser.add_argument("--dropout", type=float, default=-1.0)
    parser.add_argument("--num_real_communities", type=int, default=-1)

    # Routing / fallback. Negative threshold values mean: recover from checkpoint.
    parser.add_argument(
        "--ood_threshold",
        type=float,
        default=-1.0,
        help="Fallback if q_virtual >= threshold. Negative means recover from checkpoint, otherwise default 0.50.",
    )
    parser.add_argument(
        "--ood_margin_threshold",
        type=float,
        default=-999.0,
        # default=0.05,
        help=(
            "Fallback if q_virtual - max(q_real) >= threshold. Values <= -998 mean recover from checkpoint, "
            "otherwise default 0.0."
        ),
    )
    parser.add_argument(
        "--use_ood_margin_rule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use q_virtual - max(q_real) margin rule in addition to q_virtual threshold.",
    )
    parser.add_argument(
        "--allow_unknown_labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow labels that do not appear in prototype_csv. They are excluded from retrieval metrics and treated as OOD.",
    )
    parser.add_argument(
        "--id_labels_from_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat labels in checkpoint label2idx as ID/42-class labels; all other labels are OOD for routing metrics.",
    )

    # Exact dense scoring and metric options.
    parser.add_argument("--k_values", type=str, default="1,5,10", help="Comma-separated k values, e.g. 1,5,10.")
    parser.add_argument("--prototype_chunk_size", type=int, default=4096, help="Chunk size for exact prototype scoring.")

    # Output filenames. Parent directories are ignored; files are saved in the timestamped run directory.
    parser.add_argument("--summary_json", type=str, default="")
    parser.add_argument("--predictions_csv", type=str, default="")
    parser.add_argument("--predictions_jsonl", type=str, default="")
    parser.add_argument("--per_class_csv", type=str, default="")
    parser.add_argument("--confusion_csv", type=str, default="")

    args = parser.parse_args()
    if not args.use_ood_margin_rule: parser.error("Training requires margin fallback")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(output_dir: Path) -> Tuple[logging.Logger, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "eval.log"

    logger = logging.getLogger("virtual_cluster_cohi_eval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger, log_path


def get_device(device_str: str) -> torch.device:
    if device_str=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def get_autocast(device: torch.device, precision: str):
    enabled = precision == "amp" and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return lambda: torch.amp.autocast(device_type=device.type, enabled=enabled)
    return lambda: torch.cuda.amp.autocast(enabled=enabled)  # pragma: no cover


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_k_values(text: str) -> List[int]:
    values: List[int] = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    values = sorted(set(k for k in values if k > 0))
    return values if values else [1, 5, 10]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def make_timestamped_output_dir(output_root: Union[str, Path]) -> Path:
    output_root = Path(output_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / timestamp

    suffix = 1
    while output_dir.exists():
        output_dir = output_root / f"{timestamp}_{suffix:02d}"
        suffix += 1

    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def resolve_output_file_path(user_path: str, output_dir: Path, default_name: str) -> Path:
    filename = Path(user_path).name if user_path else default_name
    return output_dir / filename


def save_json(obj: Any, path: Path) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_parent(path)
    if not rows:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            f.write("")
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def default_if_negative(user_value: Union[int, float], recovered_value: Union[int, float]) -> Union[int, float]:
    return recovered_value if user_value < 0 else user_value


def resolve_relative_path(path_str: str, root: str, csv_path: str) -> str:
    path = Path(path_str)
    if path.is_absolute():
        return str(path)
    if root:
        return str(Path(root) / path)
    return str(Path(csv_path).resolve().parent / path)


def choose_existing_column(fieldnames: Sequence[str], preferred: str, candidates: Sequence[str], required: bool = True) -> str:
    if preferred:
        if preferred not in fieldnames:
            raise ValueError(f"Requested column '{preferred}' not found. Available columns: {fieldnames}")
        return preferred
    for name in candidates:
        if name in fieldnames:
            return name
    if required:
        raise ValueError(f"None of the expected columns {candidates} exist. Available columns: {fieldnames}")
    return ""


def parse_bool_like(value: Any) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "true", "t", "yes", "y", "ood", "virtual", "out", "outside"}


def mapping_int_keys(mapping: Mapping[Any, Any]) -> Dict[int, Any]:
    result: Dict[int, Any] = {}
    for key, value in mapping.items():
        try:
            result[int(key)] = value
        except Exception:
            continue
    return result


# -----------------------------------------------------------------------------
# Data containers and datasets
# -----------------------------------------------------------------------------


@dataclass
class PrototypeRecord:
    class_name: str
    path: str


class EvalQueryDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        label2idx: Mapping[str, int],
        transform: Any,
        image_column: str = "",
        label_column: str = "",
        is_ood_column: str = "",
        image_root: str = "",
        force_ood: bool = False,
        allow_unknown_labels: bool = True,
        id_label_set: Optional[Set[str]] = None,
    ) -> None:
        self.samples: List[Tuple[str, int, str, bool]] = []
        self.transform = transform
        self.label2idx = dict(label2idx)
        self.force_ood = bool(force_ood)
        self.id_label_set = set(id_label_set) if id_label_set is not None else None

        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Query CSV does not exist: {csv_file}")

        with open(csv_file, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"Query CSV has no header: {csv_file}")

            img_col = choose_existing_column(
                reader.fieldnames,
                image_column,
                ["filepath", "image_path", "full_path", "path"],
                required=True,
            )
            lbl_col = choose_existing_column(
                reader.fieldnames,
                label_column,
                ["caption", "label", "class_id", "disease_name", "gt_label", "class_name"],
                required=False,
            )
            ood_col = choose_existing_column(
                reader.fieldnames,
                is_ood_column,
                ["is_ood", "is_virtual", "ood", "virtual", "is_out_of_42"],
                required=False,
            )

            for row in reader:
                raw_path = str(row[img_col]).strip()
                if not raw_path:
                    continue

                raw_label = str(row[lbl_col]).strip() if lbl_col else ""
                if raw_label and raw_label in self.label2idx:
                    label_idx = int(self.label2idx[raw_label])
                else:
                    label_idx = -1
                    if raw_label and not allow_unknown_labels:
                        raise ValueError(
                            f"Label '{raw_label}' from {csv_file} is not present in prototype class mapping. "
                            "Use --allow_unknown_labels if this is intentional."
                        )

                is_ood = bool(force_ood)
                if ood_col:
                    is_ood = is_ood or parse_bool_like(row.get(ood_col, ""))
                if self.id_label_set is not None and raw_label:
                    is_ood = is_ood or (raw_label not in self.id_label_set)
                if label_idx < 0:
                    is_ood = True

                image_path = resolve_relative_path(raw_path, image_root, csv_file)
                self.samples.append((image_path, label_idx, raw_label, is_ood))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, label_idx, label_name, is_ood = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), label_idx, label_name, image_path, is_ood


class PrototypeImageDataset(Dataset):
    def __init__(self, records: Sequence[PrototypeRecord], transform: Any) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        record = self.records[idx]
        image = Image.open(record.path).convert("RGB")
        return self.transform(image), record.class_name, record.path


# -----------------------------------------------------------------------------
# CLIP-style image transform
# -----------------------------------------------------------------------------


from train_cohi import CoHiProtoAdapter, BottleneckMLP, CorticalBranch, Router
from train_cohi import build_transform as training_transform
def build_transform(image_size):
    return training_transform(image_size, is_train=False)



# -----------------------------------------------------------------------------
# Checkpoint and model loading
# -----------------------------------------------------------------------------


def load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dict or dict-like object.")
    return checkpoint


def unwrap_state_dict(checkpoint: Mapping[str, Any]) -> Dict[str, Any]:
    if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], Mapping):
        return dict(checkpoint["model_state_dict"])
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        return dict(checkpoint["state_dict"])
    tensor_items = {key: value for key, value in checkpoint.items() if isinstance(value, torch.Tensor)}
    if tensor_items:
        return tensor_items
    raise ValueError("Could not find model_state_dict/state_dict in checkpoint.")


def infer_image_size(args: argparse.Namespace, checkpoint: Mapping[str, Any]) -> int:
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, Mapping) else {}
    return int(default_if_negative(args.image_size, int(ckpt_args.get("image_size", 224))))


def detect_feature_dim(clip_model: nn.Module, image_size: int, device: torch.device) -> int:
    with torch.no_grad():
        dummy = torch.randn(1, 3, image_size, image_size, device=device)
        feature_dim = clip_model.encode_image(dummy).shape[-1]
    return int(feature_dim)


def recover_float_arg(
    args_value: float,
    checkpoint: Mapping[str, Any],
    ckpt_arg_name: str,
    direct_name: str,
    default: float,
    sentinel: float = -1.0,
) -> float:
    if args_value > sentinel:
        return float(args_value)
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, Mapping) else {}
    return float(checkpoint.get(direct_name, ckpt_args.get(ckpt_arg_name, default)))


def recover_thresholds(args: argparse.Namespace, checkpoint: Mapping[str, Any]) -> Tuple[float, float]:
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, Mapping) else {}
    if args.ood_threshold < 0:
        ood_threshold = float(checkpoint.get("ood_threshold", ckpt_args.get("ood_threshold", 0.50)))
    else:
        ood_threshold = float(args.ood_threshold)

    if args.ood_margin_threshold <= -998.0:
        ood_margin_threshold = float(checkpoint.get("ood_margin_threshold", ckpt_args.get("ood_margin_threshold", 0.0)))
    else:
        ood_margin_threshold = float(args.ood_margin_threshold)

    return ood_threshold, ood_margin_threshold


def instantiate_virtual_cohi_model(
    args: argparse.Namespace,
    checkpoint: Mapping[str, Any],
    state_dict: Mapping[str, Any],
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[nn.Module, int, int, int]:
    image_size = infer_image_size(args, checkpoint)

    if clip is None:
        raise ImportError(
            "The package 'clip' is required. Install OpenAI CLIP or make sure it is available in your environment."
        ) from CLIP_IMPORT_ERROR

    logger.info("Loading CLIP...")
    clip_model, _ = clip.load(args.clip_weights, device=device, jit=False)
    from train_cohi import resize14
    resize14(clip_model,image_size)
    clip_model.eval()
    for param in clip_model.parameters():
        param.requires_grad = False

    feature_dim = detect_feature_dim(clip_model, image_size, device)
    logger.info(f"Detected CLIP feature dimension: {feature_dim}")

    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, Mapping) else {}
    recovered_num_real = checkpoint.get(
        "num_real_communities",
        ckpt_args.get("num_real_communities", checkpoint.get("num_communities", ckpt_args.get("num_communities", -1))),
    )
    num_real_communities = int(default_if_negative(args.num_real_communities, int(recovered_num_real)))
    if num_real_communities <= 0:
        raise ValueError(
            "Could not recover num_real_communities from checkpoint. Please pass --num_real_communities."
        )

    cortical_bottleneck = int(default_if_negative(args.cortical_bottleneck, int(ckpt_args.get("cortical_bottleneck", 64))))
    expert_bottleneck = int(default_if_negative(args.expert_bottleneck, int(ckpt_args.get("expert_bottleneck", 128))))
    router_hidden = int(default_if_negative(args.router_hidden, int(ckpt_args.get("router_hidden", 256))))
    router_topk = int(default_if_negative(args.router_topk, int(ckpt_args.get("router_topk", 1))))
    router_temperature = float(default_if_negative(args.router_temperature, float(ckpt_args.get("router_temperature", 1.0))))
    cortical_scale_init = float(default_if_negative(args.cortical_scale_init, float(ckpt_args.get("cortical_scale_init", 0.02))))
    hippocampal_scale_init = float(default_if_negative(args.hippocampal_scale_init, float(ckpt_args.get("hippocampal_scale_init", 0.10))))
    dropout = float(default_if_negative(args.dropout, float(ckpt_args.get("dropout", 0.0))))
    use_sparse_real_expert_fusion = bool(ckpt_args.get("use_sparse_real_expert_fusion", True))

    logger.info(
        "Instantiating Virtual-Cluster CoHiProtoAdapter with "
        f"num_real_communities={num_real_communities}, router_outputs={num_real_communities + 1}, "
        f"cortical_bottleneck={cortical_bottleneck}, expert_bottleneck={expert_bottleneck}, "
        f"router_hidden={router_hidden}, router_topk={router_topk}, "
        f"router_temperature={router_temperature}, dropout={dropout}, "
        f"use_sparse_real_expert_fusion={use_sparse_real_expert_fusion}"
    )

    model = CoHiProtoAdapter(
        clip_model=clip_model,
        feature_dim=feature_dim,
        num_real_communities=num_real_communities,
        cortical_bottleneck=cortical_bottleneck,
        expert_bottleneck=expert_bottleneck,
        router_hidden=router_hidden,
        router_topk=router_topk,
        router_temperature=router_temperature,
        cortical_scale_init=cortical_scale_init,
        hippocampal_scale_init=hippocampal_scale_init,
        dropout=dropout,
        use_sparse_real_expert_fusion=use_sparse_real_expert_fusion,
    ).to(device)

    try:
        from train_cohi import prepare_tail
        prepare_tail(model)
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Failed to load checkpoint into the virtual-cluster model. This usually means the checkpoint "
            "was produced by the old non-virtual CoHi training script, whose router has K outputs instead "
            "of K+1 outputs. Please evaluate a checkpoint produced by train_virtual_cluster_cohi_proto_adapter.py."
        ) from exc

    logger.info(f"Checkpoint loaded. missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")
    if missing:
        logger.info(f"missing_keys sample: {missing[:10]}")
    if unexpected:
        logger.info(f"unexpected_keys sample: {unexpected[:10]}")

    model.eval()
    return model, image_size, feature_dim, num_real_communities


# -----------------------------------------------------------------------------
# Prototype loading and exact dense scoring
# -----------------------------------------------------------------------------


def parse_image_prototype_csv(args: argparse.Namespace) -> Tuple[List[PrototypeRecord], Dict[str, int], Dict[int, str]]:
    csv_path = args.prototype_csv
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Prototype CSV does not exist: {csv_path}")

    records: List[PrototypeRecord] = []
    label2idx: Dict[str, int] = {}

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Prototype CSV has no header: {csv_path}")

        class_col = choose_existing_column(
            reader.fieldnames,
            args.prototype_class_column,
            ["class_id", "disease_name", "class_name", "label", "caption"],
            required=True,
        )
        path_col = choose_existing_column(
            reader.fieldnames,
            args.prototype_path_column,
            ["prototype_path", "full_path", "filepath", "image_path", "path"],
            required=True,
        )

        for row in reader:
            class_name = str(row[class_col]).strip()
            raw_path = str(row[path_col]).strip()
            if not class_name or not raw_path:
                continue
            if class_name not in label2idx:
                label2idx[class_name] = len(label2idx)
            full_path = resolve_relative_path(raw_path, args.prototype_root, csv_path)
            records.append(PrototypeRecord(class_name=class_name, path=full_path))

    if not records:
        raise RuntimeError("No usable image prototype records were parsed from prototype CSV.")

    label2idx = {name:i for i,name in enumerate(sorted(label2idx))}
    idx2label = {idx: label for label, idx in label2idx.items()}
    return records, label2idx, idx2label


@torch.no_grad()
def build_dual_prototype_banks_from_images(
    model: nn.Module,
    records: Sequence[PrototypeRecord],
    label2idx: Mapping[str, int],
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    precision: str,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[int, List[int]], List[Dict[str, Any]]]:
    transform = build_transform(image_size)
    dataset = PrototypeImageDataset(records, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    autocast_ctx = get_autocast(device, precision)

    adapted_embs: List[torch.Tensor] = []
    frozen_embs: List[torch.Tensor] = []
    proto_class_indices: List[int] = []
    class_to_proto_indices: Dict[int, List[int]] = defaultdict(list)
    metadata: List[Dict[str, Any]] = []

    model.eval()
    for step, (images, class_names, paths) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        with autocast_ctx():
            outputs = model.encode_image(images)
            batch_adapted = outputs["adapted_embedding"].float()
            batch_frozen = outputs["frozen"].float()

        for i in range(batch_adapted.size(0)):
            prototype_index = len(adapted_embs)
            class_name = class_names[i]
            class_idx = int(label2idx[class_name])

            adapted_embs.append(batch_adapted[i].detach().cpu())
            frozen_embs.append(batch_frozen[i].detach().cpu())
            proto_class_indices.append(class_idx)
            class_to_proto_indices[class_idx].append(prototype_index)
            metadata.append(
                {
                    "prototype_index": prototype_index,
                    "class_name": class_name,
                    "class_idx": class_idx,
                    "path": paths[i],
                }
            )

        if step % 50 == 0 or step == len(loader):
            logger.info(f"[Prototype Encode] step={step}/{len(loader)} encoded={len(adapted_embs)}")

    if not adapted_embs:
        raise RuntimeError("No prototype embeddings were built from image prototypes.")

    adapted_matrix = F.normalize(torch.stack(adapted_embs, dim=0).float().to(device), dim=-1)
    frozen_matrix = F.normalize(torch.stack(frozen_embs, dim=0).float().to(device), dim=-1)
    class_index_tensor = torch.tensor(proto_class_indices, dtype=torch.long, device=device)
    return adapted_matrix, frozen_matrix, class_index_tensor, dict(class_to_proto_indices), metadata


def class_scores_from_prototypes_exact(
    query_embs: torch.Tensor,
    proto_embs: torch.Tensor,
    proto_class_indices: torch.Tensor,
    num_classes: int,
    prototype_chunk_size: int = 4096,
) -> torch.Tensor:
    query_embs = F.normalize(query_embs.float(), dim=-1)
    proto_embs = F.normalize(proto_embs.float(), dim=-1)

    batch_size = query_embs.size(0)
    device = query_embs.device
    scores = torch.full((batch_size, num_classes), -1e9, dtype=query_embs.dtype, device=device)
    use_scatter_reduce = hasattr(scores, "scatter_reduce_")

    for start in range(0, proto_embs.size(0), prototype_chunk_size):
        end = min(start + prototype_chunk_size, proto_embs.size(0))
        proto_chunk = proto_embs[start:end]
        class_chunk = proto_class_indices[start:end]
        similarity = query_embs @ proto_chunk.T

        if use_scatter_reduce:
            index = class_chunk.view(1, -1).expand(batch_size, -1)
            scores.scatter_reduce_(1, index, similarity, reduce="amax", include_self=True)
        else:
            for cls in class_chunk.unique().tolist():
                mask = class_chunk == cls
                cls_max = similarity[:, mask].max(dim=1).values
                scores[:, cls] = torch.maximum(scores[:, cls], cls_max)

    return scores


# -----------------------------------------------------------------------------
# Confusion helpers and metrics
# -----------------------------------------------------------------------------


def load_confusion_graph(path: str, label2idx: Mapping[str, int], logger: logging.Logger) -> Tuple[Dict[str, List[str]], List[str]]:
    if not path:
        return {}, []
    if not os.path.exists(path):
        logger.warning(f"confusion_json not found: {path}")
        return {}, []

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    graph: Dict[str, List[str]] = {}
    nodes = set()
    for src, dsts in raw.items():
        src = str(src).strip()
        if src not in label2idx:
            continue
        valid: List[str] = []
        for dst in dsts:
            dst = str(dst).strip()
            if dst in label2idx and dst != src:
                valid.append(dst)
        graph[src] = sorted(set(valid))
        nodes.add(src)
        nodes.update(valid)

    return graph, sorted(nodes)


def reciprocal_rank_for_label(sorted_indices: torch.Tensor, gt_idx: int) -> Tuple[int, float]:
    positions = (sorted_indices == gt_idx).nonzero(as_tuple=False)
    if positions.numel() == 0:
        return int(sorted_indices.numel()) + 1, 0.0
    rank = int(positions[0].item()) + 1
    return rank, 1.0 / rank


def describe_latency(latencies_ms: Sequence[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    sorted_vals = sorted(latencies_ms)
    p95_index = min(len(sorted_vals) - 1, max(0, int(math.ceil(0.95 * len(sorted_vals))) - 1))
    return {
        "mean_ms": float(statistics.mean(sorted_vals)),
        "median_ms": float(statistics.median(sorted_vals)),
        "p95_ms": float(sorted_vals[p95_index]),
        "min_ms": float(sorted_vals[0]),
        "max_ms": float(sorted_vals[-1]),
    }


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


def fpr_at_tpr95(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """FPR when 95% of OOD samples are accepted. Returns -1.0 if undefined."""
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


def summarize_binary_path(fallback: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    fallback = fallback.detach().bool().cpu()
    targets = targets.detach().bool().cpu()
    if targets.numel() == 0:
        return {
            "path_selection_accuracy": -1.0,
            "id_fallback_rate": -1.0,
            "ood_fallback_rate": -1.0,
            "fallback_rate_overall": -1.0,
        }
    result: Dict[str, float] = {
        "path_selection_accuracy": float((fallback == targets).float().mean().item()),
        "fallback_rate_overall": float(fallback.float().mean().item()),
    }
    id_mask = ~targets
    ood_mask = targets
    result["id_fallback_rate"] = float(fallback[id_mask].float().mean().item()) if bool(id_mask.any().item()) else -1.0
    result["ood_fallback_rate"] = float(fallback[ood_mask].float().mean().item()) if bool(ood_mask.any().item()) else -1.0
    return result


def find_top_confusions(confusion_rows: Sequence[Mapping[str, Any]], labels: Sequence[str], topn: int = 20) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for row in confusion_rows:
        gt = str(row["gt_label"])
        for pred in labels:
            if pred == gt:
                continue
            count = int(row.get(pred, 0))
            if count > 0:
                pairs.append({"gt_label": gt, "pred_label": pred, "count": count})
    pairs.sort(key=lambda x: (-x["count"], x["gt_label"], x["pred_label"]))
    return pairs[:topn]


def make_empty_retrieval_bucket(k_values: Sequence[int]) -> Dict[str, Any]:
    return {
        "total": 0,
        "rr_sum": 0.0,
        "hits": {int(k): 0 for k in k_values},
    }


def update_retrieval_bucket(bucket: Dict[str, Any], sorted_indices: torch.Tensor, gt_idx: int, k_values: Sequence[int]) -> None:
    rank, rr = reciprocal_rank_for_label(sorted_indices, gt_idx)
    bucket["total"] += 1
    bucket["rr_sum"] += rr
    sorted_list = sorted_indices.detach().cpu().tolist()
    for k in k_values:
        bucket["hits"][int(k)] += int(gt_idx in sorted_list[: min(k, len(sorted_list))])


def finalize_retrieval_bucket(bucket: Dict[str, Any], k_values: Sequence[int]) -> Dict[str, float]:
    total = int(bucket["total"])
    result: Dict[str, float] = {
        "num_known_queries": float(total),
        "mrr": float(bucket["rr_sum"] / max(total, 1)),
    }
    for k in k_values:
        result[f"top{k}_accuracy"] = float(bucket["hits"][int(k)] / max(total, 1))
    if total == 0:
        result["mrr"] = -1.0
        for k in k_values:
            result[f"top{k}_accuracy"] = -1.0
    return result


def get_community_names(checkpoint: Mapping[str, Any], num_real_communities: int) -> Dict[int, str]:
    idx2label_raw = checkpoint.get("idx2label", {}) if isinstance(checkpoint, Mapping) else {}
    idx2label = mapping_int_keys(idx2label_raw)
    communities = checkpoint.get("communities", []) if isinstance(checkpoint, Mapping) else []
    result: Dict[int, str] = {}
    for cid in range(num_real_communities):
        names: List[str] = []
        if cid < len(communities):
            for class_idx in communities[cid]:
                try:
                    names.append(str(idx2label.get(int(class_idx), int(class_idx))))
                except Exception:
                    names.append(str(class_idx))
        result[cid] = "|".join(names) if names else str(cid)
    result[num_real_communities] = "__virtual_out_of_42_diseases_or_pests__"
    return result


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    adapted_proto_embs: torch.Tensor,
    frozen_proto_embs: torch.Tensor,
    proto_class_indices: torch.Tensor,
    idx2label: Mapping[int, str],
    args: argparse.Namespace,
    device: torch.device,
    logger: logging.Logger,
    confusion_class_names: Sequence[str],
    community_names: Mapping[int, str],
    ood_threshold: float,
    ood_margin_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    model.eval()
    autocast_ctx = get_autocast(device, args.precision)
    k_values = parse_k_values(args.k_values)
    max_k = min(max(k_values), len(idx2label))
    num_classes = len(idx2label)

    retrieval_metrics: Dict[str, Dict[str, Dict[str, Any]]] = {
        path: {
            subset: make_empty_retrieval_bucket(k_values)
            for subset in ["known_all", "id_known", "ood_known"]
        }
        for path in ["selected", "adapted", "frozen"]
    }

    per_class_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            **{f"selected_hit@{k}": 0 for k in k_values},
            **{f"adapted_hit@{k}": 0 for k in k_values},
            **{f"frozen_hit@{k}": 0 for k in k_values},
        }
    )

    predictions_rows: List[Dict[str, Any]] = []
    jsonl_rows: List[Dict[str, Any]] = []
    confusion_rows: List[Dict[str, Any]] = []

    confusion_set = set(confusion_class_names)
    confusion_label_order = list(confusion_class_names)
    confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    q_virtual_all: List[torch.Tensor] = []
    ood_targets_all: List[torch.Tensor] = []
    fallback_all: List[torch.Tensor] = []

    encode_ms_per_query: List[float] = []
    score_ms_per_query: List[float] = []
    total_ms_per_query: List[float] = []

    processed = 0

    with torch.no_grad():
        for step, (images, labels, label_names, paths, is_ood) in enumerate(test_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            is_ood = is_ood.to(device, non_blocking=True).bool()
            batch_size = images.size(0)

            synchronize_if_needed(device)
            t0 = time.perf_counter()
            with autocast_ctx():
                outputs = model.encode_image_for_inference(
                    images,
                    ood_threshold=ood_threshold,
                    ood_margin_threshold=ood_margin_threshold,
                    
                )
                query_adapted = outputs["adapted_embedding"].float()
                query_frozen = outputs["frozen"].float()
            synchronize_if_needed(device)
            t1 = time.perf_counter()

            with autocast_ctx():
                adapted_scores = class_scores_from_prototypes_exact(
                    query_embs=query_adapted,
                    proto_embs=adapted_proto_embs,
                    proto_class_indices=proto_class_indices,
                    num_classes=num_classes,
                    prototype_chunk_size=args.prototype_chunk_size,
                )
                frozen_scores = class_scores_from_prototypes_exact(
                    query_embs=query_frozen,
                    proto_embs=frozen_proto_embs,
                    proto_class_indices=proto_class_indices,
                    num_classes=num_classes,
                    prototype_chunk_size=args.prototype_chunk_size,
                )
                fallback_mask = outputs["fallback_mask"].detach().bool()
                selected_scores = torch.where(fallback_mask.unsqueeze(1), frozen_scores, adapted_scores)
            synchronize_if_needed(device)
            t2 = time.perf_counter()

            selected_top_scores, selected_top_indices = torch.topk(selected_scores, k=max_k, dim=1, largest=True, sorted=True)
            adapted_top_scores, adapted_top_indices = torch.topk(adapted_scores, k=max_k, dim=1, largest=True, sorted=True)
            frozen_top_scores, frozen_top_indices = torch.topk(frozen_scores, k=max_k, dim=1, largest=True, sorted=True)

            selected_sorted_full = torch.argsort(selected_scores, dim=1, descending=True)
            adapted_sorted_full = torch.argsort(adapted_scores, dim=1, descending=True)
            frozen_sorted_full = torch.argsort(frozen_scores, dim=1, descending=True)

            encode_ms = (t1 - t0) * 1000.0 / max(batch_size, 1)
            score_ms = (t2 - t1) * 1000.0 / max(batch_size, 1)
            total_ms = (t2 - t0) * 1000.0 / max(batch_size, 1)
            encode_ms_per_query.extend([encode_ms] * batch_size)
            score_ms_per_query.extend([score_ms] * batch_size)
            total_ms_per_query.extend([total_ms] * batch_size)

            q_virtual_all.append(outputs["q_virtual"].detach().float().cpu())
            ood_targets_all.append(is_ood.detach().long().cpu())
            fallback_all.append(fallback_mask.detach().long().cpu())

            route_probs_cpu = outputs["route_probs"].detach().float().cpu()
            top_real_community = route_probs_cpu[:, : model.num_real_communities].argmax(dim=1)
            q_virtual_cpu = outputs["q_virtual"].detach().float().cpu()
            q_real_max_cpu = outputs["q_real_max"].detach().float().cpu()
            margin_cpu = outputs["router_margin_virtual_vs_real"].detach().float().cpu()
            fallback_cpu = fallback_mask.detach().cpu()

            for i in range(batch_size):
                gt_idx = int(labels[i].item())
                gt_label = str(label_names[i])
                gt_known = gt_idx >= 0
                ood_target = bool(is_ood[i].item())
                route_path = "frozen_clip" if bool(fallback_cpu[i].item()) else "adapted"

                selected_ranked_indices = selected_top_indices[i].detach().cpu().tolist()
                selected_ranked_scores = [float(x) for x in selected_top_scores[i].detach().cpu().tolist()]
                selected_ranked_labels = [idx2label[int(x)] for x in selected_ranked_indices]

                adapted_ranked_indices = adapted_top_indices[i].detach().cpu().tolist()
                adapted_ranked_scores = [float(x) for x in adapted_top_scores[i].detach().cpu().tolist()]
                adapted_ranked_labels = [idx2label[int(x)] for x in adapted_ranked_indices]

                frozen_ranked_indices = frozen_top_indices[i].detach().cpu().tolist()
                frozen_ranked_scores = [float(x) for x in frozen_top_scores[i].detach().cpu().tolist()]
                frozen_ranked_labels = [idx2label[int(x)] for x in frozen_ranked_indices]

                if gt_known:
                    subsets = ["known_all", "ood_known" if ood_target else "id_known"]
                    for subset in subsets:
                        update_retrieval_bucket(
                            retrieval_metrics["selected"][subset], selected_sorted_full[i].detach().cpu(), gt_idx, k_values
                        )
                        update_retrieval_bucket(
                            retrieval_metrics["adapted"][subset], adapted_sorted_full[i].detach().cpu(), gt_idx, k_values
                        )
                        update_retrieval_bucket(
                            retrieval_metrics["frozen"][subset], frozen_sorted_full[i].detach().cpu(), gt_idx, k_values
                        )

                    per_class_stats[gt_label]["total"] += 1
                    for k in k_values:
                        per_class_stats[gt_label][f"selected_hit@{k}"] += int(gt_idx in selected_ranked_indices[: min(k, max_k)])
                        per_class_stats[gt_label][f"adapted_hit@{k}"] += int(gt_idx in adapted_ranked_indices[: min(k, max_k)])
                        per_class_stats[gt_label][f"frozen_hit@{k}"] += int(gt_idx in frozen_ranked_indices[: min(k, max_k)])

                    if gt_label in confusion_set:
                        pred1_label = selected_ranked_labels[0]
                        pred_col = pred1_label if pred1_label in confusion_set else "__outside_confusion__"
                        confusion_matrix[gt_label][pred_col] += 1

                    selected_rank_of_gt, selected_rr = reciprocal_rank_for_label(selected_sorted_full[i].detach().cpu(), gt_idx)
                    adapted_rank_of_gt, adapted_rr = reciprocal_rank_for_label(adapted_sorted_full[i].detach().cpu(), gt_idx)
                    frozen_rank_of_gt, frozen_rr = reciprocal_rank_for_label(frozen_sorted_full[i].detach().cpu(), gt_idx)
                else:
                    selected_rank_of_gt = adapted_rank_of_gt = frozen_rank_of_gt = -1
                    selected_rr = adapted_rr = frozen_rr = -1.0

                row: Dict[str, Any] = {
                    "filepath": paths[i],
                    "gt_label": gt_label,
                    "gt_known_in_prototype_csv": int(gt_known),
                    "gt_is_ood_or_non_42": int(ood_target),
                    "route_path": route_path,
                    "fallback_to_frozen_clip": int(bool(fallback_cpu[i].item())),
                    "q_virtual": round(float(q_virtual_cpu[i].item()), 8),
                    "q_real_max": round(float(q_real_max_cpu[i].item()), 8),
                    "router_margin_virtual_vs_real": round(float(margin_cpu[i].item()), 8),
                    "top_real_community_id": int(top_real_community[i].item()),
                    "top_real_community_members": community_names.get(int(top_real_community[i].item()), ""),
                    "selected_top1_pred": selected_ranked_labels[0],
                    "selected_top1_score": selected_ranked_scores[0],
                    "adapted_top1_pred": adapted_ranked_labels[0],
                    "adapted_top1_score": adapted_ranked_scores[0],
                    "frozen_top1_pred": frozen_ranked_labels[0],
                    "frozen_top1_score": frozen_ranked_scores[0],
                    "selected_rank_of_gt": selected_rank_of_gt,
                    "adapted_rank_of_gt": adapted_rank_of_gt,
                    "frozen_rank_of_gt": frozen_rank_of_gt,
                    "selected_reciprocal_rank": selected_rr,
                    "adapted_reciprocal_rank": adapted_rr,
                    "frozen_reciprocal_rank": frozen_rr,
                    "encode_ms_per_query": round(encode_ms, 6),
                    "score_ms_per_query": round(score_ms, 6),
                    "total_ms_per_query": round(total_ms, 6),
                }
                for pos in range(max_k):
                    row[f"selected_top{pos + 1}_label"] = selected_ranked_labels[pos]
                    row[f"selected_top{pos + 1}_score"] = selected_ranked_scores[pos]
                    row[f"adapted_top{pos + 1}_label"] = adapted_ranked_labels[pos]
                    row[f"adapted_top{pos + 1}_score"] = adapted_ranked_scores[pos]
                    row[f"frozen_top{pos + 1}_label"] = frozen_ranked_labels[pos]
                    row[f"frozen_top{pos + 1}_score"] = frozen_ranked_scores[pos]
                predictions_rows.append(row)

                jsonl_rows.append(
                    {
                        "filepath": paths[i],
                        "gt_label": gt_label,
                        "gt_known_in_prototype_csv": bool(gt_known),
                        "gt_is_ood_or_non_42": ood_target,
                        "route": {
                            "path": route_path,
                            "fallback_to_frozen_clip": bool(fallback_cpu[i].item()),
                            "q_virtual": float(q_virtual_cpu[i].item()),
                            "q_real_max": float(q_real_max_cpu[i].item()),
                            "router_margin_virtual_vs_real": float(margin_cpu[i].item()),
                            "top_real_community_id": int(top_real_community[i].item()),
                            "top_real_community_members": community_names.get(int(top_real_community[i].item()), ""),
                        },
                        "rank_of_gt": {
                            "selected": selected_rank_of_gt,
                            "adapted": adapted_rank_of_gt,
                            "frozen": frozen_rank_of_gt,
                        },
                        "latency_ms": {"encode": encode_ms, "score": score_ms, "total": total_ms},
                        "topk": {
                            "selected": [
                                {
                                    "rank": j + 1,
                                    "label": selected_ranked_labels[j],
                                    "score": selected_ranked_scores[j],
                                    "internal_idx": selected_ranked_indices[j],
                                }
                                for j in range(len(selected_ranked_indices))
                            ],
                            "adapted": [
                                {
                                    "rank": j + 1,
                                    "label": adapted_ranked_labels[j],
                                    "score": adapted_ranked_scores[j],
                                    "internal_idx": adapted_ranked_indices[j],
                                }
                                for j in range(len(adapted_ranked_indices))
                            ],
                            "frozen": [
                                {
                                    "rank": j + 1,
                                    "label": frozen_ranked_labels[j],
                                    "score": frozen_ranked_scores[j],
                                    "internal_idx": frozen_ranked_indices[j],
                                }
                                for j in range(len(frozen_ranked_indices))
                            ],
                        },
                    }
                )

            processed += batch_size
            if step % args.log_interval == 0 or step == len(test_loader):
                selected_known = finalize_retrieval_bucket(retrieval_metrics["selected"]["known_all"], k_values)
                logger.info(
                    f"[Eval] step={step}/{len(test_loader)} processed={processed} "
                    f"selected_top1={selected_known.get('top1_accuracy', -1):.4f} "
                    f"selected_mrr={selected_known.get('mrr', -1):.4f} "
                    f"fallback_rate={torch.cat(fallback_all).float().mean().item() if fallback_all else 0.0:.4f} "
                    f"latency_ms={statistics.mean(total_ms_per_query):.3f}"
                )

    all_q_virtual = torch.cat(q_virtual_all, dim=0) if q_virtual_all else torch.empty(0)
    all_ood_targets = torch.cat(ood_targets_all, dim=0).long() if ood_targets_all else torch.empty(0, dtype=torch.long)
    all_fallback = torch.cat(fallback_all, dim=0).long() if fallback_all else torch.empty(0, dtype=torch.long)

    summary: Dict[str, Any] = {
        "num_queries": int(processed),
        "num_classes": int(num_classes),
        "num_prototypes": int(adapted_proto_embs.size(0)),
        "k_values": k_values,
        "scoring_mode": "exact_dense_dual_bank_scoring",
        "prototype_source": "image",
        "ood_threshold": float(ood_threshold),
        "ood_margin_threshold": float(ood_margin_threshold),
        "use_ood_margin_rule": bool(args.use_ood_margin_rule),
        "latency_ms_per_query": {
            "encode": describe_latency(encode_ms_per_query),
            "score_dual_bank": describe_latency(score_ms_per_query),
            "total": describe_latency(total_ms_per_query),
        },
        "retrieval": {},
        "routing_ood": {},
    }

    for path_name in ["selected", "adapted", "frozen"]:
        summary["retrieval"][path_name] = {}
        for subset in ["known_all", "id_known", "ood_known"]:
            summary["retrieval"][path_name][subset] = finalize_retrieval_bucket(
                retrieval_metrics[path_name][subset], k_values
            )

    if all_q_virtual.numel() > 0:
        q_threshold_pred = (all_q_virtual >= ood_threshold).long()
        q_threshold_acc = (
            float((q_threshold_pred == all_ood_targets).float().mean().item())
            if all_ood_targets.numel() > 0 and int(all_ood_targets.max().item()) != int(all_ood_targets.min().item())
            else -1.0
        )
        summary["routing_ood"] = {
            "num_id_targets": int((all_ood_targets == 0).sum().item()),
            "num_ood_targets": int((all_ood_targets == 1).sum().item()),
            "q_virtual_auroc": binary_ood_auroc(all_q_virtual, all_ood_targets),
            "q_virtual_fpr95": fpr_at_tpr95(all_q_virtual, all_ood_targets),
            "q_threshold_accuracy": q_threshold_acc,
            "q_virtual_mean_id": float(all_q_virtual[all_ood_targets == 0].mean().item()) if bool((all_ood_targets == 0).any().item()) else -1.0,
            "q_virtual_mean_ood": float(all_q_virtual[all_ood_targets == 1].mean().item()) if bool((all_ood_targets == 1).any().item()) else -1.0,
            **summarize_binary_path(all_fallback.bool(), all_ood_targets.bool()),
        }

    per_class_rows: List[Dict[str, Any]] = []
    for class_name in sorted(per_class_stats.keys()):
        total_cls = int(per_class_stats[class_name]["total"])
        row = {"class_name": class_name, "num_queries": total_cls}
        for k in k_values:
            row[f"selected_recall@{k}"] = per_class_stats[class_name][f"selected_hit@{k}"] / max(total_cls, 1)
            row[f"adapted_recall@{k}"] = per_class_stats[class_name][f"adapted_hit@{k}"] / max(total_cls, 1)
            row[f"frozen_recall@{k}"] = per_class_stats[class_name][f"frozen_hit@{k}"] / max(total_cls, 1)
            row[f"selected_hits@{k}"] = per_class_stats[class_name][f"selected_hit@{k}"]
            row[f"adapted_hits@{k}"] = per_class_stats[class_name][f"adapted_hit@{k}"]
            row[f"frozen_hits@{k}"] = per_class_stats[class_name][f"frozen_hit@{k}"]
        per_class_rows.append(row)

    if confusion_class_names:
        confusion_queries = sum(sum(confusion_matrix[gt].values()) for gt in confusion_label_order)
        confusion_correct = sum(confusion_matrix[gt].get(gt, 0) for gt in confusion_label_order)
        summary["confusion_subset_selected_path"] = {
            "num_classes": len(confusion_class_names),
            "num_queries": confusion_queries,
            "top1_accuracy": confusion_correct / max(confusion_queries, 1),
        }

        columns = list(confusion_label_order) + ["__outside_confusion__"]
        for gt in confusion_label_order:
            row = {"gt_label": gt}
            row_total = sum(confusion_matrix[gt].values())
            row["num_queries"] = row_total
            for pred in columns:
                row[pred] = confusion_matrix[gt].get(pred, 0)
            confusion_rows.append(row)

        summary["confusion_subset_selected_path"]["top_confusions"] = find_top_confusions(
            confusion_rows, confusion_label_order
        )

    return summary, predictions_rows, jsonl_rows, per_class_rows, confusion_rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_root = Path(args.output_dir)
    output_dir = make_timestamped_output_dir(output_root)
    args.output_root = str(output_root)
    args.output_dir = str(output_dir)

    logger, log_path = setup_logging(output_dir)
    device = get_device(args.device)

    logger.info(f"Device: {device}")
    logger.info(f"Output root: {output_root}")
    logger.info(f"Run output dir: {output_dir}")
    logger.info(f"Log path: {log_path}")
    for key, value in vars(args).items():
        logger.info(f"ARG | {key} = {value}")

    checkpoint = load_checkpoint(args.checkpoint_path, device)  # 加载训练好的模型checkpoint。
    state_dict = unwrap_state_dict(checkpoint)  # 从checkpoint 中提取真正的模型参数。
    model, image_size, feature_dim, num_real_communities = instantiate_virtual_cohi_model(  # 调用instantiate_virtual_cohi_model构建模型，并加载权重。
        args, checkpoint, state_dict, device, logger
    )
    ood_threshold, ood_margin_threshold = recover_thresholds(args, checkpoint)  # 回复OOD路由阈值
    logger.info(
        f"Recovered image_size={image_size}, feature_dim={feature_dim}, "
        f"num_real_communities={num_real_communities}, virtual_community_id={num_real_communities}"
    )
    logger.info(
        f"Routing thresholds: ood_threshold={ood_threshold}, "
        f"ood_margin_threshold={ood_margin_threshold}, use_margin_rule={args.use_ood_margin_rule}"
    )

    checkpoint_label2idx = checkpoint.get("label2idx", {}) if isinstance(checkpoint, Mapping) else {}
    id_label_set: Optional[Set[str]] = None
    if args.id_labels_from_checkpoint and isinstance(checkpoint_label2idx, Mapping) and checkpoint_label2idx:
        id_label_set = {str(k) for k in checkpoint_label2idx.keys()}
        logger.info(f"ID/42-class label set recovered from checkpoint: {len(id_label_set)} labels")
    else:
        logger.info("ID/OOD targets will rely only on CSV is_ood/force_ood/unknown-label rules.")

    community_names = get_community_names(checkpoint, num_real_communities)

    records, label2idx, idx2label = parse_image_prototype_csv(args)
    if checkpoint_label2idx != label2idx: raise ValueError("label mismatch")
    logger.info("Prototype source: image")
    logger.info(f"Global MKG classes from prototype CSV: {len(label2idx)}")
    logger.info(f"Prototype image records parsed: {len(records)}")

    _, confusion_class_names = load_confusion_graph(args.confusion_json, label2idx, logger)
    logger.info(f"Confusion subset classes after intersection with prototype CSV: {len(confusion_class_names)}")

    transform = build_transform(image_size)
    datasets: List[Dataset] = []
    if args.test_csv:
        main_dataset = EvalQueryDataset(
            csv_file=args.test_csv,
            label2idx=label2idx,
            transform=transform,
            image_column=args.test_image_column,
            label_column=args.test_label_column,
            is_ood_column=args.test_is_ood_column,
            image_root=args.test_root,
            force_ood=False,
            allow_unknown_labels=args.allow_unknown_labels,
            id_label_set=id_label_set,
        )
        datasets.append(main_dataset)
        logger.info(f"Main test queries: {len(main_dataset)}")

    if args.ood_test_csv:
        ood_dataset = EvalQueryDataset(
            csv_file=args.ood_test_csv,
            label2idx=label2idx,
            transform=transform,
            image_column=args.ood_image_column,
            label_column=args.ood_label_column,
            is_ood_column=args.test_is_ood_column,
            image_root=args.ood_test_root,
            force_ood=True,
            allow_unknown_labels=args.allow_unknown_labels,
            id_label_set=id_label_set,
        )
        datasets.append(ood_dataset)
        logger.info(f"Extra forced-OOD queries: {len(ood_dataset)}")

    if not datasets:
        raise RuntimeError("No evaluation dataset was provided. Please pass --test_csv and/or --ood_test_csv.")

    test_dataset: Dataset
    if len(datasets) == 1:
        test_dataset = datasets[0]
    else:
        test_dataset = ConcatDataset(datasets)
    logger.info(f"Total eval queries: {len(test_dataset)} | Num classes in eval mapping: {len(label2idx)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    adapted_proto_embs, frozen_proto_embs, proto_class_indices, class_to_proto_indices, proto_metadata = (
        build_dual_prototype_banks_from_images(
            model=model,
            records=records,
            label2idx=label2idx,
            image_size=image_size,
            batch_size=args.proto_batch_size,
            num_workers=args.num_workers,
            device=device,
            precision=args.precision,
            logger=logger,
        )
    )

    if int(adapted_proto_embs.size(1)) != int(feature_dim) or int(frozen_proto_embs.size(1)) != int(feature_dim):
        raise ValueError(
            f"Prototype embedding dims adapted={adapted_proto_embs.size(1)}, frozen={frozen_proto_embs.size(1)} "
            f"do not match model query embedding dim {feature_dim}."
        )

    missing_proto_classes = [name for name, idx in label2idx.items() if idx not in class_to_proto_indices]
    if missing_proto_classes:
        raise ValueError(f"The following classes have no usable prototype entries: {missing_proto_classes[:20]}")

    logger.info(
        f"Dual prototype banks ready: adapted_shape={tuple(adapted_proto_embs.shape)}, "
        f"frozen_shape={tuple(frozen_proto_embs.shape)}, classes={len(class_to_proto_indices)}, "
        f"avg_proto_per_class={adapted_proto_embs.size(0) / max(len(class_to_proto_indices), 1):.3f}"
    )

    summary, prediction_rows, jsonl_rows, per_class_rows, confusion_rows = evaluate(
        model=model,
        test_loader=test_loader,
        adapted_proto_embs=adapted_proto_embs,
        frozen_proto_embs=frozen_proto_embs,
        proto_class_indices=proto_class_indices,
        idx2label=idx2label,
        args=args,
        device=device,
        logger=logger,
        confusion_class_names=confusion_class_names,
        community_names=community_names,
        ood_threshold=ood_threshold,
        ood_margin_threshold=ood_margin_threshold,
    )

    summary_path = resolve_output_file_path(args.summary_json, output_dir, "summary.json")
    predictions_csv_path = resolve_output_file_path(args.predictions_csv, output_dir, "per_query_topk_with_routes.csv")
    predictions_jsonl_path = resolve_output_file_path(args.predictions_jsonl, output_dir, "per_query_topk_with_routes.jsonl")
    per_class_csv_path = resolve_output_file_path(args.per_class_csv, output_dir, "per_class_recall_dual_path.csv")
    confusion_csv_path = resolve_output_file_path(args.confusion_csv, output_dir, "confusion_subset_selected_path.csv")

    save_json(summary, summary_path)
    save_csv(prediction_rows, predictions_csv_path)
    save_jsonl(jsonl_rows, predictions_jsonl_path)
    save_csv(per_class_rows, per_class_csv_path)
    if confusion_rows:
        save_csv(confusion_rows, confusion_csv_path)

    save_json(vars(args), output_dir / "args.json")
    save_json(label2idx, output_dir / "label2idx.json")
    save_json({str(k): v for k, v in idx2label.items()}, output_dir / "idx2label.json")
    save_json(proto_metadata, output_dir / "prototype_metadata.json")
    save_json(community_names, output_dir / "community_names.json")

    logger.info("========== Evaluation Summary ==========")
    for key, value in summary.items():
        logger.info(f"{key}: {value}")
    logger.info(f"Saved summary: {summary_path}")
    logger.info(f"Saved per-query CSV: {predictions_csv_path}")
    logger.info(f"Saved per-query JSONL: {predictions_jsonl_path}")
    logger.info(f"Saved per-class CSV: {per_class_csv_path}")
    if confusion_rows:
        logger.info(f"Saved confusion CSV: {confusion_csv_path}")


if __name__ == "__main__":
    main()
