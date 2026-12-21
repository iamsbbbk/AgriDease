"""Portable single-image inference for the CoHi14 k2_mix + EA-RAG system."""
import argparse
import csv
import json
import logging
from pathlib import Path

import torch
from torch.nn.functional import normalize
from PIL import Image

FIELDS = ('实体', '关系', '主张', '宿主', '器官', '阶段', '条件', '层级')
TYPES = {'鉴别': ('症状', '形态鉴别'), '条件': ('发生条件',)}


def retrieve(kg, entity, kind):
    allowed = (*TYPES[kind], '鉴别细节', '确认方法')
    facts, lines = [], []
    for fact in kg:
        if fact['实体'] != entity or fact['关系'] not in allowed:
            continue
        if not fact.get('来源') or not fact.get('主张'):
            raise ValueError("Missing evidence or provenance")
        line = '｜'.join(fact[k] for k in FIELDS)
        if len(lines) == 8 or len('\n'.join(lines + [line])) > 2000:
            break
        lines.append(line)
        facts.append(fact)
    return '\n'.join(lines), facts


def prompt(entity, question, evidence):
    material = '资料如下，地区和条件不得泛化。\n' + evidence + '\n' if evidence else ''
    return ('视觉初判为' + entity + '。' + question + '\n' + material +
            '请用一段自然中文直接回答读者，约100字。写出病虫害名称，若给定初判请保持该初判。'
            '区分照片所见、背景知识和现场核查方法。不能确定的地方要说明，资料不足就明确指出，'
            '不要臆测现场条件，不输出编号或标题。')


def k2_mix(query, gallery, targets, classes):
    """[batch, 2, dim] × [gallery_size, 2, dim] -> [batch, classes]."""
    if query.shape[1] != 2 or gallery.shape[1] != 2:
        raise ValueError("Expected frozen and adapted branches")
    if targets.numel() != len(gallery) or torch.any((targets < 0) | (targets >= classes)):
        raise ValueError("Invalid gallery labels")
    groups = [torch.where(targets == c)[0] for c in range(classes)]
    if any(len(g) < 2 for g in groups):
        raise ValueError("Every class needs at least two training images")
    q, bank = normalize(query.float(), dim=-1), normalize(gallery.float(), dim=-1)
    scores = []
    for j in range(2):
        sim = torch.cat([q[:, j] @ part.T for part in bank[:, j].split(4096)], 1)
        scores.append(torch.stack([sim[:, g].topk(2, dim=1).values.mean(1)
                                   for g in groups], 1))
    result = (scores[0] + scores[1]) * 0.5
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite scores")
    return result


@torch.inference_mode()
def identify(args, image):
    import clip
    import eval_cohi as E
    from train_cohi import resize14
    dev = torch.device('cuda')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    labels = ck['label2idx']
    if set(labels.values()) != set(range(42)) or len(labels) != 42:
        raise ValueError("Expected 42 contiguous class IDs")
    defaults = dict.fromkeys(('image_size num_real_communities cortical_bottleneck '
                              'expert_bottleneck router_hidden router_topk router_temperature '
                              'cortical_scale_init hippocampal_scale_init dropout').split(), -1)
    model, size, _, communities = E.instantiate_virtual_cohi_model(
        argparse.Namespace(clip_weights=str(args.clip), **defaults), ck,
        E.unwrap_state_dict(ck), dev, logging.getLogger(__name__))
    if (size, communities) != (336, 19):
        raise ValueError("Not the CoHi14 configuration")
    model.eval()
    frozen = clip.load(str(args.clip), device=dev, jit=False)[0].eval().requires_grad_(False)
    resize14(frozen, size)
    transform = E.build_transform(size)

    def encode(batch):
        x = torch.stack(batch).to(dev)
        f = frozen.encode_image(x)
        return torch.stack([(f / f.norm(dim=-1, keepdim=True)).float(),
                            model.encode_image(x)['adapted_embedding'].float()], 1)

    with args.gallery.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    paths = [Path(r['full_path']).resolve(strict=True) for r in rows]
    if len(paths) != 10519 or len(set(paths)) != len(paths) or args.image.resolve() in paths:
        raise ValueError("Expected a training-only gallery of 10,519 unique paths")
    targets = torch.tensor([labels[r['disease_name']] for r in rows], device=dev)
    banks = []
    for i in range(0, len(paths), 128):
        batch = []
        for path in paths[i:i+128]:
            with Image.open(path) as sample:
                batch.append(transform(sample.convert('RGB')))
        banks.append(encode(batch))
    scores = k2_mix(encode([transform(image)]), torch.cat(banks), targets, 42)
    return {v: k for k, v in labels.items()}[scores.argmax(1).item()]


@torch.inference_mode()
def generate(directory, image, text):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    chat = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                         {'type': 'text', 'text': text}]}]
    formatted = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[formatted], images=[image], padding=True, return_tensors='pt').to('cuda')
    batch['pixel_values'] = batch['pixel_values'].bfloat16()
    result = net.generate(**batch, do_sample=False, max_new_tokens=240, use_cache=True)
    return processor.batch_decode(result[:, batch['input_ids'].shape[1]:],
                                  skip_special_tokens=True)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('clip', 'checkpoint', 'gallery', 'image', 'kg', 'qwen'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--kind', choices=TYPES, required=True)
    parser.add_argument('--question', required=True)
    args = parser.parse_args()
    if not args.clip.is_file() or not args.qwen.is_dir():
        parser.error('Expected local CLIP file and Qwen directory')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('A BF16-capable CUDA GPU is required')
    with Image.open(args.image) as src:
        image = src.convert('RGB')
    entity = identify(args, image)
    torch.cuda.empty_cache()
    kg = json.loads(args.kg.read_text(encoding='utf-8-sig'))
    evidence, facts = retrieve(kg, entity, args.kind)
    answer = generate(args.qwen, image, prompt(entity, args.question, evidence))
    print(json.dumps({'entity': entity, 'answer': answer, 'retrieved_facts': facts},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
