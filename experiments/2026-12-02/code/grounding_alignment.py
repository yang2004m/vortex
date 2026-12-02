"""Fit and evaluate crop-to-own-caption alignment on date-disjoint observations."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Embedder, RETRIEVAL_INSTRUCTION, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import area, pixel_box
from aurora_qwen.joint_experiment import adapted_vectors
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import read_jsonl, write_json, write_jsonl
from strict_date_recheck import split_audit


def target_text(caption):
    """Conservatively map marked visual details to English, omitting frame directions."""
    cues = (
        (r"暗心|暗核|暗芯|暗兜|暗腔|暗窝|暗核心", "partly surrounding a darker interior"),
        (r"暗隙|窄暗缝|暗沟|暗缝", "with a dark gap between nearby bright strands"),
        (r"钩尖|勾尖|钩端|卷尖|钩状|钩形|钩头|弯成.{0,3}钩", "with a hook-shaped curved tip"),
        (r"回返|回折|折回|折返|返回|回卷段|回钩段|钩回段|绕回", "with a bright segment turning back"),
        (r"两股|双股|两条亮|两线|并行|平行|并排", "beside a second bright strand"),
        (r"粗亮|宽亮|宽白|宽带|粗白|宽弧", "with a broad luminous band"),
        (r"收细|渐细|变细|细亮|细弧", "with a narrow bright segment"),
        (r"亮度饱和|过曝|饱和白", "with a very bright section"),
        (r"断开|断续|断裂|截断", "with an interrupted bright segment"),
    )
    clauses = []
    for pattern, phrase in cues:
        matches = re.finditer(pattern, caption)
        if any(not re.search(r"没有|并无|不见|未见|看不见|无法确认|看不出|不能确认|难确认|难判断",
                             caption[max(0, m.start() - 7):m.start()]) for m in matches):
            clauses.append(phrase)
    return ", ".join(["a locally curling auroral arc", *clauses[:3]]) + "."


def paired_sample(rows, annotations, cap, seed):
    """Sample one reviewed region per selected capture, stratified by class."""
    by_label = {label: {} for label in (0, 1)}
    shuffled = rows.copy()
    random.Random(seed).shuffle(shuffled)
    for row in shuffled:
        raw = annotations[row["id"]]
        label = row["label"]
        if row["capture"] in by_label[label]:
            continue
        region_key, status = ("regions", "supports_vortex") if label else ("candidate_reviews", "other_shape")
        candidates = []
        for region in raw.get(region_key, []):
            caption = " ".join((region.get("caption_zh") or region.get("evidence") or "").split())
            box = pixel_box(region["box"], raw["size_wh"])
            if region["status"] == status and caption and box:
                candidates.append((box, caption))
        if candidates:
            box, caption = max(candidates, key=lambda item: area(item[0]))
            by_label[label][row["capture"]] = {
                **{key: row[key] for key in ("id", "capture", "date", "label")},
                "path": str(row["path"]), "region": box, "caption": caption,
                "annotation_prompt": target_text(caption) if label else None,
            }
    # A capture can have discordantly labeled processing variants. Keep it out of the paired gallery.
    overlap = set(by_label[0]) & set(by_label[1])
    groups = [[row for capture, row in pool.items() if capture not in overlap] for pool in by_label.values()]
    n = min(cap, *(len(group) for group in groups))
    if n < 10:
        raise ValueError("Insufficient reviewed captures")
    return [row for group in groups for row in group[:n]]


def text_vectors(encoder, captions):
    batch = encoder.cfg.models["embedding_batch_size"]
    return np.concatenate([encoder._vectors([{"text": text, "instruction": RETRIEVAL_INSTRUCTION}
                                              for text in captions[start:start + batch]])
                           for start in range(0, len(captions), batch)]).astype(np.float32)


def extract(encoder, rows, part, output):
    path = output / f"paired-{part}.npz"
    ids = [row["id"] for row in rows]
    if path.is_file():
        with np.load(path, allow_pickle=False) as prior:
            if prior["ids"].tolist() != ids:
                raise ValueError("Paired sample order differs from the feature cache")
            return prior["image"], prior["text"]
    texts = text_vectors(encoder, [row["caption"] for row in rows])
    images = []
    for start in range(0, len(rows), 8):
        batch = [open_rgb(Path(row["path"])).crop(tuple(row["region"])) for row in rows[start:start + 8]]
        images.append(adapted_vectors(encoder, batch))
        if start == 0 or start % 80 == 0 or start + 8 >= len(rows):
            print(f"Embedding paired {part} {min(start + 8, len(rows))}/{len(rows)}", flush=True)
    image = np.concatenate(images)
    np.savez_compressed(path, image=image, text=texts, ids=ids)
    return image, texts


def fit_projection(images, texts):
    """Train a shared low-rank residual head above frozen Qwen vectors."""
    rng = torch.Generator().manual_seed(42)
    x, y = (torch.from_numpy(values).float() for values in (images, texts))
    width = x.shape[1]
    down = torch.nn.Parameter(torch.randn(width, 32, generator=rng) * .015)
    up = torch.nn.Parameter(torch.zeros(32, width))
    optim = torch.optim.AdamW([down, up], lr=.001, weight_decay=.01)
    for epoch in range(8):
        losses = []
        for indices in torch.randperm(len(x), generator=rng).split(64):
            a, b = [F.normalize(v + (v @ down) @ up, dim=-1) for v in (x[indices], y[indices])]
            similarity = (a @ b.T) / .07
            target = torch.arange(len(indices))
            loss = (F.cross_entropy(similarity, target) + F.cross_entropy(similarity.T, target)) / 2
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        print(f"Projection epoch {epoch + 1}/8 pair_loss={np.mean(losses):.4f}", flush=True)
    return down.detach().numpy(), up.detach().numpy()


def transform(values, weights):
    if weights is not None:
        down, up = weights
        values = values + (values @ down) @ up
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def retrieval_scores(image, text):
    similarity = image @ text.T
    stats = {}
    for name, values in (("image_to_text", similarity), ("text_to_image", similarity.T)):
        order = np.argsort(-values, axis=1, kind="stable")
        ranks = 1 + (order == np.arange(len(values))[:, None]).argmax(axis=1)
        stats[name] = {**{f"recall@{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)},
                       "mrr": float(np.mean(1.0 / ranks))}
    stats["mean_self_pair_cosine"] = float(np.diag(similarity).mean())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("embedding_adapter", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = read_jsonl(args.manifest)
    annotations = {row["frame_id"]: row for row in manifest}
    frames = read_frames(args.manifest)
    parts = {name: [row for row in frames.values() if row["split"] == name] for name in ("train", "val", "test")}
    audit = split_audit(parts)
    samples = {part: paired_sample(rows, annotations, 256 if part == "train" else 96, 42)
               for part, rows in parts.items()}
    setup = {"manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
             "embedding_adapter": str(args.embedding_adapter), "split_audit": audit,
             "paired_images": {part: len(rows) for part, rows in samples.items()},
             "train_positive_english_prompt_counts": Counter(
                 row["annotation_prompt"] for row in samples["train"] if row["label"])}
    write_json(args.out / "alignment_setup.json", setup)
    cfg = configuration(args.config)
    with loaded(lambda: Embedder(cfg, args.embedding_adapter)) as encoder:
        features = {}
        for part, rows in samples.items():
            write_jsonl(args.out / f"pairs-{part}.jsonl", rows)
            features[part] = extract(encoder, rows, part, args.out)
    weights = fit_projection(*features["train"])
    np.savez_compressed(args.out / "projection.npz", down=weights[0], up=weights[1])
    results = {part: {name: retrieval_scores(*(transform(x, w) for x in features[part]))
                      for name, w in (("frozen", None), ("own_caption_aligned", weights))}
               for part in ("val", "test")}
    write_json(args.out / "alignment_metrics.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
