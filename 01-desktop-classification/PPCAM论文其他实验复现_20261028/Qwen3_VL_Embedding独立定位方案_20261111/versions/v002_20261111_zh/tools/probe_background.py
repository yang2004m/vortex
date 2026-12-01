# -*- coding: utf-8 -*-
"""背景混杂检验：只用图像四角（避开主结构）的裁剪，能否按类别区分？

如果"纯背景"也能高准确率预测类别，说明这套合成数据的类别差异部分来自背景纹理，
阶段A 的形态结论会被混杂，必须先处理数据而不是模型。
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_pylibs"))

MODEL_DIR = ROOT / "_models" / "Qwen3-VL-Embedding-2B"
WRAPPER = MODEL_DIR / "scripts" / "qwen3_vl_embedding.py"
DATA = Path(
    r"C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028"
    r"\Qwen_PSAM_多模态形态定位_20261107\review\区域文本真实形态12类_20261107\dataset"
)
OUT = ROOT / "runs" / "p1_stageA" / "background_probe.json"
PATCH_FRAC = 0.22
BATCH = 4


def load_selected() -> list[dict]:
    rows = [json.loads(l) for l in (DATA / "regions.jsonl").open(encoding="utf-8")]
    by_class: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("split") == "validation":
            by_class[r["category_id"]][r["group_id"]].append(r)
    out = []
    for cid in sorted(by_class):
        for gid in sorted(by_class[cid])[:4]:
            out.extend(sorted(by_class[cid][gid], key=lambda r: r["id"]))
        # 只取每类 4 组 × 亮暗
    return out


def corners(w: int, h: int, box) -> list[tuple[int, int, int, int]]:
    pw, ph = int(w * PATCH_FRAC), int(h * PATCH_FRAC)
    cands = [(0, 0), (w - pw, 0), (0, h - ph), (w - pw, h - ph)]
    out = []
    bx1, by1, bx2, by2 = box
    for x, y in cands:
        ox = max(0, min(x + pw, bx2) - max(x, bx1))
        oy = max(0, min(y + ph, by2) - max(y, by1))
        if ox * oy > 0.5 * pw * ph:      # 与主结构重叠过多则跳过
            continue
        out.append((x, y, x + pw, y + ph))
    return out


def centroid_loo(emb: np.ndarray, labels: np.ndarray, groups: np.ndarray, n_labels: int) -> np.ndarray:
    preds = np.zeros(len(labels), dtype=int)
    for i in range(len(labels)):
        mask = groups != groups[i]
        sims = np.full(n_labels, -2.0)
        vi = emb[i]
        for c in range(n_labels):
            sel = mask & (labels == c)
            if not sel.any():
                continue
            mean = emb[sel].mean(axis=0)
            sims[c] = float(vi @ (mean / (np.linalg.norm(mean) + 1e-12)))
        preds[i] = int(np.argmax(sims))
    return preds


def main() -> int:
    from PIL import Image

    from src.qwen_adapter import QwenEmbeddingAdapter
    from src.semantic_eval import macro_f1_report

    samples = load_selected()
    gids = sorted({r["category_id"] for r in samples})
    gid_to_idx = {g: i for i, g in enumerate(gids)}

    adapter = QwenEmbeddingAdapter(model_dir=str(MODEL_DIR), wrapper_path=str(WRAPPER), dtype="float16")
    adapter.load()

    crops, meta = [], []
    for r in samples:
        img = Image.open(DATA / r["image"]).convert("RGB")
        w, h = img.size
        box = r["regions"][0]["bbox_xyxy_original"]
        for cb in corners(w, h, box):
            crops.append(img.crop(cb))
            meta.append({"category": r["category_id"], "group": r["group_id"]})

    t0 = time.time()
    vecs = []
    for s in range(0, len(crops), BATCH):
        vecs.append(adapter.embed_images(crops[s:s + BATCH]))
    emb = np.concatenate(vecs, axis=0).astype(np.float64)
    dt = time.time() - t0

    labels = np.array([gid_to_idx[m["category"]] for m in meta])
    groups = np.array([m["group"] for m in meta])
    pred = centroid_loo(emb, labels, groups, len(gids))
    rep = macro_f1_report(labels, pred, len(gids))

    result = {
        "n_images": len(samples),
        "n_patches": len(crops),
        "seconds": round(dt, 1),
        "chance": 1.0 / len(gids),
        "background_only_accuracy": rep.accuracy,
        "background_only_macro_f1": rep.macro_f1,
        "per_class_f1": {gids[c]: v["f1"] for c, v in rep.per_class.items()},
        "verdict": "confounded" if rep.macro_f1 > 2.5 / len(gids) else "background_not_informative",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
