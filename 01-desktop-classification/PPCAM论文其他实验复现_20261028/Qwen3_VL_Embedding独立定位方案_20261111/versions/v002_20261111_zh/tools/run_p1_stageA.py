# -*- coding: utf-8 -*-
"""P1：阶段A 小样本判方向（方案 V1 §11）。

规模：12 类 × 4 组 × 亮暗两版 = 96 图；每区域三种预固定裁剪（正常/偏紧/带上下文）。
输出：top-1、macro-F1、允许集合准确率、类内/类间分离度、亮暗一致性。

判读口径（预先登记）：
- 随机基线 1/12 ≈ 8.3%；
- 类间余弦差 < 0.01 → 判定"背景主导"，先改输入而不是模型；
- P1 结果只作探索，不进论文。
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_pylibs"))

MODEL_DIR = ROOT / "_models" / "Qwen3-VL-Embedding-2B"
WRAPPER = MODEL_DIR / "scripts" / "qwen3_vl_embedding.py"
DATA = Path(
    r"C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028"
    r"\Qwen_PSAM_多模态形态定位_20261107\review\区域文本真实形态12类_20261107\dataset"
)
OUT = ROOT / "runs" / "p1_stageA"

GROUPS_PER_CLASS = 4
BATCH = 4
VARIANTS = ("normal", "tight", "context")
SHRINK = 0.85
EXPAND = 1.25


def load_rows() -> list[dict]:
    rows = []
    with (DATA / "regions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def select(rows: list[dict]) -> list[dict]:
    """每类取 4 个几何组（按 group_id 排序，确定性），亮暗两版都要。"""
    by_class: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("split") != "validation":
            continue
        by_class[r["category_id"]][r["group_id"]].append(r)

    picked: list[dict] = []
    for cid in sorted(by_class):
        groups = sorted(by_class[cid])[:GROUPS_PER_CLASS]
        for gid in groups:
            picked.extend(sorted(by_class[cid][gid], key=lambda r: r["id"]))
    return picked


def crop_box(box, variant: str, w: int, h: int):
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = x2 - x1, y2 - y1
    scale = 1.0 if variant == "normal" else (SHRINK if variant == "tight" else EXPAND)
    nw, nh = bw * scale, bh * scale
    nx1, ny1 = cx - nw / 2, cy - nh / 2
    nx2, ny2 = cx + nw / 2, cy + nh / 2
    nx1 = max(0.0, min(nx1, w)); ny1 = max(0.0, min(ny1, h))
    nx2 = max(0.0, min(nx2, w)); ny2 = max(0.0, min(ny2, h))
    if nx2 - nx1 < 8 or ny2 - ny1 < 8:
        return None
    return (int(nx1), int(ny1), int(nx2), int(ny2))


def main() -> int:
    import numpy as np
    import torch
    from PIL import Image

    from src.qwen_adapter import QwenEmbeddingAdapter
    from src.semantic_eval import (
        allowed_set_accuracy,
        class_separation,
        confusion_matrix,
        group_sim_matrix,
        macro_f1_report,
        predict_top1,
    )
    from src.textbank import load_text_bank

    OUT.mkdir(parents=True, exist_ok=True)
    bank = load_text_bank(ROOT / "bank" / "text_bank.json")
    group_ids = bank.group_ids()
    gid_to_idx = {g: i for i, g in enumerate(group_ids)}
    allowed = {
        gid_to_idx[g]: [gid_to_idx[x] for x in bank.allowed_set(g)]
        for g in group_ids
    }

    rows = select(load_rows())
    samples = []
    for r in rows:
        samples.append(r)
    n_regions = sum(len(r["regions"]) for r in samples)
    print(f"selected images={len(samples)} regions={n_regions} "
          f"crops≈{n_regions * len(VARIANTS)}", flush=True)

    adapter = QwenEmbeddingAdapter(model_dir=str(MODEL_DIR), wrapper_path=str(WRAPPER), dtype="float16")
    t0 = time.time()
    adapter.load()
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

    # 文本：12 组 × 4 条主描述
    main_texts = bank.texts_by_purpose("main")
    text_vec: dict[str, np.ndarray] = {}
    for gid in group_ids:
        text_vec[gid] = adapter.embed_texts(list(main_texts[gid]))
    print(f"text encoded: {sum(len(v) for v in text_vec.values())} sentences", flush=True)

    # 图像：三种裁剪
    records = []          # (image_id, group_id, category, variant, emb)
    crops_by_variant: dict[str, list] = defaultdict(list)
    meta_by_variant: dict[str, list] = defaultdict(list)

    t0 = time.time()
    for i, r in enumerate(samples):
        img = Image.open(DATA / r["image"]).convert("RGB")
        W, H = img.size
        for reg in r["regions"]:
            for variant in VARIANTS:
                box = crop_box(reg["bbox_xyxy_original"], variant, W, H)
                if box is None:
                    continue
                crops_by_variant[variant].append(img.crop(box))
                meta_by_variant[variant].append(
                    {"image_id": r["id"], "group": r["group_id"],
                     "category": r["category_id"], "brightness": r["brightness"], "box": box}
                )
        if (i + 1) % 24 == 0:
            print(f"  prepared {i + 1}/{len(samples)} images", flush=True)
    print(f"crop prep {time.time() - t0:.1f}s", flush=True)

    embs = {}
    for variant in VARIANTS:
        crops = crops_by_variant[variant]
        vecs = []
        t0 = time.time()
        for s in range(0, len(crops), BATCH):
            vecs.append(adapter.embed_images(crops[s:s + BATCH]))
        embs[variant] = np.concatenate(vecs, axis=0)
        dt = time.time() - t0
        print(f"  encoded {variant}: {len(crops)} crops in {dt:.1f}s "
              f"({1000 * dt / max(len(crops), 1):.0f} ms/crop)", flush=True)

    result: dict = {
        "stage": "P1",
        "n_images": len(samples),
        "n_regions": n_regions,
        "groups_per_class": GROUPS_PER_CLASS,
        "variants": {},
        "adapter": adapter.stats(),
        "random_baseline": 1.0 / len(group_ids),
    }

    sims_exact: dict[str, np.ndarray] = {}
    for variant in VARIANTS:
        meta = meta_by_variant[variant]
        y_true = [gid_to_idx[m["category"]] for m in meta]
        sim, ids = group_sim_matrix(embs[variant], {g: text_vec[g] for g in group_ids})
        assert ids == group_ids
        sims_exact[variant] = np.asarray(sim, dtype=np.float64)
        y_pred = list(predict_top1(sim))
        rep = macro_f1_report(y_true, y_pred, len(group_ids))
        sep = class_separation(embs[variant], y_true)
        acc_allowed = allowed_set_accuracy(y_true, y_pred, allowed)
        cm = confusion_matrix(y_true, y_pred, len(group_ids))

        # 亮暗一致性：同组同区域、不同亮度版本的预测是否相同
        by_key = defaultdict(dict)
        for m, p in zip(meta, y_pred):
            by_key[(m["group"], m["box"])][m["brightness"]] = int(p)
        pairs = [(v.get("dim"), v.get("bright")) for v in by_key.values()
                 if v.get("dim") is not None and v.get("bright") is not None]
        agree = sum(int(a == b) for a, b in pairs) / len(pairs) if pairs else float("nan")

        result["variants"][variant] = {
            "n": len(meta),
            "accuracy": rep.accuracy,
            "macro_f1": rep.macro_f1,
            "allowed_set_accuracy": acc_allowed,
            "separation": sep,
            "brightness_agreement": agree,
            "n_brightness_pairs": len(pairs),
            "per_class_f1": {group_ids[c]: v["f1"] for c, v in rep.per_class.items()},
            "confusion": cm.tolist(),
            "pred_distribution": {group_ids[i]: int((np.array(y_pred) == i).sum())
                                  for i in range(len(group_ids))},
            # 每组对所有裁剪的平均相似度：用于判断是否存在文本偏置（某组系统性高）
            "group_mean_sim": {group_ids[g]: float(sim[:, g].mean()) for g in range(len(group_ids))},
            "sim_matrix": [[round(float(x), 4) for x in row] for row in sim],
            "y_true": [int(v) for v in y_true],
            "y_pred": [int(v) for v in y_pred],
        }
        print(f"[{variant}] acc={rep.accuracy:.3f} macroF1={rep.macro_f1:.3f} "
              f"allowedAcc={acc_allowed:.3f} intra={sep['intra_mean']:.4f} "
              f"inter={sep['inter_mean']:.4f} gap={sep['gap']:.4f} "
              f"brightAgree={agree:.3f}", flush=True)

    result["group_ids"] = group_ids
    # 保存嵌入、相似度矩阵（float32 全精度）与元数据，供离线复算；
    # 注意：JSON 里的 sim_matrix 为便于阅读做了 4 位小数舍入，离线计算必须用这里的 npz。
    np.savez_compressed(
        OUT / "embeddings.npz",
        **{f"emb_{v}": embs[v] for v in VARIANTS},
        **{f"sim_{v}": sims_exact[v].astype(np.float32) for v in VARIANTS},
        **{f"meta_{v}": np.array([json.dumps(m, ensure_ascii=False) for m in meta_by_variant[v]])
           for v in VARIANTS},
    )
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "result.json", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        tb = traceback.format_exc()
        print(tb, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "failure.json").write_text(
            json.dumps({"stage": "P1", "ok": False, "traceback": tb}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        sys.exit(1)
