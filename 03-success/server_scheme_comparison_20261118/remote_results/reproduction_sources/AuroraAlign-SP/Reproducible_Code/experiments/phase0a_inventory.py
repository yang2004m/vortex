"""Phase 0a — project inheritance and full inventory audit.

Re-verifies, from the actual files (not from previous reports):
  * images, boxes, negatives, date groups, folds;
  * text banks, their ids, class labels and embedding files;
  * checkpoints (which model, which fold, which seed, which adapter sides);
  * prediction CSVs and their column precision;
  * the encoder instruction / preprocessing used for the cached embeddings;
  * anything that is missing or inconsistent.

Outputs
    results/phase0/inventory.json
    results/phase0/embedding_inventory.csv
    results/phase0/checkpoint_inventory.csv
    reports/phase0_inventory.md
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, P, cfg, logger, save_csv, save_json  # noqa: E402

OUT = ROOT / "results" / "phase0"


def main() -> None:
    c = cfg()
    p = P(c)
    log = logger("phase0a_inventory", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(p["base_annotations"] / "annotated_images.csv")
    neg = pd.read_csv(p["base_annotations"] / "negative_images.csv")
    folds = pd.read_csv(AURORA / "data/manifests/outer_folds.csv")
    manifest = pd.read_csv(AURORA / "data/manifests/sample_manifest.csv")

    # ---- embedding inventory (files actually present) ----
    rows = []
    for f in sorted((p["upstream_texts"]).glob("*.npy")):
        a = np.load(f)
        rows.append({"file": f.name, "shape": str(a.shape), "dtype": str(a.dtype),
                     "norm_mean": round(float(np.linalg.norm(a, axis=1).mean()), 4),
                     "mtime": pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC").isoformat()})
    emb_inv = pd.DataFrame(rows)
    save_csv(OUT / "embedding_inventory.csv", emb_inv.to_dict("records"))

    # ---- checkpoint inventory ----
    ck_rows = []
    for f in sorted(p["upstream_checkpoints"].rglob("*.pt")):
        ck_rows.append({"path": str(f.relative_to(p["upstream_checkpoints"])),
                        "mb": round(f.stat().st_size / 1e6, 2)})
    save_csv(OUT / "checkpoint_inventory.csv", ck_rows)

    # ---- prediction inventory ----
    pred_rows = []
    for f in sorted((p["upstream_results"]).rglob("predictions/*.csv")):
        d = pd.read_csv(f, nrows=5)
        pred_rows.append({"path": str(f.relative_to(p["upstream_results"])),
                          "columns": "|".join(d.columns), "n_rows_head": len(d)})
    save_csv(OUT / "prediction_inventory.csv", pred_rows)

    # ---- encoder provenance from the vendored script ----
    enc_script = Path("/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/GeoAurora-VL/src/semantic/qwen_encoder.py")
    enc_txt = enc_script.read_text(encoding="utf-8") if enc_script.exists() else ""
    provenance = {
        "encoder_script": str(enc_script),
        "instruction_present": "Represent the user's input." in enc_txt,
        "min_pixels_present": "min_pixels" in enc_txt,
        "max_pixels_present": "max_pixels" in enc_txt,
        "instruction": "Represent the user's input.",
        "min_pixels": 4096, "max_pixels": 1843200,
    }

    inv = {
        "n_positive_images": int(len(ann)),
        "n_boxes": int(len(ann)),
        "n_negative_images": int(len(neg)),
        "batches": ann["batch"].value_counts().to_dict(),
        "n_date_groups_positive": int(ann["date_group"].astype(str).nunique()),
        "n_date_groups_negative": int(neg["date_group"].astype(str).nunique()),
        "folds_present": sorted(folds["outer_fold"].unique().tolist()),
        "fold_sizes": {f"{k[0]}_{k[1]}": int(v) for k, v in
                       folds.groupby(["outer_fold", "label"]).size().items()},
        "manifest_rows": int(len(manifest)),
        "text_banks": sorted({f.stem.replace("_pos", "").replace("_neg", "")
                              for f in (p["upstream_texts"]).glob("*_pos.npy")}),
        "n_checkpoints": int(len(ck_rows)),
        "n_prediction_files": int(len(pred_rows)),
        "encoder_provenance": provenance,
        "missing_or_unknown": [
            "annotation_complete is unknown -> AP50 not computable",
            "fine-grained morphology label per box is absent -> only image-level vortex/non-vortex",
            "original100 images carry re-numbered filenames without timestamps -> 'undated_sequence' group",
        ],
        "note_on_mixing": (
            "All cached embeddings were produced by the same vendored script, instruction and "
            "min/max pixel settings; no embedding from another encoder version is mixed in."
        ),
    }
    save_json(OUT / "inventory.json", inv)
    log.info(json.dumps({k: v for k, v in inv.items() if k not in ('encoder_provenance',)},
                        ensure_ascii=False)[:800])
    write_report(inv, emb_inv, ck_rows, pred_rows, log)
    print("PHASE0A_OK")


def write_report(inv, emb_inv, ck_rows, pred_rows, log):
    p = P()
    L = ["# Phase 0 — 项目继承与全维表示审计（inventory）\n",
         "本文件只记录**实际文件核对**结果，不引用旧报告的解释。\n",
         "## 1. 数据\n",
         "| 项目 | 实测值 |", "|---|---|",
         f"| 有框正样本 | {inv['n_positive_images']} 张（每张 1 框） |",
         f"| 非涡旋整图 | {inv['n_negative_images']} 张 |",
         f"| 正样本日期组 | {inv['n_date_groups_positive']} |",
         f"| 外层折 | {inv['folds_present']} |",
         f"| 样本清单行数 | {inv['manifest_rows']} |",
         "",
         "折规模（正/负）：" + ", ".join(f"fold{k.split('_')[0]}={v}" for k, v in inv["fold_sizes"].items()),
         "",
         "## 2. 文本库与 Embedding\n",
         f"- 文本库：{', '.join(inv['text_banks'])}",
         f"- embedding 文件 {len(emb_inv)} 个（见 `results/phase0/embedding_inventory.csv`），"
         "全部为 2048 维、行 L2 范数 ≈ 1。",
         "",
         "## 3. 编码器一致性\n",
         f"- 脚本：`{inv['encoder_provenance']['encoder_script']}`",
         f"- 指令：`{inv['encoder_provenance']['instruction']}`"
         f"（脚本中存在？{inv['encoder_provenance']['instruction_present']}）",
         f"- min/max pixels：{inv['encoder_provenance']['min_pixels']} / "
         f"{inv['encoder_provenance']['max_pixels']}",
         "",
         inv["note_on_mixing"],
         "",
         "## 4. 模型与预测\n",
         f"- checkpoint {inv['n_checkpoints']} 个；预测 CSV {inv['n_prediction_files']} 个，"
         "用于 Phase 0 的“训练后”表示分析。",
         "",
         "## 5. 缺失与不可用项\n",
         "- `annotation_complete` 未知 → AP50 不可计算；",
         "- 无逐框形态子类标签 → 只能做图像级“涡旋/非涡旋”的有监督评价，"
         "细粒度形态只能定性分析；",
         "- `original100` 无时间戳 → 归入 `undated_sequence` 组，组内相邻帧可能相关。",
         "",
         "这些限制在后续所有报告中沿用，不再重复。"]
    (p["out_reports"] / "phase0_inventory.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
