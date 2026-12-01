"""Phase 1 (v2) — inventory of reusable data, splits, events and frozen embeddings.

Checks, without assuming anything about the data:
  * positive images / boxes / batches / dates
  * negative (non-vortex) images and how many have window embeddings
  * continuous observation frames available for future temporal work
  * frozen text embeddings and text banks
  * frozen region / window image embeddings and their coverage per split
  * event (date-group) structure and the number of independent events per split
  * what can and cannot be supported by the available supervision

Outputs
    results/phase1_data/inventory.json
    results/phase1_data/split_coverage.csv
    results/phase1_data/embedding_inventory.csv
    reports/V2_Data_Audit.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2common import load_annotations, load_config, save_csv, save_json, setup_logger, split_table  # noqa: E402

OUT = ROOT / "results" / "phase1_data"
REPORTS = ROOT / "reports"


def main() -> None:
    cfg = load_config()
    log = setup_logger("phase1_data", REPORTS)
    OUT.mkdir(parents=True, exist_ok=True)
    ann, neg = load_annotations(cfg)
    split = split_table(cfg)
    smap = dict(zip(split["image_id"], split["split"]))

    # ---------- embeddings inventory ----------
    base_emb = Path(cfg["paths"]["base_emb"])
    rows = []
    for scale in ["small", "medium", "large"]:
        idx = pd.read_csv(base_emb / "patches" / f"patches_{scale}_index.csv")
        rows.append({"asset": f"windows_{scale}", "n_vectors": len(idx),
                     "n_images": idx["image_id"].nunique(), "dim": 2048,
                     "note": "v1 cache (150 positive + 60 negative images)"})
    v2neg = ROOT / "data" / "embeddings"
    for scale in ["small", "medium", "large"]:
        p = v2neg / f"neg_windows_{scale}_index.csv"
        if p.exists():
            idx = pd.read_csv(p)
            rows.append({"asset": f"neg_windows_{scale}_v2", "n_vectors": len(idx),
                         "n_images": idx["image_id"].nunique(), "dim": 2048,
                         "note": "newly encoded non-vortex windows (rejection test)"})
    for f, name in [("target_crops/pos_crop_f1.0.npy", "pos_crop_f1.0"),
                    ("target_crops/pos_crop_f1.25.npy", "pos_crop_f1.25"),
                    ("target_crops/pos_crop_f1.5.npy", "pos_crop_f1.5"),
                    ("target_crops/pos_crop_f2.0.npy", "pos_crop_f2.0"),
                    ("target_crops/neg_crop_random.npy", "neg_crop_random"),
                    ("target_crops/pos_random_crop.npy", "pos_random_crop(IGNORE)")]:
        e = np.load(base_emb / f)
        rows.append({"asset": name, "n_vectors": int(e.shape[0]), "n_images": np.nan,
                     "dim": int(e.shape[1]), "note": "region crops (v1 cache)"})
    t = np.load(base_emb / "text" / "text_embeddings.npy")
    rows.append({"asset": "text_bank", "n_vectors": int(t.shape[0]), "n_images": np.nan,
                 "dim": int(t.shape[1]), "note": "156 texts (T0/T1/T2/T3/I0/ambiguous)"})
    emb_df = pd.DataFrame(rows)
    save_csv(OUT / "embedding_inventory.csv", emb_df.to_dict("records"))

    # ---------- split coverage ----------
    cov = []
    for sp in ["train", "val", "test"]:
        pos_ids = set(split[(split["split"] == sp) & (split["label"] == 1)]["image_id"])
        neg_ids = set(split[(split["split"] == sp) & (split["label"] == 0)]["image_id"])
        cov.append({
            "split": sp,
            "n_pos_images": len(pos_ids), "n_neg_images": len(neg_ids),
            "n_pos_events": split[(split["split"] == sp) & (split["label"] == 1)]["date_group"].nunique(),
            "n_neg_events": split[(split["split"] == sp) & (split["label"] == 0)]["date_group"].nunique(),
            "pos_with_windows": int(len(pos_ids & set(pd.read_csv(base_emb / "patches/patches_medium_index.csv")["image_id"]))),
        })
    cov_df = pd.DataFrame(cov)
    save_csv(OUT / "split_coverage.csv", cov_df.to_dict("records"))

    # ---------- continuous frames ----------
    ev = Path(cfg["paths"]["data_root"]) / "Event"
    frames = sorted(ev.glob("*.png")) if ev.exists() else []
    dates = sorted({f.name.split("_")[1] for f in frames if "_" in f.name})
    yrd = Path(cfg["paths"]["data_root"]) / "Yellow River Station All-sky imager aurora dataset"
    yr_frames = len(list(yrd.rglob("*.jpg"))) if yrd.exists() else 0

    inv = {
        "n_positive_images": int(len(ann)),
        "n_positive_boxes": int(len(ann)),
        "positive_batches": ann["batch"].value_counts().to_dict(),
        "positive_dates": int(ann["date_group"].replace("", np.nan).nunique()),
        "n_negative_images": int(len(neg)),
        "negative_dates": int(neg["date_group"].nunique()),
        "split_sizes": split["split"].value_counts().to_dict(),
        "split_by_class": {f"{k[0]}_{k[1]}": int(v) for k, v in split.groupby(["split", "label"]).size().items()},
        "event_pack_Event_frames": len(frames),
        "event_pack_dates": dates,
        "yrs_dataset_frames": yr_frames,
        "text_vectors": int(t.shape[0]),
        "box_median_wh": [float(ann["box_w"].median()), float(ann["box_h"].median())],
        "annotation_complete_known": bool(ann["annotation_complete"].notna().any()),
        "morphology_label_known": bool(ann["morphology_label"].notna().any()),
        "supervision_notes": {
            "positives": "150 human-confirmed (model-assisted) boxes; annotation_complete unknown",
            "negatives": "204 non-vortex whole images (directory-convention label); random crops inheritable",
            "ignore": "150 random crops of vortex images + all unannotated windows of vortex images",
        },
    }
    save_json(OUT / "inventory.json", inv)
    write_report(inv, emb_df, cov_df, log)
    log.info("phase1 inventory written")
    print("PHASE1_OK")


def write_report(inv, emb_df, cov_df, log):
    L = ["# V2 Data Audit（可用数据与监督能力核对）\n",
         "本阶段只使用**现有**数据与**已缓存**的 Qwen3-VL-Embedding，不请求任何新的外部标注。\n",
         "## 1. 图像与标注\n",
         f"- 正样本：{inv['n_positive_images']} 张 440×440 ASI，各 1 个人工确认框；中位框 {inv['box_median_wh'][0]:.0f}×{inv['box_median_wh'][1]:.0f} px。",
         f"- 负样本：{inv['n_negative_images']} 张非涡旋整图（目录约定标签）。",
         f"- 正样本可解析观测日期：{inv['positive_dates']} 个日期组；负样本：{inv['negative_dates']} 个。",
         f"- `annotation_complete` 已知？{inv['annotation_complete_known']}；`morphology_label` 已知？{inv['morphology_label_known']}。",
         "",
         "## 2. 划分与事件独立性\n",
         "沿用 v1 的事件级（日期组）60/20/20 划分：\n"]
    L.append("| split | 正图 | 负图 | 正事件 | 负事件 | 正图已有窗口 embedding |")
    L.append("|---|---|---|---|---|---|")
    for _, r in cov_df.iterrows():
        L.append(f"| {r['split']} | {r['n_pos_images']} | {r['n_neg_images']} | {r['n_pos_events']} | "
                 f"{r['n_neg_events']} | {r['pos_with_windows']} |")
    L += ["",
          "**独立事件数量**：测试集正类事件数见上表，是评价置信区间宽度的上限来源；"
          "同一图像衍生的多个 Patch 从不被当作独立事件。",
          "",
          "## 3. 冻结 embedding 资产\n",
          "| 资产 | 向量数 | 维 | 说明 |", "|---|---|---|---|"]
    for _, r in emb_df.iterrows():
        L.append(f"| {r['asset']} | {r['n_vectors']} | {r['dim']} | {r['note']} |")
    L += ["",
          "## 4. 连续观测帧（可复用于后续时序工作，本阶段不使用）\n",
          f"- `data/Event`：{inv['event_pack_Event_frames']} 帧 PNG（10 s 间隔，日期 {', '.join(inv['event_pack_dates'])}）。",
          f"- Yellow River Station 数据集：{inv['yrs_dataset_frames']} 帧 JPG（arc/drapery/hotspot/radial 四类，无涡旋框）。",
          "- 这些帧**没有**涡旋框标注，且与本阶段 150 张带框图不是同一次观测，因此不用于训练或测试。",
          "",
          "## 5. 监督能力的明确边界\n",
          "| 用途 | 可用样本 | 说明 |", "|---|---|---|"]
    L.append("| 正区域 | 150 个框 × 4 档上下文 | 框为模型辅助人工确认，`annotation_complete` 未知 |")
    L.append("| 可靠负区域 | 204 个非涡旋整图的随机裁剪 | 图像级非涡旋标签可继承到其任意子区域 |")
    L.append("| IGNORE 区域 | 150 个涡旋图像随机裁剪 + 所有未标注窗口 | **不得**作为负样本 |")
    L.append("| 困难负样本 | 从 204 个可靠负区域中按语义相似度筛选 | 仍属可靠标签 |")
    L.append("| AP50 / mAP | 不可计算 | 标注不完整（v1 已建立的规则） |")
    L += ["",
          "## 6. 结论\n",
          "1. 可以在**不新增标注**的前提下构建跨模态区域训练集：150 正区域（含上下文扩展）+ 204 可靠负区域；",
          "2. 事件级划分与事件级交叉验证均可执行（日期组数量足够做 5 折）；",
          "3. 连续帧存在但无涡旋标注，本阶段仅记录为后续时序研究的可用资源；",
          "4. 实例级 AP 仍不可计算，所有报告只使用 Recall@K / Pointing / IoU / 图像级 FPR。"]
    (REPORTS / "V2_Data_Audit.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
