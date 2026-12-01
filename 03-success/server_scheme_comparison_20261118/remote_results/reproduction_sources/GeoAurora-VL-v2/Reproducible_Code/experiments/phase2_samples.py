"""Phase 2 (v2) — build the cross-modal region training set.

Regions
-------
positive   : human-confirmed vortex box, 4 context expansions (1.0 = exact box)
negative   : random crop of a non-vortex whole image        (reliable label)
ignore     : random crop of a vortex image (unannotated area) — NEVER used as negative

Each region keeps image_id, event (date group), split, fold, both coordinates
(crop box and GT box), source file and label provenance.

Hard negatives (Phase 4) are selected *inside the reliable negative pool* by base
Qwen semantic score; the unverified ignore regions are only recorded for analysis.

Geometry targets (Phase 6) come from the frozen AGSE features of the same crops
(winding coherence `winding_M2`, curvature high fraction, skeleton continuity)
together with their reliability `q_g`.

Outputs
    data/regions/regions.csv              one row per region (train/val/test view)
    data/regions/hard_negative_summary.csv
    reports/V2_Sample_Construction.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2common import event_folds, l2, load_annotations, load_config, load_json, save_csv, setup_logger, split_table  # noqa: E402

OUT = ROOT / "data" / "regions"


def main() -> None:
    cfg = load_config()
    log = setup_logger("phase2_samples", ROOT / "reports")
    OUT.mkdir(parents=True, exist_ok=True)
    base = Path(cfg["paths"]["base_emb"]) / "target_crops"
    ann, neg = load_annotations(cfg)
    split = split_table(cfg)
    folds = event_folds(cfg, n_folds=cfg["eval"]["folds"])
    fold_map = dict(zip(folds["image_id"], folds["fold"]))
    split_map = dict(zip(split["image_id"], split["split"]))
    date_map = dict(zip(split["image_id"], split["date_group"].astype(str)))
    path_map = dict(zip(ann["image_id"], ann["path"]))
    path_map.update(dict(zip(neg["image_id"], neg["path"])))
    gt_map = {r["image_id"]: r["box_xyxy"] for _, r in ann.iterrows()}

    rows = []
    # ---- positives: 4 context expansions ----
    for f in cfg["regions"]["pos_factors"]:
        idx = pd.read_csv(base / f"pos_crop_f{f}_index.csv")
        for _, r in idx.iterrows():
            rows.append({
                "region_id": f"pos_{r['image_id']}_f{f}",
                "image_id": r["image_id"], "label": 1, "role": "positive",
                "factor": float(f), "crop_xyxy": r["crop_xyxy"], "gt_box_xyxy": r["gt_box_xyxy"],
                "image_path": path_map.get(r["image_id"], ""),
                "source_file": f"pos_crop_f{f}.npy", "pack": "pos",
                "split": split_map.get(r["image_id"], ""), "fold": fold_map.get(r["image_id"], -1),
                "date_group": date_map.get(r["image_id"], ""),
                "provenance": "human-confirmed box (model-assisted), context expansion",
            })
    # ---- reliable negatives ----
    nidx = pd.read_csv(base / "neg_crop_random_index.csv")
    for _, r in nidx.iterrows():
        rows.append({
            "region_id": f"neg_{r['image_id']}",
            "image_id": r["image_id"], "label": 0, "role": "negative",
            "factor": 1.0, "crop_xyxy": r["crop_xyxy"], "gt_box_xyxy": "",
            "image_path": path_map.get(r["image_id"], ""),
            "source_file": "neg_crop_random.npy", "pack": "neg",
            "split": split_map.get(r["image_id"], ""), "fold": fold_map.get(r["image_id"], -1),
            "date_group": date_map.get(r["image_id"], ""),
            "provenance": "random crop of a non-vortex whole image (directory label)",
        })
    # ---- ignore regions (unverified) ----
    iidx = pd.read_csv(base / "pos_random_crop_index.csv")
    for _, r in iidx.iterrows():
        rows.append({
            "region_id": f"ign_{r['image_id']}",
            "image_id": r["image_id"], "label": -1, "role": "ignore",
            "factor": 1.0, "crop_xyxy": r["crop_xyxy"], "gt_box_xyxy": r["gt_box_xyxy"],
            "image_path": path_map.get(r["image_id"], ""),
            "source_file": "pos_random_crop.npy", "pack": "ign",
            "split": split_map.get(r["image_id"], ""), "fold": fold_map.get(r["image_id"], -1),
            "date_group": date_map.get(r["image_id"], ""),
            "provenance": "random crop of a vortex image — unverified area, IGNORE label",
        })
    df = pd.DataFrame(rows)

    # ---- geometry targets from v1 AGSE features ----
    # v1 item ids: gt_<image> (GT box), nr_<image> (negative random crop), wr_<image> (within-image random)
    geo = pd.read_csv(cfg["paths"]["v1_geom_regions"])
    gmap = dict(zip(geo["item_id"], geo.to_dict("records")))

    def geom_item(region_id: str, role: str) -> str:
        image_id = region_id.split("_", 1)[1]
        if role == "positive":
            image_id = image_id.rsplit("_f", 1)[0]
            return f"gt_{image_id}"
        if role == "negative":
            return f"nr_{image_id[4:]}" if image_id.startswith("neg_") else f"nr_{image_id}"
        return f"wr_{image_id[4:]}" if image_id.startswith("ign_") else f"wr_{image_id}"

    for col in ["q_g", "winding_M2", "winding_coverage", "kappa_hifrac_abs_s2", "struct_continuity",
                "topo_n_paths", "struct_coverage", "img_std", "img_mean"]:
        vals = []
        for _, r in df.iterrows():
            rec = gmap.get(geom_item(r["region_id"], r["role"]), {})
            vals.append(rec.get(col, np.nan))
        df[col] = vals
    df["winding_valid"] = (df["q_g"].fillna(0) >= 0.20) & df["winding_M2"].notna()

    # ---- hard negatives: top semantic-score reliable negatives ----
    text_bank = cfg["text"]["pos_bank"]
    from v2common import load_text_bank

    eV, eN = load_text_bank(cfg, text_bank)
    cV = l2(eV.mean(axis=0, keepdims=True))[0]
    cN = l2(eN.mean(axis=0, keepdims=True))[0]
    neg_mask = df["pack"] == "neg"
    emb_neg = np.load(base / "neg_crop_random.npy")
    s_neg = l2(emb_neg) @ cV - l2(emb_neg) @ cN
    thr = float(np.quantile(s_neg, 1 - cfg["regions"]["hard_negative_fraction"]))
    order = pd.Series(s_neg, index=df[neg_mask].index)
    df.loc[neg_mask, "base_sem"] = s_neg
    df.loc[neg_mask, "hard_negative"] = (df.loc[neg_mask, "base_sem"] >= thr).astype(int)
    df["hard_negative"] = df["hard_negative"].fillna(0).astype(int)
    # unverified regions: only recorded for analysis
    ign_mask = df["pack"] == "ign"
    emb_ign = np.load(base / "pos_random_crop.npy")
    df.loc[ign_mask, "base_sem"] = l2(emb_ign) @ cV - l2(emb_ign) @ cN
    df["high_sim_unverified"] = ((df["pack"] == "ign") &
                                 (df["base_sem"] >= float(np.quantile(s_neg, 0.9)))).astype(int)

    save_csv(OUT / "regions.csv", df.to_dict("records"))
    summary = (df.groupby(["pack", "split"]).size().rename("n").reset_index()
               .merge(df.groupby(["pack", "split"])["hard_negative"].sum().rename("n_hard").reset_index(),
                      on=["pack", "split"], how="left"))
    save_csv(OUT / "hard_negative_summary.csv", summary.to_dict("records"))
    log.info("regions: %s", df.groupby(["pack", "split"]).size().to_dict())
    log.info("hard negatives: %d / %d", int(df["hard_negative"].sum()), int((df.pack == "neg").sum()))

    write_report(cfg, df, summary, thr, log)
    print("PHASE2_OK")


def write_report(cfg, df, summary, thr, log):
    L = ["# V2 Sample Construction（跨模态区域训练样本）\n",
         "## 1. 区域来源与标签规则\n",
         "| 角色 | 来源 | 数量 | 标签 | 是否用于训练 |", "|---|---|---|---|---|"]
    for role, src, note, used in [
        ("positive", "150 个人工确认框 × 4 档上下文 (1.0/1.25/1.5/2.0)", "human-confirmed box", True),
        ("negative", "204 张非涡旋整图的随机裁剪", "directory label (inheritable)", True),
        ("ignore", "150 张涡旋图像的随机裁剪（未核验区域）", "IGNORE", False),
    ]:
        n = int((df.role == role).sum())
        L.append(f"| {role} | {src} | {n} | {note} | {'是' if used else '否'} |")
    L += ["",
          "**关键规则**：涡旋图像中未被标注的区域一律为 `ignore`，"
          "既不当正样本也不当负样本——这满足了“漏标风险区域不得视为非涡旋”的要求。\n",
          "## 2. 划分\n",
          "沿用事件级（日期组）60/20/20 划分；同一图像的所有上下文扩展共享同一 split，"
          "因此不会出现同一目标同时出现在训练与测试的情况。\n",
          "| pack | split | 数量 | 其中困难负样本 |", "|---|---|---|---|"]
    for _, r in summary.iterrows():
        L.append(f"| {r['pack']} | {r['split']} | {r['n']} | {int(r['n_hard'])} |")
    L += ["",
          f"## 3. 困难负样本（Phase 4 的监督来源）\n",
          f"在**可靠的** 204 个负区域中，按原始 Qwen 语义分数 `cos(E,c_V)−cos(E,c_N)` 取最高的 "
          f"{int(cfg['regions']['hard_negative_fraction']*100)}%（阈值 {thr:.4f}），共 "
          f"{int(df.hard_negative.sum())} 个。它们仍是“非涡旋整图”的子区域，标签可信。\n",
          f"另有 {int(df.high_sim_unverified.sum())} 个**未核验**区域（涡旋图的随机裁剪）语义分数很高，"
          "只记录供分析，**不参与训练**。\n",
          "## 4. 几何监督（Phase 6）\n",
          f"- 有 q_g ≥ 0.20 且卷绕特征有效的区域：{int(df.winding_valid.sum())} / {len(df)}。",
          "- 正则化目标为卷绕连贯度 `winding_M2 = coverage²·|W|`，并按 q_g 加权；",
          "- 几何不可靠（q_g < 0.20）的区域**不参与**几何正则项，避免用噪声监督。",
          "",
          "## 5. 产物\n",
          "- `data/regions/regions.csv`：每行含 region_id、image_id、label、role、factor、"
          "crop_xyxy、gt_box_xyxy、image_path、source_file、split、fold、date_group、provenance、"
          "几何特征与 hard_negative 标记；",
          "- 对比实验里所有方法共用这份表，因此候选集合与标签完全一致。"]
    (ROOT / "reports" / "V2_Sample_Construction.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
