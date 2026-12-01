"""Phase 1 — Top-10 candidate pools, sparse comparison graphs, knowledge criteria."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, load_config, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from models.d8 import D8Scorer  # noqa: E402
from pairs.graph_builder import build_edges, edge_features  # noqa: E402
from pairs.knowledge import build_criteria  # noqa: E402

OUT = ROOT / "results" / "phase1"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase1_pairs", p["out_reports"])
    cfg = load_config("environment")["pairs"]
    data = load_bundle(with_candidates=True)
    folds = data.folds_df
    label = dict(zip(data.man.image_id, data.man.label))
    scorers = {f: D8Scorer(f, seed=0) for f in range(5)}
    top_rows, edge_rows, strat_rows = [], [], []
    # dev subset: folds 1-4, 30 pos + 30 neg, deterministic
    rng = np.random.default_rng(20261115)
    dev_pool = folds[folds.outer_fold.isin([1, 2, 3, 4])].copy()
    pos_ids = [i for i in dev_pool.image_id if label[i] == 1]
    neg_ids = [i for i in dev_pool.image_id if label[i] == 0]
    dev = list(rng.choice(pos_ids, 30, replace=False)) + list(rng.choice(neg_ids, 30, replace=False))
    for iid in data.candidates.images():
        rows = data.candidates.rows(iid)
        if len(rows) == 0:
            continue
        fold = int(folds[folds.image_id == iid].outer_fold.iloc[0])
        boxes = data.candidates.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        scores = scorers[fold].score(data.candidates.emb[rows])
        order = np.argsort(-scores)[:10]
        pids = data.candidates.idx.iloc[rows]["patch_id"].astype(str).tolist()
        for rank, k in enumerate(order, start=1):
            b = boxes[k]
            top_rows.append({"image_id": iid, "fold": fold, "label": int(label[iid]),
                             "rank": rank, "patch_id": pids[k], "row": int(rows[k]),
                             "xmin": b[0], "ymin": b[1], "xmax": b[2], "ymax": b[3],
                             "d8_score": float(scores[k])})
        b10 = boxes[order]
        s10 = scores[order]
        p10 = [pids[k] for k in order]
        e = build_edges(b10, s10, "P4", int(cfg["edges_per_image"]), seed=fold)
        for ef in edge_features(b10, s10, e, [int(label[iid])] * len(e)):
            edge_rows.append({"image_id": iid, "fold": fold, "label": int(label[iid]),
                              "strategy": "P4", **ef,
                              "pid_i": p10[ef["i"]], "pid_j": p10[ef["j"]]})
        if iid in dev:
            for strat in ["P0", "P1", "P2", "P3"]:
                ee = build_edges(b10, s10, strat, int(cfg["edges_per_image"]), seed=fold)
                for ef in edge_features(b10, s10, ee, [int(label[iid])] * len(e)):
                    strat_rows.append({"image_id": iid, "fold": fold, "label": int(label[iid]),
                                       "strategy": strat, **ef,
                                       "pid_i": p10[ef["i"]], "pid_j": p10[ef["j"]]})
    T = pd.DataFrame(top_rows)
    E = pd.DataFrame(edge_rows)
    S = pd.DataFrame(strat_rows)
    save_csv(p["out_proposals"] / "top10_candidates.csv", T)
    save_csv(p["out_pairs"] / "edges_P4.csv", E)
    save_csv(p["out_pairs"] / "edges_strategies_dev.csv", S)

    # connectivity check
    conn = 0
    for iid, g in E.groupby("image_id"):
        parent = list(range(10))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for _, r in g.iterrows():
            ra, rb = find(int(r.i)), find(int(r.j))
            if ra != rb:
                parent[ra] = rb
        conn += int(len({find(i) for i in range(10)}) == 1)
    # knowledge criteria
    crit = build_criteria(data.tman)
    with open(p["out_kb"] / "morphology_criteria.yaml", "w", encoding="utf-8") as fh:
        import yaml
        yaml.safe_dump(crit, fh, allow_unicode=True, sort_keys=False)
    save_json(OUT / "summary.json", {
        "n_images": int(T.image_id.nunique()), "n_candidates": len(T),
        "edges_total": len(E), "edges_connected_images": int(conn),
        "dev_images": len(dev), "criteria_dimensions": len(crit["dimensions"]),
    })
    L = [
        "# 候选对数据集审计", "",
        md_table([["图像", T.image_id.nunique()], ["Top-10 候选行", len(T)],
                  ["P4 边数", len(E)], ["平均边数", round(len(E) / T.image_id.nunique(), 2)],
                  ["连通图数量", f"{conn}/{T.image_id.nunique()}"],
                  ["开发子集图像", len(dev)]], ["项目", "值"]), "",
        "Top-10 由 D8 checkpoint 评分；边构建不使用人工框。"
        "P4 = 连通骨架 + 分数接近边 + 空间分离边 + 重叠尺度边，固定 18 条。", "",
        "## 知识维度", "",
        md_table([[k, v["n_texts"], ",".join(v["morphology_types"])]
                  for k, v in crit["dimensions"].items()],
                 ["维度", "文本数", "形态类型"]), "",
        "所有维度引用原始 Text ID，未重写文本。",
    ]
    (p["out_reports"] / "pair_dataset_audit.md").write_text("\n".join(L), encoding="utf-8")
    log.info("pairs: %s", {"images": T.image_id.nunique(), "edges": len(E), "conn": conn})
    print("PHASE1_OK")


if __name__ == "__main__":
    main()
