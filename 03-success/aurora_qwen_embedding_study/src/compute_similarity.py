"""Phase 5b — cross-modal similarity for E1 / E2 / E3 / E4.

Computes, for every image representation (whole image, GT crop, context crop,
multi-scale patch), the cosine similarity to every text of the four text
strategies, and the region scores of the three scoring methods:

    A  positive-only       D_A = max_{t in T_V} s(P,t)
    B  contrastive         D_B = max_{t in T_V} s(P,t) - max_{t in T_N} s(P,t)
    C  prototype           D_C = cos(E(P), c_V) - cos(E(P), c_N)

with max / top-K-mean / prototype aggregations.

Outputs
    results/E1_full_image/sim_matrix.npy, sim_matrix_cols.csv, scores_long.csv
    results/E2_target_crop/sim_{kind}.npy, target_crop_similarity.csv,
        context_crop_similarity.csv, target_vs_full_comparison.csv
    results/E3_patch_localization/sim_matrix_{scale}.npy, patch_scores_{scale}.csv
    results/E4_context/context_scores_{scale}.csv

Usage: python src/compute_similarity.py [--scales ...] [--skip-patches]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, save_csv, save_json, setup_logging

STRATEGIES = ["T0", "T1", "T1_balanced", "T2", "T2_balanced", "T3", "T3_balanced"]
TOP_K = 3


def l2(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def topk_mean(sim: np.ndarray, k: int) -> np.ndarray:
    k = min(k, sim.shape[1])
    part = -np.partition(-sim, k - 1, axis=1)[:, :k]
    return part.mean(axis=1)


def score_block(emb: np.ndarray, text_emb: np.ndarray, groups: dict, strategy: str) -> tuple[dict, np.ndarray]:
    """Return (scores dict, sim matrix) for one text strategy.

    keys: pos_max, neg_max, d_max, pos_topk, neg_topk, d_topk, pos_proto,
          neg_proto, d_proto, best_text_id, best_pos_sim, best_neg_sim
    """
    emb = l2(np.asarray(emb, np.float64)).astype(np.float32)
    tex = l2(np.asarray(text_emb, np.float64)).astype(np.float32)
    sim = emb @ tex.T
    g = groups[strategy]
    pos_ids, neg_ids = g["positives"], g["negatives"]
    tid_index = groups["_tid_index"]
    pos_cols = [tid_index[t] for t in pos_ids if t in tid_index]
    neg_cols = [tid_index[t] for t in neg_ids if t in tid_index]

    out: dict[str, np.ndarray] = {}
    sim_pos = sim[:, pos_cols]
    out["pos_max"] = sim_pos.max(axis=1)
    out["pos_topk"] = topk_mean(sim_pos, TOP_K)
    cV = l2(tex[pos_cols].mean(axis=0, keepdims=True)) if pos_cols else None
    out["pos_proto"] = (emb @ cV.T).ravel() if cV is not None else np.zeros(len(emb), np.float32)

    if neg_cols:
        sim_neg = sim[:, neg_cols]
        out["neg_max"] = sim_neg.max(axis=1)
        out["neg_topk"] = topk_mean(sim_neg, TOP_K)
        cN = l2(tex[neg_cols].mean(axis=0, keepdims=True))
        out["neg_proto"] = (emb @ cN.T).ravel()
        out["d_max"] = out["pos_max"] - out["neg_max"]
        out["d_topk"] = out["pos_topk"] - out["neg_topk"]
        out["d_proto"] = out["pos_proto"] - out["neg_proto"]
    best_local = sim_pos.argmax(axis=1)
    out["best_text_id"] = np.array([pos_ids[i] for i in best_local], dtype=object)
    out["best_pos_sim"] = out["pos_max"]
    return out, sim


def scores_to_rows(ids, labels, sets, sc: dict, strategy: str) -> list[dict]:
    rows = []
    for agg, key in [("max", "d_max"), ("topk", "d_topk"), ("proto", "d_proto")]:
        if key in sc:
            for i, iid in enumerate(ids):
                rows.append({
                    "item_id": iid, "label": int(labels[i]), "set": sets[i],
                    "strategy": strategy, "aggregation": agg, "score_kind": "contrastive",
                    "pos_score": float(sc[f"pos_{agg}"][i]),
                    "neg_score": float(sc[f"neg_{agg}"][i]),
                    "score": float(sc[key][i]),
                    "best_text_id": str(sc["best_text_id"][i]),
                })
    for agg, key in [("max", "pos_max"), ("topk", "pos_topk"), ("proto", "pos_proto")]:
        for i, iid in enumerate(ids):
            rows.append({
                "item_id": iid, "label": int(labels[i]), "set": sets[i],
                "strategy": strategy, "aggregation": agg, "score_kind": "positive_only",
                "pos_score": float(sc[f"pos_{agg}"][i]), "neg_score": float("nan"),
                "score": float(sc[key][i]),
                "best_text_id": str(sc["best_text_id"][i]),
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-patches", action="store_true")
    ap.add_argument("--scales", default="small,medium,large")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project"]["root"])
    log = setup_logging("compute_similarity", str(root / "reports"))
    res = Path(cfg["paths"]["res_root"])
    emb_text = Path(cfg["paths"]["emb_text"])
    emb_full = Path(cfg["paths"]["emb_full"])
    emb_crop = Path(cfg["paths"]["emb_crop"])
    emb_patch = Path(cfg["paths"]["emb_patch"])

    text_emb = np.load(emb_text / "text_embeddings.npy")
    tindex = pd.read_csv(emb_text / "text_index.csv")
    groups = json.load(open(cfg["paths"]["out_texts"] + "/text_groups.json", encoding="utf-8"))
    groups["_tid_index"] = {tid: int(i) for i, tid in enumerate(tindex["text_id"])}
    save_json(Path(cfg["paths"]["out_texts"]) / "text_groups_indexed.json",
              {k: v for k, v in groups.items()})
    log.info("text matrix %s ; groups: %s", text_emb.shape,
             {k: (len(v["positives"]), len(v["negatives"])) for k, v in groups.items() if isinstance(v, dict) and "positives" in v})

    # ------------------------------------------------------------------ E1
    e1 = res / "E1_full_image"
    e1.mkdir(parents=True, exist_ok=True)
    pos_idx = pd.read_csv(emb_full / "pos_full_index.csv")
    neg_idx = pd.read_csv(emb_full / "neg_full_index.csv")
    e_pos = np.load(emb_full / "pos_full.npy")
    e_neg = np.load(emb_full / "neg_full.npy")
    emb_all = np.vstack([e_pos, e_neg])
    ids = list(pos_idx["image_id"]) + list(neg_idx["image_id"])
    labels = [1] * len(pos_idx) + [0] * len(neg_idx)
    sets = ["whole_vortex"] * len(pos_idx) + ["whole_nonvortex"] * len(neg_idx)
    splits = pd.read_csv(root / "data/splits/test.csv")
    split_map = dict(zip(pd.concat([pd.read_csv(root / f"data/splits/{s}.csv") for s in ["val", "test"]])["image_id"],
                         pd.concat([pd.read_csv(root / f"data/splits/{s}.csv") for s in ["val", "test"]])["split"]))
    setsplit = [split_map.get(i, "test") for i in ids]

    rows = []
    sims = {}
    for st in STRATEGIES:
        sc, sim = score_block(emb_all, text_emb, groups, st)
        sims[st] = sim
        rows += scores_to_rows(ids, labels, setsplit, sc, st)
    np.save(e1 / "sim_matrix.npy", np.stack([sims[s] for s in STRATEGIES]).astype(np.float32))
    save_csv(e1 / "sim_matrix_cols.csv", [{"row": k, "strategy": s} for k, s in enumerate(STRATEGIES)])
    df = pd.DataFrame(rows).rename(columns={"set": "split"})
    save_csv(e1 / "scores_long.csv", df.to_dict("records"))
    log.info("E1 done: %s", df.shape)

    # reference heatmap matrix: whole images x T3 texts
    sc_t3, sim_t3 = sims["T3"], None
    t3_pos = [groups["_tid_index"][t] for t in groups["T3"]["positives"]]
    t3_neg = [groups["_tid_index"][t] for t in groups["T3"]["negatives"]]
    ref = np.concatenate([sims["T3"][:, t3_pos], sims["T3"][:, t3_neg]], axis=1)
    np.save(e1 / "sim_matrix_T3_texts.npy", ref.astype(np.float32))
    save_csv(e1 / "sim_matrix_T3_rows.csv",
             [{"row": i, "image_id": ids[i], "label": labels[i]} for i in range(len(ids))])
    save_csv(e1 / "sim_matrix_T3_cols.csv",
             [{"col": j, "text_id": (groups["T3"]["positives"] + groups["T3"]["negatives"])[j]}
              for j in range(ref.shape[1])])

    # ------------------------------------------------------------------ E2
    e2 = res / "E2_target_crop"
    e2.mkdir(parents=True, exist_ok=True)
    crop_rows = []
    factors = cfg["crops"]["expansion_factors"]
    target_scores = {}
    for f in factors:
        sub = pd.read_csv(emb_crop / f"pos_crop_f{f}_index.csv")
        emb = np.load(emb_crop / f"pos_crop_f{f}.npy")
        cids = list(sub["image_id"])
        clabels = [1] * len(cids)
        for st in STRATEGIES:
            sc, _ = score_block(emb, text_emb, groups, st)
            for i, iid in enumerate(cids):
                target_scores.setdefault(iid, {})[f"f{f}_{st}"] = float(sc.get("d_max", sc["pos_max"])[i])
            crop_rows += [dict(r, factor=float(f), crop_kind="gt_target") for r in
                          scores_to_rows(cids, clabels, ["gt_target"] * len(cids), sc, st)]
    # negative regions
    nsub = pd.read_csv(emb_crop / "neg_crop_random_index.csv")
    nemb = np.load(emb_crop / "neg_crop_random.npy")
    nids = list(nsub["image_id"])
    for st in STRATEGIES:
        sc, _ = score_block(nemb, text_emb, groups, st)
        crop_rows += [dict(r, factor=1.0, crop_kind="negative_region") for r in
                      scores_to_rows(nids, [0] * len(nids), ["negative_region"] * len(nids), sc, st)]
    crop_df = pd.DataFrame(crop_rows)
    save_csv(e2 / "target_crop_similarity.csv", crop_df.to_dict("records"))
    log.info("E2 crops done: %s", crop_df.shape)

    # KB context crops
    ctx_rows = []
    kb_ctx_path = emb_crop / "kb_context.npy"
    if kb_ctx_path.exists():
        csub = pd.read_csv(emb_crop / "kb_context_index.csv")
        cemb = np.load(kb_ctx_path)
        for st in STRATEGIES:
            sc, _ = score_block(cemb, text_emb, groups, st)
            ctx_rows += scores_to_rows(list(csub["image_id"]), [1] * len(csub),
                                       ["kb_context"] * len(csub), sc, st)
        save_csv(e2 / "context_crop_similarity.csv", ctx_rows)
        log.info("E2 KB-context done: %d rows", len(ctx_rows))

    # within-image random-crop control (does the box location matter at all?)
    rand_scores = {}
    rp = emb_crop / "pos_random_crop.npy"
    if rp.exists():
        rsub = pd.read_csv(emb_crop / "pos_random_crop_index.csv")
        remb = np.load(rp)
        rrows = []
        for st in STRATEGIES:
            sc, _ = score_block(remb, text_emb, groups, st)
            for i, iid in enumerate(rsub["image_id"]):
                rand_scores.setdefault(iid, {})[st] = float(sc.get("d_max", sc["pos_max"])[i])
            rrows += [dict(r, crop_kind="pos_random_crop") for r in
                      scores_to_rows(list(rsub["image_id"]), [1] * len(rsub),
                                     ["pos_random_crop"] * len(rsub), sc, st)]
        save_csv(e2 / "random_crop_similarity.csv", rrows)
        log.info("E2 within-image random-crop control done: %d rows", len(rrows))

    # target vs full comparison (primary configuration: max aggregation)
    e1_sc = {(r["item_id"], r["strategy"], r["aggregation"], r["score_kind"]): r["score"]
             for r in rows}
    cmp_rows = []
    for iid in pos_idx["image_id"]:
        row = {"image_id": iid}
        for st in STRATEGIES:
            row[f"full_{st}"] = e1_sc.get((iid, st, "max", "contrastive"), float("nan"))
            row[f"rand_{st}"] = rand_scores.get(iid, {}).get(st, float("nan"))
            for f in factors:
                row[f"crop{f}_{st}"] = target_scores.get(iid, {}).get(f"f{f}_{st}", float("nan"))
        cmp_rows.append(row)
    save_csv(e2 / "target_vs_full_comparison.csv", cmp_rows)

    # ------------------------------------------------------------------ E3 / E4
    if not args.skip_patches:
        scales = [s.strip() for s in args.scales.split(",") if s.strip()]
        e3 = res / "E3_patch_localization"
        e3.mkdir(parents=True, exist_ok=True)
        e4 = res / "E4_context"
        e4.mkdir(parents=True, exist_ok=True)
        for s in scales:
            pidx = pd.read_csv(emb_patch / f"patches_{s}_index.csv")
            pemb = np.load(emb_patch / f"patches_{s}.npy")
            log.info("patch scale %s: %s patches, emb %s", s, len(pidx), pemb.shape)
            all_sim = {}
            out_cols = {}
            for st in STRATEGIES:
                sc, sim = score_block(pemb, text_emb, groups, st)
                all_sim[st] = sim
                for agg in ["max", "topk", "proto"]:
                    out_cols[f"pos_{agg}_{st}"] = sc[f"pos_{agg}"]
                    if f"neg_{agg}" in sc:
                        out_cols[f"neg_{agg}_{st}"] = sc[f"neg_{agg}"]
                        out_cols[f"D_{agg}_{st}"] = sc[f"d_{agg}"]
                out_cols[f"best_text_id_{st}"] = sc["best_text_id"]
            df = pidx.copy()
            for k, v in out_cols.items():
                df[k] = v
            # canonical task-book columns (primary configuration: T3 / contrastive / max)
            df["positive_similarity"] = out_cols.get("pos_max_T3_balanced", out_cols.get("pos_max_T3"))
            df["negative_similarity"] = out_cols.get("neg_max_T3_balanced", out_cols.get("neg_max_T3"))
            df["contrastive_score"] = out_cols.get("D_max_T3_balanced", out_cols.get("D_max_T3"))
            df["best_matching_text_id"] = out_cols["best_text_id_T3"]
            save_csv(e3 / f"patch_scores_{s}.csv", df.to_dict("records"))
            np.save(e3 / f"sim_matrix_{s}.npy", np.stack([all_sim[st] for st in STRATEGIES]).astype(np.float32))
            save_csv(e3 / f"sim_matrix_{s}_meta.csv", [{"row": i, "strategy": st} for i, st in enumerate(STRATEGIES)])
            log.info("E3 scale %s scores saved (%d patches x %d texts x %d strategies)",
                     s, len(df), text_emb.shape[0], len(STRATEGIES))

            # E4 context patches: same order as the local patches of this scale
            cpath = emb_patch / f"context_{s}.npy"
            if cpath.exists():
                cemb = np.load(cpath)
                cidx = pd.read_csv(emb_patch / f"context_{s}_index.csv")
                assert len(cidx) == len(pidx), f"context/local length mismatch: {len(cidx)} vs {len(pidx)}"
                crows = cidx[["image_id", "patch_id", "scale", "ctx_xmin", "ctx_ymin", "ctx_xmax", "ctx_ymax"]].copy()
                for st in STRATEGIES:
                    sc, _ = score_block(cemb, text_emb, groups, st)
                    for agg in ["max", "topk", "proto"]:
                        crows[f"ctx_pos_{agg}_{st}"] = sc[f"pos_{agg}"]
                        if f"neg_{agg}" in sc:
                            crows[f"ctx_neg_{agg}_{st}"] = sc[f"neg_{agg}"]
                            crows[f"ctx_D_{agg}_{st}"] = sc[f"d_{agg}"]
                save_csv(e4 / f"context_scores_{s}.csv", crows.to_dict("records"))
                log.info("E4 scale %s context scores saved: %s", s, crows.shape)
    print("COMPUTE_SIMILARITY_OK")


if __name__ == "__main__":
    main()
