"""Phase 3 — Text-Conditioned Localization Benchmark (TCLB).

Holds everything fixed except the prompt: same images, same frozen image
embeddings, same candidate table, same model weights, same post-processing.
Only the text embedding changes, so any spatial response difference is textual.

Prompt groups (verbatim from the task book):
    Q1 spiral winding, Q2 smooth curvature, Q3 crossing arcs, Q4 compact curl,
    Q5 brightness control, Q6 diffuse control
Counterfactual sets:
    P   four paraphrases of Q1 (semantics preserved)
    N   Q2/Q3 (morphologically opposite)
    S   Q1 with shuffled word order (keywords preserved, relations destroyed)
    L   length-matched generic text

Reported separately (never conflated):
    * response variation   (Spearman between heatmaps, top-5 Jaccard, top-1 shift)
    * semantic correctness on the verifiable subset (vortex images: Q1/Q4 should
      beat Q2/Q3/Q5/Q6 on the GT-overlapping candidate; vortex-free images: Q5/Q2
      should beat Q1)

Outputs
    results/phase3/text_conditioned_localization.csv
    results/phase3/counterfactual_text_results.csv
    results/phase3/grounding_heatmaps/<model>_<image>_<prompt>.npy
    figures/Paper_Figures/Fig6_TextConditioned.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sp.common import AURORA, P, cfg, l2, logger, save_csv  # noqa: E402
from sp.pipeline import SPData, Spec, train_fold  # noqa: E402

OUT = ROOT / "results" / "phase3"

PROMPTS = {
    "Q1_spiral": "Locate a localized auroral arc exhibiting coherent spiral winding.",
    "Q2_smooth": "Locate a smoothly curved auroral arc without localized winding.",
    "Q3_crossing": "Locate two auroral arcs that cross or overlap without forming one coherent spiral.",
    "Q4_curl": "Locate a compact curled segment attached to a longer auroral arc.",
    "Q5_bright": "Locate a bright auroral region without requiring any spiral or curled structure.",
    "Q6_diffuse": "Locate a diffuse auroral region without a distinct localized winding pattern.",
}

PARAPHRASES = [
    "Find an auroral arc that coils around a small local centre.",
    "Identify a wound auroral structure with a returning luminous arm.",
    "Point to a spiral-shaped auroral segment inside the field of view.",
    "Locate an auroral ribbon that turns back toward its own interior.",
]
SHUFFLED = [
    "arc spiral winding localized auroral coherent a exhibiting locate.",
    "winding coherent exhibiting arc auroral localized a locate spiral.",
]
GENERIC_LEN = [
    "Locate a luminous pattern with a distinct boundary inside the observed field.",
    "Mark the brightest elongated structure visible in the all-sky image.",
]


def get_encoder_embeddings(cache: Path):
    if cache.exists():
        z = np.load(cache, allow_pickle=True).item()
        return {k: l2(v) for k, v in z.items()}
    sys.path.insert(0, str(AURORA / "src"))
    sys.path.insert(0, "D:/success/GeoAurora-VL/src")
    from semantic.qwen_encoder import get_encoder

    cfg_enc = {"project": {"baseline_project": "D:/success/aurora_qwen_embedding_study"},
               "paths": {"cache": str(AURORA / "data/cached_embeddings/qwen_cache")},
               "model": {"name_or_path": "D:/success/Qwen3-VL-Embedding-2B", "dtype": "float16",
                         "short_name": "Qwen3-VL-Embedding-2B"}}
    enc = get_encoder(cfg_enc)
    all_txt = {"prompt_" + k: v for k, v in PROMPTS.items()}
    all_txt.update({"para_" + str(i): t for i, t in enumerate(PARAPHRASES)})
    all_txt.update({"shuf_" + str(i): t for i, t in enumerate(SHUFFLED)})
    all_txt.update({"generic_" + str(i): t for i, t in enumerate(GENERIC_LEN)})
    out = {}
    for k, t in all_txt.items():
        out[k] = l2(enc.encode_texts([t], batch_size=1, kind="tclb_" + k))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def candidate_scores(model, emb: np.ndarray, t: np.ndarray, dev: str) -> np.ndarray:
    with torch.no_grad():
        h = model.project_image(torch.tensor(emb, device=dev))
        tq = model.project_text(torch.tensor(t, device=dev))
        return (h @ tq.t()).squeeze(-1).cpu().numpy()


def heatmap_grid(table, image_id: str, scores: np.ndarray) -> np.ndarray:
    grid = np.zeros((440, 440), np.float32)
    cnt = np.zeros((440, 440), np.float32)
    rows = table.rows(image_id)
    idx = table.idx.iloc[rows]
    for (_, r), s in zip(idx.iterrows(), scores[rows]):
        x0, y0 = int(r["xmin"]), int(r["ymin"])
        x1, y1 = int(min(r["xmax"], 439)), int(min(r["ymax"], 439))
        grid[y0:y1, x0:x1] += s
        cnt[y0:y1, x0:x1] += 1
    return grid / np.maximum(cnt, 1)


def topk_boxes(table, image_id: str, s_rows: np.ndarray, k: int = 5, iou_thr: float = 0.3):
    """s_rows are the scores of *this image's* candidate rows (no global padding)."""
    from localization.patch_generator import nms

    rows = table.rows(image_id)
    boxes = table.idx.iloc[rows][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
    idx = nms(boxes, s_rows, iou_thr)[:k]
    return boxes[idx], s_rows[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tsrp-variant", default=None)
    ap.add_argument("--tsrp-lam", type=float, default=None)
    args = ap.parse_args()
    c = cfg()
    p = P(c)
    log = logger("phase3_tclb", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "grounding_heatmaps").mkdir(exist_ok=True)
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"

    prompts = get_encoder_embeddings(AURORA / "data/cached_embeddings/tclb_prompts.npy")
    log.info("prompt embeddings: %s", {k: v.shape for k, v in list(prompts.items())[:3]})

    # TSRP configuration: selected per fold if available
    sel = pd.read_csv(ROOT / "results/phase2/selected.csv") if (ROOT / "results/phase2/selected.csv").exists() else None

    data = SPData()
    folds = [int(f) for f in args.folds.split(",")]
    rows, cf_rows = [], []
    for fold in folds:
        cfg_model = {"B3_dual": Spec(name="B3_dual", adapter="dual", codes="T0")}
        if sel is not None and fold in set(sel.fold):
            r = sel[sel.fold == fold].iloc[0]
            cfg_model[f"TSRP_{r.variant}"] = Spec(name=f"TSRP_{r.variant}", adapter="dual", codes="T0",
                                                  rel=r.variant, lam_rel=float(r.lam))
        elif args.tsrp_variant:
            cfg_model["TSRP_selected"] = Spec(name="TSRP_selected", adapter="dual", codes="T0",
                                              rel=args.tsrp_variant, lam_rel=float(args.tsrp_lam or 0.1))
        for mname, spec in cfg_model.items():
            spec.seed = 0
            model, bank, tp, tn, hist = train_fold(data, spec, fold, dev)
            images = sorted({i for i in data.hub.folds[data.hub.folds.outer_fold == fold]["image_id"]})
            for image_id in images:
                rows_img = data.hub.table.rows(image_id)
                if len(rows_img) == 0:
                    continue
                sc = {k: candidate_scores(model, data.hub.table.emb[rows_img], v, dev)
                      for k, v in prompts.items() if k.startswith("prompt_")}
                b1, s1 = topk_boxes(data.hub.table, image_id, sc["prompt_Q1_spiral"])
                for k, v in sc.items():
                    rows.append({"model": mname, "fold": fold, "image_id": image_id, "prompt": k,
                                 "score_mean": float(v.mean()), "score_max": float(v.max()),
                                 "score_top1": float(np.sort(v)[-1])})
                # response variation wrt Q1
                base = sc["prompt_Q1_spiral"]
                for k, v in sc.items():
                    if k == "prompt_Q1_spiral":
                        continue
                    rho = spearmanr(base, v).correlation
                    bk, sk = topk_boxes(data.hub.table, image_id, v)
                    disp = float(np.linalg.norm(np.array(b1[0][:2]) - np.array(bk[0][:2]))) if len(bk) else np.nan
                    rows.append({"model": mname, "fold": fold, "image_id": image_id,
                                 "prompt": f"{k}|vs_Q1", "spearman": round(float(rho), 4),
                                 "top1_shift_px": round(disp, 1),
                                 "jaccard_top5": round(_jaccard(b1, bk), 3)})
                # semantic correctness on the verifiable subset
                if image_id in data.hub.gt:
                    gt = np.asarray(data.hub.gt[image_id][0], float)
                    boxes = data.hub.table.idx.iloc[rows_img][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
                    ious = _iou(boxes, gt)
                    j = int(np.argmax(ious))
                    s_at_gt = {k: float(v[j]) for k, v in sc.items()}
                    spiral = (s_at_gt["prompt_Q1_spiral"] + s_at_gt["prompt_Q4_curl"]) / 2
                    control = np.mean([s_at_gt["prompt_Q2_smooth"], s_at_gt["prompt_Q3_crossing"],
                                       s_at_gt["prompt_Q5_bright"], s_at_gt["prompt_Q6_diffuse"]])
                    rows.append({"model": mname, "fold": fold, "image_id": image_id,
                                 "prompt": "GT_semantic_check", "gt_max_iou": round(float(ious[j]), 3),
                                 "spiral_minus_control": round(float(spiral - control), 5),
                                 "spiral_wins": int(spiral > control)})
                else:
                    s_at = {k: float(np.max(v)) for k, v in sc.items()}
                    rows.append({"model": mname, "fold": fold, "image_id": image_id,
                                 "prompt": "negative_check",
                                 "winding_minus_bright": round(s_at["prompt_Q1_spiral"] - s_at["prompt_Q5_bright"], 5),
                                 "winding_wins": int(s_at["prompt_Q1_spiral"] > s_at["prompt_Q5_bright"])})
                if mname == "B3_dual" and fold == folds[0]:
                    for k in ["prompt_Q1_spiral", "prompt_Q2_smooth", "prompt_Q5_bright"]:
                        full = np.full(len(data.hub.table.idx), -1e9, np.float32)
                        full[rows_img] = sc[k]
                        g = heatmap_grid(data.hub.table, image_id, full)
                        np.save(OUT / "grounding_heatmaps" / f"{mname}_{image_id}_{k}.npy", g.astype(np.float32))
            # counterfactual stability
            for image_id in images[:60]:
                rows_img = data.hub.table.rows(image_id)
                if len(rows_img) == 0:
                    continue
                emb = data.hub.table.emb[rows_img]
                q1 = candidate_scores(model, emb, prompts["prompt_Q1_spiral"], dev)
                para = [spearmanr(q1, candidate_scores(model, emb, prompts[f"para_{i}"], dev)).correlation
                        for i in range(len(PARAPHRASES))]
                opp = spearmanr(q1, candidate_scores(model, emb, prompts["prompt_Q2_smooth"], dev)).correlation
                shuf = spearmanr(q1, candidate_scores(model, emb, prompts["shuf_0"], dev)).correlation
                gen = spearmanr(q1, candidate_scores(model, emb, prompts["generic_0"], dev)).correlation
                cf_rows.append({"model": mname, "fold": fold, "image_id": image_id,
                                "paraphrase_mean_rho": round(float(np.mean(para)), 4),
                                "paraphrase_min_rho": round(float(np.min(para)), 4),
                                "opposite_rho": round(float(opp), 4),
                                "shuffled_rho": round(float(shuf), 4),
                                "generic_rho": round(float(gen), 4)})
            log.info("%s fold %d done", mname, fold)
    def _merge(path, new_rows, keys):
        import pandas as _pd
        old = _pd.read_csv(path) if path.exists() else _pd.DataFrame()
        df = _pd.concat([old, _pd.DataFrame(new_rows)], ignore_index=True)
        df = df.drop_duplicates(subset=keys, keep="last")
        save_csv(path, df.to_dict("records"))

    _merge(OUT / "text_conditioned_localization.csv", rows, ["model", "fold", "image_id", "prompt"])
    _merge(OUT / "counterfactual_text_results.csv", cf_rows, ["model", "fold", "image_id"])
    log.info("phase3 done: %d rows, %d cf rows", len(rows), len(cf_rows))
    print("PHASE3_OK")


def _iou(a, b):
    x0 = np.maximum(a[:, 0], b[0]); y0 = np.maximum(a[:, 1], b[1])
    x1 = np.minimum(a[:, 2], b[2]); y1 = np.minimum(a[:, 3], b[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / np.maximum(ua, 1e-9)


def _jaccard(b1, b2, iou_thr: float = 0.3):
    if len(b1) == 0 or len(b2) == 0:
        return 0.0
    m = _iou(np.asarray(b1, float), np.zeros(4))  # unused guard
    inter = 0
    for a in b1:
        for b in b2:
            if _iou(np.asarray([a], float), np.asarray(b, float))[0] >= iou_thr:
                inter += 1
                break
    return inter / (len(b1) + len(b2) - inter)


if __name__ == "__main__":
    main()
