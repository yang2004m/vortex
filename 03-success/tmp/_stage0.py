"""Stage 0: four free reference points for the text-scoring path.

A  frozen text        z = normalize(desc + 0.5*expl),  s = v.z      -> must reproduce 0.0973311
B  perfect text       z = normalize(gt-crop embedding), s = v.z    -> how good can this path get
C  pool oracle        max_i IoU(candidate_i, gt)                   -> must reproduce 0.4764
D  geometry prior     s = IoU(candidate, mean training box)         -> the floor text must beat

Scoring, NMS (0.5), top-5 and aggregation (per-image mean, then mean over images)
are copied from train.py evaluate()/aggregate() so the numbers are comparable.
Nothing here trains anything and nothing writes into any project directory.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

W = Path(r"D:/success")
R300 = W / "AuroraEvidence-300"
R100 = W / "AuroraEvidence-100"
OUT = W / "tmp" / "stage0_text_probe.csv"


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def iou(a, b):
    a = np.asarray(a); b = np.asarray(b)
    lo = np.maximum(a[..., :2], b[..., :2]); hi = np.minimum(a[..., 2:], b[..., 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    aa = np.maximum(a[..., 2:] - a[..., :2], 0).prod(-1)
    bb = np.maximum(b[..., 2:] - b[..., :2], 0).prod(-1)
    return inter / np.maximum(aa + bb - inter, 1e-8)


def select_top5(scores, boxes):
    """identical greedy NMS to evaluate(): IoU<0.5, at most 5."""
    order = np.argsort(-scores)
    keep = []
    for j in order:
        if not keep or np.all(iou(boxes[j], boxes[keep]) < .5):
            keep.append(j)
        if len(keep) == 5:
            break
    return keep


def metrics(vals, oracle):
    return dict(top1_iou=float(vals[0]), best5_iou=float(vals.max()),
                recall1_05=int(vals[0] >= .5), recall5_05=int(vals.max() >= .5),
                recall5_03=int(vals.max() >= .3), oracle_iou=float(oracle))


def mean_box(root):
    m = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    bx = np.asarray([r["box"] for x in m["train"] for r in x["regions"]], dtype=float)
    return bx.mean(0)


def run():
    man = json.loads((R300 / "data/manifest.json").read_text(encoding="utf-8"))
    cache = R300 / "cache"

    mb300, mb100 = mean_box(R300), mean_box(R100)
    print(f"mean training box  300-img cohort: {np.round(mb300,4)}")
    print(f"mean training box  100-img cohort: {np.round(mb100,4)}\n")

    rows = []
    for x in man["test"]:
        z = np.load(cache / (x["id"].replace("/", "__") + ".npz"))
        v = z["visual"].astype("float32")
        cand = z["candidates"].astype("float32")
        assert v.shape[0] == cand.shape[0], (v.shape, cand.shape)
        vn = norm(v)
        for k, r in enumerate(x["regions"]):
            gt = z["boxes"][k].astype("float32")
            d = z["description"][k]; e = z["explanation"][k]
            c = z["crop_visual"][k]

            sA = vn @ norm(d + 0.5 * e)
            sB = vn @ norm(c)
            sD3 = iou(cand, mb300)
            sD1 = iou(cand, mb100)
            oracle = float(iou(cand, gt).max())

            rec = dict(image=x["id"], region=r["region_id"], day=x["day"], oracle_iou=oracle)
            for tag, s in [("A_frozen", sA), ("B_perfect", sB), ("D_prior300", sD3), ("D_prior100", sD1)]:
                keep = select_top5(s, cand)
                m = metrics(iou(cand[keep], gt), oracle)
                for key in ["top1_iou", "best5_iou", "recall1_05", "recall5_05", "recall5_03"]:
                    rec[f"{tag}_{key}"] = m[key]
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    def agg(col):
        return float(np.mean([df.loc[g.index, col].mean() for _, g in df.groupby("image")]))

    print(f"{'reference':<26}{'best5':>9}{'top1':>9}{'R5@.5':>8}{'R1@.5':>8}{'R5@.3':>8}")
    table = [("A. frozen text (no training)", "A_frozen"),
             ("B. PERFECT text (gt crop emb)", "B_perfect"),
             ("D. geometry prior (300 cohort)", "D_prior300"),
             ("D. geometry prior (100 cohort)", "D_prior100")]
    for name, tag in table:
        print(f"{name:<26}{agg(tag+'_best5_iou'):>9.4f}{agg(tag+'_top1_iou'):>9.4f}"
              f"{agg(tag+'_recall5_05'):>8.3f}{agg(tag+'_recall1_05'):>8.3f}"
              f"{agg(tag+'_recall5_03'):>8.3f}")
    print(f"{'C. pool oracle (ceiling)':<26}{agg('oracle_iou'):>9.4f}")

    print("\n--- self-check against published numbers ---")
    a = agg("A_frozen_best5_iou"); c = agg("oracle_iou")
    print(f"  A frozen  : {a:.6f}   published 0.097331   |diff|={abs(a-0.0973311):.6f}")
    print(f"  C oracle  : {c:.6f}   published 0.476355   |diff|={abs(c-0.4763553):.6f}")
    ok = abs(a - 0.0973311) < 5e-4 and abs(c - 0.4763553) < 5e-4
    print(f"  VERDICT   : {'PASS - numbers are comparable' if ok else 'FAIL - do not trust B'}")

    print(f"\n--- per-region detail -> {OUT}")
    cols = ["image", "region", "best5_iou"] + [f"{t}_best5_iou" for t in
                                               ["A_frozen", "B_perfect", "D_prior300"]]
    print(df[["image", "region", "oracle_iou", "A_frozen_best5_iou", "B_perfect_best5_iou",
              "D_prior300_best5_iou"]].round(4).to_string(index=False))

    # how many test regions does B get "right" that A misses
    print(f"\nregions where B reaches IoU>=0.5 that A does not: "
          f"{int(((df.B_perfect_best5_iou>=.5) & (df.A_frozen_best5_iou<.5)).sum())} / {len(df)}")
    print(f"regions where even C (pool ceiling) < 0.5:        "
          f"{int((df.oracle_iou<.5).sum())} / {len(df)}")


if __name__ == "__main__":
    run()
