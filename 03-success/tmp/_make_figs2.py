"""Extra charts once the 300-epoch ablations on the 300-image cohort land."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.ticker import NullFormatter

W = Path(r"D:/success")
OUT = W / "AuroraEvidence-L300-300" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

C300, CGREY = "#D55E00", "#5A5A5A"
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
DASH = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
MKS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6,
})

O300 = W / "AuroraEvidence-300"
L300 = W / "AuroraEvidence-L300-300"
NEW = ["no_crop", "no_localizer", "visual_only", "box_only"]


def regions(root):
    m = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    return sum(len(x["regions"]) for x in m["train"])


def run(root, variant, seed=0):
    p = root / f"results/{variant}_seed{seed}.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    tel = [s for s in j["summary"] if s["split"] == "test"][0]
    val = [s for s in j["summary"] if s["split"] == "val"][0]
    n = regions(root)
    per = -(-n // 8)
    h = j["history"]
    upd = j.get("updates") or per * len(h)
    return dict(best5=tel["best5_iou"], top1=tel["top1_iou"], r5=tel["recall5_05"],
                val=val["best5_iou"], oracle=tel["oracle_iou"], upd=upd, ep=len(h),
                best_ep=j["best_epoch"], passes=upd * 8 / n, hist=h)


def pair(root, variant):
    rs = [r for r in (run(root, variant, s) for s in (0, 1)) if r]
    if len(rs) != 2:
        return None
    out = {k: float(np.mean([r[k] for r in rs])) for k in
           ["best5", "top1", "r5", "val", "oracle", "passes"]}
    out["best_ep"] = [r["best_ep"] for r in rs]
    return out


def save(fig, name):
    p = OUT / f"{name}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    Image.open(p).convert("L").save(OUT / f"{name}_grayscale.png")
    plt.close(fig)
    print(f"  saved {name}.png (+ grayscale)")


def clean_log(ax, ticks=None):
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    if ticks:
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])


# ------------------------------------------------- fig 12: gap trajectory, 300 img
def fig12():
    f40 = pair(O300, "full")["best5"]
    f300 = pair(L300, "full")["best5"]
    x40, x300 = pair(O300, "full")["passes"], pair(L300, "full")["passes"]
    rows = []
    for v in NEW:
        a, b = pair(O300, v), pair(L300, v)
        if not a or not b:
            continue
        rows.append((v, [f40 - a["best5"], f300 - b["best5"]]))
    if len(rows) < 2:
        print("  [skip] fig12: not enough completed variants")
        return rows
    rows.sort(key=lambda r: r[1][1])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, (v, ys) in enumerate(rows):
        ax.plot([x40, x300], ys, color=PAL[i], ls=DASH[i], lw=1.8,
                marker=MKS[i], ms=7, label=v)
        for x, y in zip([x40, x300], ys):
            ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 10 if i % 2 == 0 else -16), ha="center",
                        fontsize=6.8, color=PAL[i])
    ax.axhline(0, color="black", lw=.9)
    clean_log(ax, [x40, x300])
    ax.set_xticklabels([f"40 ep\n{x40:.0f} passes", f"300 ep\n{x300:.0f} passes"])
    ax.set_xlim(x40 * .88, x300 * 1.18)
    ax.set_xlabel("Training budget (300 images)")
    ax.set_ylabel("full − variant   (positive = the component helps)")
    ax.set_title("300 images: do the ablation gaps hold up at a long budget?",
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")
    save(fig, "fig12_ablation_gap_300img")
    return rows


# --------------------------------------------- fig 13: val curves, 300 img, 300 ep
def fig13():
    keep = ["full"] + NEW
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, v in enumerate(keep):
        pts = {}
        ok = True
        for seed in (0, 1):
            r = run(L300, v, seed)
            if not r:
                ok = False
                break
            for h in r["hist"]:
                if "val_best5_iou" in h:
                    pts.setdefault(h["epoch"], []).append(h["val_best5_iou"])
        if not ok or not pts:
            continue
        ep = sorted(pts)
        y = [np.mean(pts[e]) for e in ep]
        ax.plot(ep, y, color=PAL[i], ls=DASH[i], lw=1.6, label=v)
        j = max(range(len(ep)), key=lambda k: y[k])
        ax.plot(ep[j], y[j], "o", color=PAL[i], ms=5, zorder=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mean best IoU@5")
    ax.set_title("300 images / 300 ep: validation trajectory per variant", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    save(fig, "fig13_ablation_val_curves_300ep")


if __name__ == "__main__":
    print("extra charts")
    rows300 = fig12()
    print("\n300-image ablation gaps, 40ep -> 300ep (full - variant):")
    for v, (a, b) in rows300:
        print(f"  {v:<15} 40ep {a:+.4f}   300ep {b:+.4f}   change {b - a:+.4f}")
    fig13()
