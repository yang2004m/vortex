"""Charts for the completed AuroraEvidence runs. Read-only w.r.t. all projects."""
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

C100, C300, CGREY = "#0072B2", "#D55E00", "#5A5A5A"
plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6,
})

VARS = ["full", "no_description", "no_explanation", "no_crop", "no_spatial", "no_text",
        "cosine_head", "no_localizer", "shuffled", "visual_only", "box_only"]

RUNS = {
    "o100": W / "AuroraEvidence-100",
    "o300": W / "AuroraEvidence-300",
    "l120_100": W / "AuroraEvidence-L120-100",
    "l300_100": W / "AuroraEvidence-L300-100",
    "l300_300": W / "AuroraEvidence-L300-300",
}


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
    best = j["best_epoch"]
    at_best = next((x for x in h if x["epoch"] == best), {})
    return dict(best5=tel["best5_iou"], top1=tel["top1_iou"], r5=tel["recall5_05"],
                r53=tel["recall5_03"], r1=tel["recall1_05"],
                val=val["best5_iou"], oracle=tel["oracle_iou"], upd=upd, ep=len(h), best_ep=best,
                passes=upd * 8 / n, loss_best=at_best.get("loss"),
                loss_last=h[-1]["loss"], hist=h)


def pair(root, variant):
    rs = [r for r in (run(root, variant, s) for s in (0, 1)) if r]
    if len(rs) != 2:
        return None
    out = {k: float(np.mean([r[k] for r in rs])) for k in
           ["best5", "top1", "r5", "r53", "r1", "val", "oracle", "passes", "loss_best", "loss_last"]}
    out["lo"] = min(r["best5"] for r in rs)
    out["hi"] = max(r["best5"] for r in rs)
    out["best_ep"] = [r["best_ep"] for r in rs]
    out["upd"] = rs[0]["upd"]
    out["ep"] = rs[0]["ep"]
    return out


def save(fig, name):
    p = OUT / f"{name}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    Image.open(p).convert("L").save(OUT / f"{name}_grayscale.png")
    plt.close(fig)
    print(f"  saved {name}.png (+ grayscale)")


# ------------------------------------------------------------------ fig 1
def fig_budget():
    pts = [("o300", "full_stepmatched", C300, "v", ".", "300 img, 640 upd", (8, -15), "left"),
           ("o300", "full", C300, "o", "-", "300 img, 40 ep", (7, 7), "left"),
           ("l300_300", "full", C300, "s", "-", "300 img, 300 ep", (-8, 7), "right"),
           ("o100", "full", C100, "o", "-", "100 img, 40 ep", (9, -4), "left"),
           ("l120_100", "full", C100, "s", "-", "100 img, 120 ep", (0, 11), "center"),
           ("l300_100", "full", C100, "^", "-", "100 img, 300 ep", (-8, -12), "right")]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    series = {"100": [], "300": []}
    for key, var, col, mk, ls, name, off, ha in pts:
        r = pair(RUNS[key], var)
        series["100" if col == C100 else "300"].append((r["passes"], r["best5"]))
        ax.errorbar(r["passes"], r["best5"], yerr=[[r["best5"] - r["lo"]], [r["hi"] - r["best5"]]],
                    fmt=mk, color=col, ms=7, capsize=3, lw=0, elinewidth=1.1, zorder=3)
        ax.annotate(name, (r["passes"], r["best5"]), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=7, color=col)
    for cohort, col in [("100", C100), ("300", C300)]:
        s = sorted(series[cohort])
        ax.plot([a for a, _ in s], [b for _, b in s], color=col, lw=1.2, alpha=.55, zorder=1)
    oracle = pair(RUNS["o300"], "full")["oracle"]
    ax.axhline(oracle, color=CGREY, ls="--", lw=.9, zorder=0)
    ax.text(395, oracle + .0045, f"candidate-pool oracle {oracle:.3f}",
            fontsize=6.8, color=CGREY, ha="right")
    for lo, hi, lab in [(36, 46, "matched ≈40 passes"), (288, 316, "matched ≈300 passes")]:
        ax.axvspan(lo, hi, color=CGREY, alpha=.10, lw=0)
        ax.text(np.sqrt(lo * hi), .4375, lab, ha="center", fontsize=6.6, color=CGREY)
    ax.set_xscale("log")
    ax.set_xlim(11, 430)
    ax.set_ylim(.435, .578)
    ax.set_xlabel("Training budget (passes over the training set, log scale)")
    ax.set_ylabel("Test mean best IoU@5")
    ax.set_title("Data scale pays off only when the budget is long enough", fontsize=10, loc="left")
    save(fig, "fig1_budget_curve")


# ------------------------------------------------------------------ fig 2
def fig_val():
    style = [("o100", "full", "100 img, 40 ep", C100, "-", (5, -12), "left"),
             ("l120_100", "full", "100 img, 120 ep", C100, "--", (5, -12), "left"),
             ("l300_100", "full", "100 img, 300 ep", C100, ":", (-34, 4), "left"),
             ("o300", "full", "300 img, 40 ep", C300, "-", (6, -11), "left"),
             ("l300_300", "full", "300 img, 300 ep", C300, "--", (-30, 5), "left")]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for key, var, name, col, ls, off, ha in style:
        pts = {}
        ok = True
        for seed in (0, 1):
            r = run(RUNS[key], var, seed)
            if not r:
                ok = False
                break
            for h in r["hist"]:
                if "val_best5_iou" in h:
                    pts.setdefault(h["epoch"], []).append(h["val_best5_iou"])
        if not ok or not pts:
            continue
        ep = sorted(pts)
        mean = [np.mean(pts[e]) for e in ep]
        ax.plot(ep, mean, ls, color=col, lw=1.5, label=name)
        j = max(range(len(ep)), key=lambda i: mean[i])
        ax.plot(ep[j], mean[j], "o", color=col, ms=5, zorder=3)
        ax.annotate(f"ep{ep[j]}", (ep[j], mean[j]), textcoords="offset points",
                    xytext=off, ha=ha, fontsize=7, color=col)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mean best IoU@5 (selection metric)")
    ax.set_ylim(.375, .585)
    ax.set_title("With 300 images validation peaks at ep85 and decays;\nwith 100 images it keeps climbing",
                 fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "fig2_validation_curves")


# ------------------------------------------------------------------ fig 3
def fig_gap():
    settings = [("o100", "full", "100 / 40 ep", C100),
                ("l120_100", "full", "100 / 120 ep", C100),
                ("l300_100", "full", "100 / 300 ep", C100),
                ("o300", "full", "300 / 40 ep", C300),
                ("l300_300", "full", "300 / 300 ep", C300)]
    val = [pair(RUNS[k], v)["val"] for k, v, _, _ in settings]
    tst = [pair(RUNS[k], v)["best5"] for k, v, _, _ in settings]
    lab = [n for _, _, n, _ in settings]
    col = [c for *_, c in settings]
    x = np.arange(len(settings))

    fig, axes = plt.subplots(1, 2, figsize=(7, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for i in x:
        ax.plot([i, i], [tst[i], val[i]], color=CGREY, lw=1, zorder=1)
    ax.plot(x, val, "o", color=CGREY, ms=8, label="validation (selection)", zorder=3)
    ax.plot(x, tst, "s", color="none", mec="black", mew=1.1, ms=8, label="test (held out)", zorder=4)
    for i in x:
        ax.plot(i, tst[i], "s", color=col[i], ms=5.5, zorder=5)
    ax.set_xticks(x, lab, rotation=22, ha="right", fontsize=7)
    ax.set_ylim(.44, .60)
    ax.set_ylabel("mean best IoU@5")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("Selection metric vs held-out score", fontsize=9, loc="left")

    ax = axes[1]
    gap = [v - t for v, t in zip(val, tst)]
    ax.barh(x, gap, .55, color=col)
    ax.axvline(0, color="black", lw=.9)
    ax.set_yticks(x, lab, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-0.05, 0.135)
    ax.set_xlabel("validation − test")
    for i, g in enumerate(gap):
        ax.text(g + (0.005 if g >= 0 else -0.005), i, f"{g:+.3f}", va="center",
                ha="left" if g >= 0 else "right", fontsize=7)
    ax.set_title("Positive = validation over-optimistic", fontsize=9, loc="left")
    fig.suptitle("100 images / 300 ep: the selection metric reads +0.10 above the held-out score",
                 fontsize=9.5, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig3_val_test_gap")


# ------------------------------------------------------------------ fig 4
def fig_loss():
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.4))
    for ax, name, col, budgets, toff in [
        (axes[0], "100 training images", C100,
         [("o100", "40 ep\n41 passes"), ("l120_100", "120 ep\n123 passes"),
          ("l300_100", "300 ep\n307 passes")],
         [(-4, -18), (-16, -18), (4, -18)]),
        (axes[1], "300 training images", C300,
         [("o300", "40 ep\n40 passes"), ("l300_300", "300 ep\n302 passes")],
         [(0, -18), (-10, 13)])]:
        xs = np.arange(len(budgets))
        loss = [pair(RUNS[k], "full")["loss_best"] for k, _ in budgets]
        test = [pair(RUNS[k], "full")["best5"] for k, _ in budgets]
        ax.plot(xs, loss, "o-", color=CGREY, lw=1.6, ms=7, zorder=3)
        ax.set_ylabel("training loss at selected epoch", color=CGREY)
        ax.tick_params(axis="y", colors=CGREY)
        ax.set_ylim(min(loss) * .90, max(loss) * 1.08)
        ax2 = ax.twinx()
        ax2.plot(xs, test, "s--", color=col, lw=1.6, ms=7, zorder=3)
        ax2.set_ylabel("test mean best IoU@5", color=col)
        ax2.tick_params(axis="y", colors=col)
        ax2.spines["right"].set_visible(True)
        ax2.grid(False)
        pad = (max(test) - min(test)) * .55 or .004
        ax2.set_ylim(min(test) - pad, max(test) + pad)
        for x, t, o in zip(xs, test, toff):
            ax2.annotate(f"{t:.3f}", (x, t), textcoords="offset points", xytext=o,
                         ha="center", fontsize=7.2, color=col)
        ax.set_xticks(xs, [b for _, b in budgets], fontsize=7)
        ax.set_xlim(-.45, len(budgets) - .55)
        ax.set_title(name, fontsize=9, loc="left")
    fig.suptitle("Training loss falls in both cohorts; only the 300-image model turns it into accuracy",
                 fontsize=9.2, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig4_loss_vs_test")


# ------------------------------------------------------------------ fig 5 / 6
def gap_rows(root_a, root_b, only_available=False):
    fa, fb = pair(RUNS[root_a], "full")["best5"], pair(RUNS[root_b], "full")["best5"]
    rows = []
    for v in VARS:
        if v == "full":
            continue
        a, b = pair(RUNS[root_a], v), pair(RUNS[root_b], v)
        if not a or not b:
            continue
        rows.append((v, fa - a["best5"], fb - b["best5"]))
    return sorted(rows, key=lambda r: r[2])


def paired_bars(rows, name_a, name_b, col_b, title, fname, note=None):
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7, 4.7))
    ax.barh(y - .2, [r[1] for r in rows], .38, color=CGREY, alpha=.8, label=name_a)
    ax.barh(y + .2, [r[2] for r in rows], .38, color=col_b, label=name_b)
    ax.axvline(0, color="black", lw=.9)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("full − variant   (test mean best IoU@5; positive = the component helps)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left",
              bbox_to_anchor=(0.0, -0.155))
    ax.set_title(title, fontsize=9.5, loc="left", pad=14)
    if note:
        ax.text(0, 1.012, note, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.9, color=CGREY)
    save(fig, fname)


def fig_ablation40():
    paired_bars(gap_rows("o100", "o300"), "100-img run", "300-img run", C300,
                "Which ablations grow with data (40 epoch, both cohorts)",
                "fig5_ablation_40epoch",
                note="frozen, off scale:  +0.387 → +0.419")


def fig_ablation120():
    rows = gap_rows("o100", "l120_100")
    paired_bars(rows, "100 img / 40 ep", "100 img / 120 ep", C100,
                "Ablation ordering becomes noise-dominated at 120 ep (100 images)",
                "fig6_ablation_120epoch_100img",
                note="only 7 variants had both seeds complete")
    return rows


# =================================================================== line charts
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F7F7F"]
DASH = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
MKS = ["o", "s", "^", "D", "v", "P", "X"]


def clean_log(ax, ticks=None):
    """Log axis without colliding minor tick labels."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    if ticks:
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])


def val_series(key, variant):
    pts = {}
    for seed in (0, 1):
        r = run(RUNS[key], variant, seed)
        if not r:
            return None
        for h in r["hist"]:
            if "val_best5_iou" in h:
                pts.setdefault(h["epoch"], []).append(h["val_best5_iou"])
    return {e: float(np.mean(v)) for e, v in pts.items()}


# ------------------------------------------------------- fig 7 ablations over epoch
def fig7_ablation_val_curves():
    keep = ["full", "no_localizer", "box_only", "visual_only", "no_crop", "no_spatial"]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, v in enumerate(keep):
        s = val_series("o300", v)
        if not s:
            continue
        ep = sorted(s)
        ax.plot(ep, [s[e] for e in ep], color=PAL[i], ls=DASH[i], lw=1.6,
                marker=MKS[i], ms=3.5, label=v)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation mean best IoU@5")
    ax.set_title("300 images / 40 ep: validation trajectory per ablation", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(.24, .60)
    save(fig, "fig7_ablation_val_curves")


# ------------------------------------------------------------ fig 8 loss components
def fig8_loss_components():
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.4), sharey=False)
    for ax, key, name in [(axes[0], "l300_300", "300 images, 300 ep"),
                          (axes[1], "l300_100", "100 images, 300 ep")]:
        comp = {"match ×1": ("match", 1.0), "box ×2": ("box", 2.0),
                "crop ×0.5": ("crop", 0.5), "evidence ×0.2": ("evidence", 0.2)}
        hist = []
        for seed in (0, 1):
            r = run(RUNS[key], "full", seed)
            if r:
                hist.append(r["hist"])
        if not hist:
            continue
        ep = list(range(1, len(hist[0]) + 1))
        for i, (lab, (k, w)) in enumerate(comp.items()):
            y = [np.mean([h[e - 1].get(k, np.nan) for h in hist]) * w for e in ep]
            ax.plot(ep, y, color=PAL[i], ls=DASH[i], lw=1.6, label=lab)
        total = [np.mean([h[e - 1]["loss"] for h in hist]) for e in ep]
        ax.plot(ep, total, "-", color=CGREY, lw=2.0, label="total")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("weighted loss contribution")
        ax.set_title(name, fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax.set_ylim(0, 6.2)
    fig.suptitle("Which term keeps paying: evidence saturates, crop is nearly constant",
                 fontsize=9.5, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig8_loss_components")


# ---------------------------------------------------- fig 9 ablation gap trajectory
def fig9_ablation_gap_trajectory():
    fig, ax = plt.subplots(figsize=(7, 4.4))
    xs = [pair(RUNS["o100"], "full")["passes"], pair(RUNS["l120_100"], "full")["passes"]]
    f40 = pair(RUNS["o100"], "full")["best5"]
    f120 = pair(RUNS["l120_100"], "full")["best5"]
    rows = []
    for i, v in enumerate(VARS):
        if v == "full":
            continue
        a, b = pair(RUNS["o100"], v), pair(RUNS["l120_100"], v)
        if not a or not b:
            continue
        rows.append((v, [f40 - a["best5"], f120 - b["best5"]]))
    rows.sort(key=lambda r: r[1][1])
    for i, (v, ys) in enumerate(rows):
        ax.plot(xs, ys, color=PAL[i % len(PAL)], ls=DASH[i % len(DASH)], lw=1.7,
                marker=MKS[i % len(MKS)], ms=5, label=v)
    ax.axhline(0, color="black", lw=.9)
    clean_log(ax, xs)
    ax.set_xticklabels(["40 ep\n41 passes", "120 ep\n123 passes"])
    ax.set_xlim(xs[0] * .82, xs[1] * 1.30)
    ax.set_xlabel("Training budget (100 images)")
    ax.set_ylabel("full − variant   (positive = the component helps)")
    ax.set_title("Every ablation gap drifts down once a 100-image run trains longer",
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    save(fig, "fig9_ablation_gap_trajectory")


# -------------------------------------------------------- fig 10 metric trajectories
def fig10_metrics_trajectory():
    metrics = [("best5", "best IoU@5"), ("top1", "top1 IoU"),
               ("r5", "R@5 @ IoU 0.5"), ("r53", "R@5 @ IoU 0.3")]
    budgets = {"100 images": ([("o100", "full"), ("l120_100", "full"), ("l300_100", "full")], C100, "o"),
               "300 images": ([("o300", "full"), ("l300_300", "full")], C300, "s")}
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4))
    for ax, (mk, lab) in zip(axes.ravel(), metrics):
        for cohort, (keys, col, m) in budgets.items():
            xs, ys = [], []
            for k, _ in keys:
                r = pair(RUNS[k], "full")
                if not r:
                    continue
                xs.append(r["passes"])
                ys.append(r[mk])
            ax.plot(xs, ys, "-", marker=m, color=col, lw=1.6, ms=6, label=cohort)
        clean_log(ax, [13, 41, 123, 302])
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_xlabel("passes", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("test score")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("full model: every metric moves together, and only with 300 images", fontsize=9.5,
                 x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig10_metrics_trajectory")


# ------------------------------------------------------------- fig 11 seed spread
def fig11_seed_variability():
    fig, axes = plt.subplots(1, 2, figsize=(7, 4.4), sharey=True)
    for ax, (key, name) in zip(axes, [("l300_100", "100 images, 300 ep"),
                                      ("l300_300", "300 images, 300 ep")]):
        for seed in (0, 1):
            r = run(RUNS[key], "full", seed)
            pts = [(h["epoch"], h["val_best5_iou"]) for h in r["hist"] if "val_best5_iou" in h]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=PAL[seed],
                    ls=DASH[seed], lw=1.5, label=f"seed {seed}")
            ax.plot(pts[0][0], pts[0][1], "o", color=PAL[seed], ms=4)
            j = max(range(len(pts)), key=lambda i: pts[i][1])
            ax.plot(*pts[j], "*", color=PAL[seed], ms=11, zorder=4)
        ax.set_title(name, fontsize=9, loc="left")
        ax.set_xlabel("Epoch")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("Validation mean best IoU@5")
    fig.suptitle("Seed spread of the selection metric (stars = selected checkpoint)",
                 fontsize=9.5, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig11_seed_variability")


if __name__ == "__main__":
    print(f"writing to {OUT}")
    fig_budget()
    fig_val()
    fig_gap()
    fig_loss()
    fig_ablation40()
    rows = fig_ablation120()
    print("\nablation gaps, 100 images, 40ep vs 120ep (full - variant):")
    for v, a, b in rows:
        print(f"  {v:<15} 40ep {a:+.4f}   120ep {b:+.4f}   change {b-a:+.4f}")
    print("\nline charts:")
    fig7_ablation_val_curves()
    fig8_loss_components()
    fig9_ablation_gap_trajectory()
    fig10_metrics_trajectory()
    fig11_seed_variability()
