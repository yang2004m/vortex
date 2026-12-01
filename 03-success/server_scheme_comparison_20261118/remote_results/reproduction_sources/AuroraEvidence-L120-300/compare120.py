"""120-epoch follow-up comparison. Read-only with respect to the original projects.

Contrasts
---------
A  data effect at MATCHED updates (1920): L120-100 (120ep) vs original 300 (40ep)
B  update effect at 300 images            : original 300 (1920) vs L120-300 (5760)
C  update effect at 100 images            : original 100 (640)  vs L120-100 (1920)
D  full-vs-full at each project's budget  : L120-300 (5760) vs L120-100 (1920)
E  replication check                      : L120-300 full_stepmatched vs original full_stepmatched

Bootstrap follows compare.py: paired per (image, region, day), day-cluster means,
2000 resamples, 2.5/97.5 percentiles. A fresh RNG per contrast keeps the result
independent of iteration order; compare.py reuses one stream, so point estimates
match exactly and interval edges can differ in the last digits.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace")
O100, O300 = W / "AuroraEvidence-100", W / "AuroraEvidence-300"
L100, L300 = W / "AuroraEvidence-L120-100", W / "AuroraEvidence-L120-300"
SEED = 20261117
RES = L300 / "results"

VARIANTS = ["full", "no_description", "no_explanation", "no_crop", "no_spatial", "no_text",
            "cosine_head", "no_localizer", "shuffled", "visual_only", "box_only"]
METRICS = ["best5_iou", "top1_iou", "recall5_05", "recall1_05", "recall5_03"]


def load_summary(root, variant, seed):
    p = root / f"results/{variant}_seed{seed}.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text(encoding="utf-8"))
    # the 100-image code predates the `updates` field; derive it from the schedule
    upd = j.get("updates")
    if upd is None:
        manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
        per_epoch = -(-sum(len(x["regions"]) for x in manifest["train"]) // 8)
        upd = per_epoch * len(j.get("history", []))
    out = {"updates": upd, "best_epoch": j.get("best_epoch"),
           "history": j.get("history", [])}
    for s in j["summary"]:
        if s["split"] == "test":
            out.update({k: s[k] for k in METRICS})
        if s["split"] == "val":
            out["val_best5_iou"] = s["best5_iou"]
    return out


def preds(root, variant, seed):
    p = root / f"results/{variant}_seed{seed}_test_predictions.json"
    if not p.exists():
        return None
    return pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))


def boot_delta(a: pd.DataFrame, b: pd.DataFrame, seed_offset: int):
    m = a.merge(b, on=["image", "region", "day"], suffixes=("_old", "_new"), validate="one_to_one")
    m["delta"] = m.best5_iou_new - m.best5_iou_old
    g = m.groupby("day").delta.mean().to_numpy()
    rng = np.random.default_rng(SEED + seed_offset)
    boot = rng.choice(g, (2000, len(g)), replace=True).mean(1)
    d = m.delta.to_numpy()
    return dict(n_regions=len(m), n_days=len(g), mean_day_delta=float(g.mean()),
                ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)),
                win=float(np.mean(d > 0)), tie=float(np.mean(d == 0)), loss=float(np.mean(d < 0)))


def main():
    RES.mkdir(parents=True, exist_ok=True)

    # ---------- 1. per-variant table across all four conditions ----------
    rows = []
    for v in VARIANTS:
        for seed in (0, 1):
            o1 = load_summary(O100, v, seed)
            o3 = load_summary(O300, v, seed)
            n1 = load_summary(L100, v, seed)
            n3 = load_summary(L300, v, seed)
            r = {"variant": v, "seed": seed}
            for tag, s in [("o100", o1), ("o300", o3), ("l100", n1), ("l300", n3)]:
                r[f"{tag}_best5"] = None if s is None else s["best5_iou"]
                r[f"{tag}_top1"] = None if s is None else s["top1_iou"]
                r[f"{tag}_r5"] = None if s is None else s["recall5_05"]
                r[f"{tag}_ep"] = None if s is None else s["best_epoch"]
                r[f"{tag}_upd"] = None if s is None else s["updates"]
            rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(RES / "l120_per_run.csv", index=False)

    agg = per.groupby("variant")[[c for c in per.columns if c.endswith(("_best5", "_top1", "_r5"))]].mean()
    agg.to_csv(RES / "l120_variant_means.csv")

    print("=" * 108)
    print("TEST mean best IoU@5 (2-seed mean).  o=original  l=120-epoch follow-up")
    print("=" * 108)
    hdr = f"{'variant':<15}{'o100(640)':>11}{'o300(1920)':>12}{'l100(1920)':>12}{'l300(5760)':>12}{'l300-l100':>11}{'l300-o300':>11}"
    print(hdr)
    for v in VARIANTS:
        if v not in agg.index:
            continue
        a = agg.loc[v]
        def f(k):
            x = a.get(k, np.nan)
            return f"{x:.4f}" if pd.notna(x) else "   -"
        dl = a.get("l300_best5", np.nan) - a.get("l100_best5", np.nan)
        d3 = a.get("l300_best5", np.nan) - a.get("o300_best5", np.nan)
        print(f"{v:<15}{f('o100_best5'):>11}{f('o300_best5'):>12}{f('l100_best5'):>12}"
              f"{f('l300_best5'):>12}{dl:>+11.4f}{d3:>+11.4f}")

    print("\n" + "=" * 108)
    print("R@5@0.5 (2-seed mean)")
    print("=" * 108)
    print(f"{'variant':<15}{'o100':>9}{'o300':>9}{'l100':>9}{'l300':>9}")
    for v in VARIANTS:
        if v not in agg.index:
            continue
        a = agg.loc[v]
        print(f"{v:<15}{a.get('o100_r5', np.nan):>9.3f}{a.get('o300_r5', np.nan):>9.3f}"
              f"{a.get('l100_r5', np.nan):>9.3f}{a.get('l300_r5', np.nan):>9.3f}")

    # ---------- 2. key paired contrasts ----------
    contrasts = []
    plans = [
        ("A_data@1920", L100, "full", O300, "full", "120ep x 100img vs 40ep x 300img, both 1920 updates"),
        ("B_updates@300", O300, "full", L300, "full", "300img 1920 -> 5760 updates"),
        ("C_updates@100", O100, "full", L100, "full", "100img 640 -> 1920 updates"),
        ("D_full@budget", L100, "full", L300, "full", "120-epoch full: 100img vs 300img"),
        ("E_replicate_stepmatched", O300, "full_stepmatched", L300, "full_stepmatched", "same 640-update budget, copied code"),
    ]
    for i, (name, oldroot, oldv, newroot, newv, note) in enumerate(plans):
        for seed in (0, 1):
            a, b = preds(oldroot, oldv, seed), preds(newroot, newv, seed)
            if a is None or b is None:
                contrasts.append(dict(contrast=name, seed=seed, note=note + " [missing]"))
                continue
            r = boot_delta(a, b, i * 10 + seed)
            r.update(contrast=name, seed=seed, note=note,
                     old=str(oldroot.name), new=str(newroot.name))
            contrasts.append(r)
    ci = pd.DataFrame(contrasts)
    ci.to_csv(RES / "l120_paired_ci.csv", index=False)
    print("\n" + "=" * 108)
    print("Paired day-cluster bootstrap (2000x). new minus old best IoU@5")
    print("=" * 108)
    print(f"{'contrast':<26}{'seed':>5}{'n':>4}{'days':>5}{'delta':>9}{'ci_low':>9}{'ci_high':>9}"
          f"{'win':>7}{'loss':>7}  significant")
    for _, r in ci.iterrows():
        if "delta" not in r or pd.isna(r.get("mean_day_delta")):
            print(f"{r['contrast']:<26}{r['seed']:>5}  (missing)")
            continue
        sig = "NO" if (r.ci_low <= 0 <= r.ci_high) else "YES"
        print(f"{r['contrast']:<26}{int(r['seed']):>5}{int(r.n_regions):>4}{int(r.n_days):>5}"
              f"{r.mean_day_delta:>+9.4f}{r.ci_low:>+9.4f}{r.ci_high:>+9.4f}"
              f"{r.win:>7.3f}{r.loss:>7.3f}  {sig}")

    # ---------- 3. convergence ----------
    print("\n" + "=" * 108)
    print("Convergence: validation best IoU@5 by epoch (seed mean), full model")
    print("=" * 108)
    curves = {}
    for tag, root in [("o100", O100), ("l100", L100), ("o300", O300), ("l300", L300)]:
        pts = {}
        for seed in (0, 1):
            s = load_summary(root, "full", seed)
            if not s:
                continue
            for h in s["history"]:
                if "val_best5_iou" in h:
                    pts.setdefault(h["epoch"], []).append(h["val_best5_iou"])
        curves[tag] = {e: float(np.mean(v)) for e, v in pts.items()}
    maxep = max((max(c) for c in curves.values() if c), default=0)
    keys = sorted({e for c in curves.values() for e in c})
    print(f"{'epoch':>6}" + "".join(f"{t:>9}" for t in curves))
    for e in keys:
        if e <= 20 or e % 10 == 0 or e == maxep:
            print(f"{e:>6}" + "".join(f"{curves[t].get(e, float('nan')):>9.4f}" for t in curves))
    for tag, c in curves.items():
        if c:
            e_best = max(c, key=c.get)
            print(f"  {tag}: value at final logged epoch {max(c)} = {c[max(c)]:.4f}; "
                  f"peak {c[e_best]:.4f} at epoch {e_best}; still rising = {e_best == max(c)}")

    # ---------- 4. where does the crop effect land at 120 epochs ----------
    print("\n" + "=" * 108)
    print("no_crop vs full, paired, at each budget")
    print("=" * 108)
    for tag, root in [("o100", O100), ("o300", O300), ("l100", L100), ("l300", L300)]:
        for seed in (0, 1):
            f, n = preds(root, "full", seed), preds(root, "no_crop", seed)
            if f is None or n is None:
                continue
            d = (n.set_index(["image", "region"]).best5_iou
                 - f.set_index(["image", "region"]).best5_iou).to_numpy()
            print(f"  {tag} seed{seed}: no_crop - full  mean={d.mean():+.4f}  "
                  f"win={np.mean(d > 0):.3f}  loss={np.mean(d < 0):.3f}")


if __name__ == "__main__":
    main()
