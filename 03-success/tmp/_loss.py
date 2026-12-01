import json
from pathlib import Path
W = Path(r"D:/success")
SEEDS = (0, 1)

def runs(root, tag):
    out = []
    if not (root / "results").exists():
        return out
    for p in sorted((root / "results").glob("*_seed*.json")):
        if "predictions" in p.name or p.name.startswith("shuffle_seed"):
            continue
        v = p.name.rsplit("_seed", 1)[0]
        seed = int(p.name.rsplit("_seed", 1)[1].split(".")[0])
        j = json.loads(p.read_text(encoding="utf-8"))
        h = j.get("history") or []
        if not h:
            continue
        ep1 = h[0]; last = h[-1]
        mn = min(h, key=lambda x: x["loss"])
        be = j.get("best_epoch")
        at_best = next((x for x in h if x["epoch"] == be), None)
        out.append(dict(tag=tag, variant=v, seed=seed, epochs=len(h),
                        loss1=ep1["loss"], lossN=last["loss"], lossmin=mn["loss"], min_ep=mn["epoch"],
                        loss_best=at_best["loss"] if at_best else None, best_ep=be,
                        m=last.get("match"), b=last.get("box"), c=last.get("crop"), e=last.get("evidence"),
                        m1=ep1.get("match"), b1=ep1.get("box"), c1=ep1.get("crop"), e1=ep1.get("evidence")))
    return out

rows = []
rows += runs(W/"AuroraEvidence-100", "o100 (40ep/640u)")
rows += runs(W/"AuroraEvidence-300", "o300 (40ep/1920u)")
rows += runs(W/"AuroraEvidence-L120-100", "L100 (120ep/1920u)")
rows += runs(W/"AuroraEvidence-L120-300", "L300 (120ep/5760u)")

# only completed projects for cleanliness: print all that exist
print(f"{'run':<26}{'ep':>4}{'ep1_loss':>10}{'final_loss':>12}{'min_loss':>10}{'@ep':>5}{'loss@best':>11}{'best_ep':>8}")
for r in rows:
    lb = f"{r['loss_best']:.4f}" if r['loss_best'] is not None else "-"
    print(f"{r['tag']:<26}{r['epochs']:>4}{r['loss1']:>10.4f}{r['lossN']:>12.4f}"
          f"{r['lossmin']:>10.4f}{r['min_ep']:>5}{lb:>11}{str(r['best_ep']):>8}  {r['variant']} s{r['seed']}")

print()
print("=" * 100)
print("FULL model only: total loss trajectory (seed pair mean)")
print("=" * 100)
for tag in ["o100 (40ep/640u)", "o300 (40ep/1920u)", "L100 (120ep/1920u)", "L300 (120ep/5760u)"]:
    fs = [r for r in rows if r["tag"] == tag and r["variant"] == "full"]
    if fs:
        print(f"  {tag:<24} ep1={fs[0]['loss1']:.3f}  final={fs[0]['lossN']:.4f}  "
              f"min={fs[0]['lossmin']:.4f}@{fs[0]['min_ep']}  (n_seed={len(fs)})")

print()
print("=" * 100)
print("Loss components at the FINAL epoch, full model (first completed seed)")
print("=" * 100)
for tag in ["o100 (40ep/640u)", "o300 (40ep/1920u)", "L100 (120ep/1920u)", "L300 (120ep/5760u)"]:
    fs = [r for r in rows if r["tag"] == tag and r["variant"] == "full"]
    if fs:
        f = fs[0]
        print(f"  {tag:<24} match={f['m']:.4f}  box={f['b']:.4f}  crop={f['c']:.4f}  evidence={f['e']:.4f}"
              f"   -> 1*match+2*box+0.5*crop+0.2*evidence = {f['m']+2*f['b']+0.5*f['c']+0.2*f['e']:.4f}")
        print(f"  {'':24} ep1: match={f['m1']:.4f}  box={f['b1']:.4f}  crop={f['c1']:.4f}  evidence={f['e1']:.4f}")
