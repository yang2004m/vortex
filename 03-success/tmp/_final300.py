import json
from pathlib import Path
W = Path(r"D:/success")

def full(root, tag):
    out=[]
    man = json.loads((root/"data/manifest.json").read_text(encoding="utf-8"))
    per = -(-sum(len(x["regions"]) for x in man["train"])//8)
    for seed in (0,1):
        p = root/f"results/full_seed{seed}.json"
        if not p.exists(): continue
        j = json.loads(p.read_text(encoding="utf-8"))
        tel=[s for s in j["summary"] if s["split"]=="test"][0]
        val=[s for s in j["summary"] if s["split"]=="val"][0]
        h=j["history"]
        out.append(dict(tag=tag,seed=seed,ep=len(h),upd=per*len(h),best_ep=j["best_epoch"],
            secs=j["seconds"],best5=tel["best5_iou"],top1=tel["top1_iou"],r5=tel["recall5_05"],
            r1=tel["recall1_05"],r53=tel["recall5_03"],oracle=tel["oracle_iou"],
            val=val["best5_iou"],loss1=h[0]["loss"],lossN=h[-1]["loss"],
            lossmin=min(x["loss"] for x in h),hist=h))
    return out

rows=[]
rows+=full(W/"AuroraEvidence-100","100 @40ep")
rows+=full(W/"AuroraEvidence-300","300 @40ep")
rows+=full(W/"AuroraEvidence-L300-100","100 @300ep")
rows+=full(W/"AuroraEvidence-L300-300","300 @300ep")

print("="*112)
print("full model, test set, 2 seeds")
print("="*112)
print(f"{'setting':<12}{'seed':>5}{'upd':>7}{'best_ep':>8}{'loss_N':>9}{'test_b5':>9}{'top1':>8}{'R5@.5':>7}{'R1@.5':>7}{'R5@.3':>7}{'val_b5':>8}")
for r in rows:
    print(f"{r['tag']:<12}{r['seed']:>5}{r['upd']:>7}{r['best_ep']:>8}{r['lossN']:>9.3f}"
          f"{r['best5']:>9.4f}{r['top1']:>8.4f}{r['r5']:>7.3f}{r['r1']:>7.3f}{r['r53']:>7.3f}{r['val']:>8.4f}")

print()
print(f"{'setting':<12}{'test_b5':>9}{'top1':>8}{'R5@.5':>7}{'val_b5':>8}{'val-test':>9}{'loss_N':>9}")
means={}
for tag in ["100 @40ep","300 @40ep","100 @300ep","300 @300ep"]:
    rs=[r for r in rows if r["tag"]==tag]
    m={k:sum(r[k] for r in rs)/len(rs) for k in ["best5","top1","r5","val","lossN"]}
    means[tag]=m
    print(f"{tag:<12}{m['best5']:>9.4f}{m['top1']:>8.4f}{m['r5']:>7.3f}{m['val']:>8.4f}"
          f"{m['val']-m['best5']:>+9.4f}{m['lossN']:>9.3f}")

print()
print("="*112)
print("deltas")
print("="*112)
a,b=means["100 @40ep"],means["300 @40ep"]
c,d=means["100 @300ep"],means["300 @300ep"]
print(f"  100 images : 40ep {a['best5']:.4f} -> 300ep {c['best5']:.4f}  = {c['best5']-a['best5']:+.4f}")
print(f"  300 images : 40ep {b['best5']:.4f} -> 300ep {d['best5']:.4f}  = {d['best5']-b['best5']:+.4f}")
print(f"  at 40ep    : 100 {a['best5']:.4f} vs 300 {b['best5']:.4f} = {b['best5']-a['best5']:+.4f}")
print(f"  at 300ep   : 100 {c['best5']:.4f} vs 300 {d['best5']:.4f} = {d['best5']-c['best5']:+.4f}")
print(f"  candidate oracle ceiling (frozen pool) = {rows[0]['oracle']:.4f}")

print()
print("="*112)
print("validation curve, seed mean  (300-image cohort, 300ep)")
print("="*112)
pts={}
for r in rows:
    if r["tag"]!="300 @300ep": continue
    for h in r["hist"]:
        if "val_best5_iou" in h: pts.setdefault(h["epoch"],[]).append(h["val_best5_iou"])
for e in sorted(pts):
    if e in (1,5,10,20,40,60,100,120,150,200,240,280,300):
        print(f"   ep{e:>4}  {sum(pts[e])/len(pts[e]):.4f}")
vals=[(e,sum(v)/len(v)) for e,v in pts.items()]
best=max(vals,key=lambda x:x[1])
print(f"   peak {best[1]:.4f} at epoch {best[0]}   (last logged epoch = {max(pts)})")
print(f"   still rising at the cap: {best[0] >= max(pts)-10}")

print()
print("="*112)
print("300-image 300ep: loss components at final epoch")
print("="*112)
for r in rows:
    if r["tag"]!="300 @300ep": continue
    h=r["hist"][-1]
    print(f"   seed{r['seed']}: match={h['match']:.4f} box={h['box']:.4f} crop={h['crop']:.4f} "
          f"evidence={h['evidence']:.4f}  total={h['loss']:.4f}  (ep1 total={r['loss1']:.4f})")
