import json
from pathlib import Path
W = Path(r"D:/success")

def full(root):
    out=[]
    for seed in (0,1):
        p = root/f"results/full_seed{seed}.json"
        if not p.exists(): continue
        j = json.loads(p.read_text(encoding="utf-8"))
        tel = [s for s in j["summary"] if s["split"]=="test"][0]
        val = [s for s in j["summary"] if s["split"]=="val"][0]
        h = j["history"]
        per_ep = -(-sum(len(x["regions"]) for x in json.loads((root/"data/manifest.json").read_text(encoding="utf-8"))["train"])//8)
        out.append(dict(seed=seed, epochs=len(h), updates=per_ep*len(h), best_ep=j["best_epoch"],
                        secs=j["seconds"], best5=tel["best5_iou"], top1=tel["top1_iou"],
                        r5=tel["recall5_05"], val_best5=val["best5_iou"],
                        loss1=h[0]["loss"], lossN=h[-1]["loss"], lossmin=min(x["loss"] for x in h)))
    return out

runs = [("100 @ 40ep/640u",  W/"AuroraEvidence-100"),
        ("100 @ 120ep/1920u",W/"AuroraEvidence-L120-100"),
        ("100 @ 300ep/4800u",W/"AuroraEvidence-L300-100")]

print("="*104)
print("100-IMAGE COHORT: full model across training budgets")
print("="*104)
print(f"{'setting':<20}{'seed':>5}{'updates':>9}{'best_ep':>8}{'loss_first':>12}{'loss_last':>11}"
      f"{'test_b5':>9}{'test_top1':>11}{'R5@.5':>8}{'val_b5':>9}")
store={}
for name,root in runs:
    for r in full(root):
        print(f"{name:<20}{r['seed']:>5}{r['updates']:>9}{r['best_ep']:>8}{r['loss1']:>12.3f}"
              f"{r['lossN']:>11.3f}{r['best5']:>9.4f}{r['top1']:>11.4f}{r['r5']:>8.3f}{r['val_best5']:>9.4f}")
        store.setdefault(name,[]).append(r)

print()
print(f"{'setting':<20}{'test_b5 mean':>14}{'top1 mean':>11}{'R5@.5 mean':>12}{'loss_last':>11}")
for name,_ in runs:
    rs=store.get(name,[])
    if rs:
        print(f"{name:<20}{sum(x['best5'] for x in rs)/len(rs):>14.4f}"
              f"{sum(x['top1'] for x in rs)/len(rs):>11.4f}"
              f"{sum(x['r5'] for x in rs)/len(rs):>12.3f}"
              f"{sum(x['lossN'] for x in rs)/len(rs):>11.3f}")

print()
print("--- 300-epoch run: validation curve (seed mean) ---")
for name,root in runs[-1:]:
    pts={}
    for seed in (0,1):
        j=json.loads((root/f"results/full_seed{seed}.json").read_text(encoding="utf-8"))
        for h in j["history"]:
            if "val_best5_iou" in h: pts.setdefault(h["epoch"],[]).append(h["val_best5_iou"])
    for e in sorted(pts):
        if e in (1,5,10,20,40,60,80,100,120,150,180,200,240,280,300) or e==max(pts):
            print(f"   ep{e:>4}  val_best5={sum(pts[e])/len(pts[e]):.4f}")
    best_ep = max(pts, key=lambda e: sum(pts[e])/len(pts[e]))
    print(f"   -> val peak {sum(pts[best_ep])/len(pts[best_ep]):.4f} at epoch {best_ep}")
