import json
from pathlib import Path
W = Path(r"D:/success")
rows = [("100 @40ep",  W/"AuroraEvidence-100",    125),
        ("300 @40ep",  W/"AuroraEvidence-300",    381),
        ("100 @120ep", W/"AuroraEvidence-L120-100",125),
        ("100 @300ep", W/"AuroraEvidence-L300-100",125),
        ("300 @300ep", W/"AuroraEvidence-L300-300",381)]
print(f"{'setting':<12}{'epochs':>7}{'updates':>9}{'passes':>8}{'best_ep':>8}{'loss@best':>11}{'loss@last':>11}")
for name, root, regions in rows:
    for seed in (0,1):
        p = root/f"results/full_seed{seed}.json"
        if not p.exists(): continue
        j = json.loads(p.read_text(encoding="utf-8")); h = j["history"]
        per = -(-regions//8); upd = per*len(h); passes = upd*8/regions
        lb = next((x["loss"] for x in h if x["epoch"]==j["best_epoch"]), None)
        print(f"{name:<12}{len(h):>7}{upd:>9}{passes:>8.0f}{j['best_epoch']:>8}"
              f"{lb:>11.3f}{h[-1]['loss']:>11.3f}   s{seed}")
