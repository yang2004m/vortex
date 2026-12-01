import json
from pathlib import Path
W=Path(r"D:/success")
def s(root,v,seed=0):
    j=json.loads((root/f"results/{v}_seed{seed}.json").read_text(encoding="utf-8"))
    return j["seconds"]
print(f"  orig 300 full seed0 : 1920 updates,  8 val evals -> {s(W/'AuroraEvidence-300','full'):.1f}s")
print(f"  orig 100 full seed0 :  640 updates,  8 val evals -> {s(W/'AuroraEvidence-100','full'):.1f}s")
print(f"  L120-100 full seed0 : 1920 updates, 25 val evals -> {s(W/'AuroraEvidence-L120-100','full'):.1f}s")
print()
print("  difference at equal updates (1920): 100@120ep - 300@40ep = "
      f"{s(W/'AuroraEvidence-L120-100','full')-s(W/'AuroraEvidence-300','full'):+.1f}s from 17 extra validation passes")
