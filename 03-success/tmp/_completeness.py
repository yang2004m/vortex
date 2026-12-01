import json
from pathlib import Path
W = Path(r"D:/success")
for name, root in [("L120-100", W/"AuroraEvidence-L120-100"), ("L120-300", W/"AuroraEvidence-L120-300"),
                   ("L300-100", W/"AuroraEvidence-L300-100"), ("L300-300", W/"AuroraEvidence-L300-300")]:
    got = {}
    for p in (root/"results").glob("*_seed*.json"):
        if "predictions" in p.name or p.name.startswith("shuffle_seed"): continue
        v, s = p.name.rsplit("_seed", 1); seed = s.split(".")[0]
        got.setdefault(v, []).append(int(seed))
    complete = {k: sorted(v) for k, v in sorted(got.items()) if sorted(v) == [0, 1]}
    print(f"{name}: complete(both seeds)={list(complete)}")
    print(f"   partial={{{', '.join(f'{k}:{sorted(v)}' for k,v in sorted(got.items()) if sorted(v)!=[0,1]) or '-'}}}")
