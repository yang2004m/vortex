import json
p=r"D:\success\AuroraAlign-ECPR\runs_v2\formal-v2-20261115\fold0\val\predictions.json"
d=json.load(open(p,encoding="utf-8"))
print(type(d), (list(d)[:8] if isinstance(d,dict) else len(d)))
if isinstance(d,dict):
    k=list(d)[0]; print("first key", k); print(json.dumps(d[k], ensure_ascii=False)[:1200])
else:
    print(json.dumps(d[0], ensure_ascii=False)[:1200])
