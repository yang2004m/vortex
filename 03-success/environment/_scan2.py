from pathlib import Path
import hashlib, collections, json
root = Path(r"D:\success\data")
def sha(p, n=1<<20):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda: f.read(n), b''): h.update(c)
    return h.hexdigest()
info={}
for d in ["0","1","11"]:
    for f in sorted((root/d).glob("*.jpg")):
        pre = f.name.split('_')[0] if '_' in f.name else 'NUM'
        info.setdefault(d, collections.Counter())[pre]+=1
for d,c in info.items(): print(d, dict(c))
# index shas of all
shas = {}
for d in ["0","1","11"]:
    for f in (root/d).glob("*.jpg"):
        shas.setdefault(sha(f), []).append(str(f))
print("unique sha among 0/1/11:", len(shas), "total files:", sum(len(v) for v in shas.values()))
ann = json.load(open(r"D:\success\data\真实图片与人工框_150张_20261111\annotations.json", encoding='utf-8'))
hits=0
for im in ann['images']:
    s=im['image_sha256']
    if s in shas:
        hits+=1
        if hits<=5: print("MATCH", im['image_id'], shas[s][:3])
print("annotated images whose sha appears in 0/1/11:", hits, "/", len(ann['images']))
