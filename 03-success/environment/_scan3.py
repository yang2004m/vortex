from pathlib import Path
import hashlib, json, collections
root = Path(r"D:\success\data")
def sha(p, n=1<<20):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda: f.read(n), b''): h.update(c)
    return h.hexdigest()
fold={}
for d in ["0","1","11"]:
    for f in (root/d).glob("*.jpg"):
        fold.setdefault(sha(f), []).append(f"{d}/{f.name}")
ann = json.load(open(r"D:\success\data\真实图片与人工框_150张_20261111\annotations.json", encoding='utf-8'))
c=collections.Counter()
for im in ann['images']:
    hit = fold.get(im['image_sha256'], ['NONE'])
    c[(im['batch'], hit[0].split('/')[0])]+=1
print(c)
# which files in each folder are NOT annotated
annsha={im['image_sha256'] for im in ann['images']}
for d in ["0","1","11"]:
    fs=list((root/d).glob("*.jpg"))
    notann=[f.name for f in fs if sha(f) not in annsha]
    print(d, "total", len(fs), "not-in-annotations", len(notann), notann[:5])
