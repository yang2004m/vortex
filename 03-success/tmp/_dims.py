from PIL import Image
from pathlib import Path
cands = [
 r"D:\success\data\1\001.jpg",
 r"D:\success\data\11\c_N20031222G141131.jpg",
 r"D:\success\data\Event\ZFWI15180_20180324_215610_5577_04S.png",
 r"D:\success\data\Aurora-tscam调整后\train\0\c_N20031219G033153.jpg",
 r"D:\success\data\Yellow River Station All-sky imager aurora dataset\Yellow River Station All-sky imager aurora dataset\Dataset1\Dataset1\arc\弧状001.jpg",
]
for c in cands:
    p = Path(c)
    if p.exists():
        im = Image.open(p)
        print(im.size, im.mode, p.name)
    else:
        print("MISSING", p)
print("--- subdirs of YRS ---")
for p in sorted(Path(r"D:\success\data\Yellow River Station All-sky imager aurora dataset").rglob("*"))[:0]:
    pass
base = Path(r"D:\success\data\Yellow River Station All-sky imager aurora dataset")
for d in sorted([x for x in base.rglob("*") if x.is_dir()])[:12]:
    print("  ", d.relative_to(base), len(list(d.glob("*"))))
print("--- Aurora-tscam ---")
base2 = Path(r"D:\success\data\Aurora-tscam调整后")
for d in sorted([x for x in base2.rglob("*") if x.is_dir()])[:12]:
    print("  ", d.relative_to(base2), len(list(d.glob("*"))))
