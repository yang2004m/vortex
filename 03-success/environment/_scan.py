from pathlib import Path
import os
root = Path(r"D:\success\data")
for d in ["0","1","11","Event","Yellow River Station All-sky imager aurora dataset"]:
    p = root/d
    files = [f for f in p.rglob("*") if f.is_file()]
    print(d, "files:", len(files), "exts:", sorted({f.suffix.lower() for f in files}))
    sub = {}
    for f in files:
        sub.setdefault(str(f.parent.relative_to(p)), 0)
        sub[str(f.parent.relative_to(p))] += 1
    print("  subdirs:", dict(list(sub.items())[:10]))
