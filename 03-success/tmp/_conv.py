from PIL import Image
from pathlib import Path
p = Path(r"D:/success/data/杨卓强审核/image/train/002/c_N20031219G033143.jpg")
print("magic:", p.read_bytes()[:12])
im = Image.open(p)
print("PIL format:", im.format, "mode:", im.mode, "size:", im.size)
out = Path(r"D:/success/tmp/_view_c20031219.png")
im.convert("RGB").save(out)
print("saved", out)
import numpy as np
a = np.asarray(im).astype(float)
print("pixel min/max/mean/std:", a.min(), a.max(), round(a.mean(),1), round(a.std(),1))
