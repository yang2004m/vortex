import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from PIL import Image, ImageDraw

p = r"D:/success/data/杨卓强审核/image/train/002/c_N20031219G033143.jpg"
im = Image.open(p).convert("L")
w, h = im.size
a = np.asarray(im).astype(float)

print("per-tile brightness (16 tiles, row-major). 'black' = <3 mean")
tiles = []
for r in range(4):
    for c in range(4):
        box = (c*w//4, r*h//4, (c+1)*w//4, (r+1)*h//4)
        t = im.crop(box)
        ta = np.asarray(t).astype(float)
        tiles.append(t)
        tag = "BLACK" if ta.mean() < 3 else ("dark" if ta.mean() < 15 else "signal")
        print(f"  tile {r*4+c+1:2d} (row{r+1},col{c+1}): mean={ta.mean():6.2f} std={ta.std():6.2f} max={ta.max():5.1f}  {tag}")

# montage with index labels
S = 110
pad = 18
M = Image.new("L", (4*S + 5*pad, 4*S + 5*pad), 255)
d = ImageDraw.Draw(M)
for i, t in enumerate(tiles):
    r, c = divmod(i, 4)
    x = pad + c*(S+pad); y = pad + r*(S+pad)
    M.paste(t, (x, y))
    d.rectangle([x-1, y-1, x+S, y+S], outline=128)
    d.text((x+3, y+3), str(i+1), fill=255)
M.save(r"D:/success/tmp/_tiles_montage.png")
print("\nsaved D:/success/tmp/_tiles_montage.png")
