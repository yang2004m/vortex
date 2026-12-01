"""Pick 5 human vortex boxes + 5 paired hard negatives from the 150-image set.

The annotation file has label == 1 for all 150 records (no negatives), so the
negative side is constructed rather than human-confirmed:
  same image, same crop size, window maximum mean brightness outside the
  annotated box (IoU <= 0.1)  ->  a bright auroral patch that is NOT the
  annotated vortex. That is a hard negative, not a dark corner.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PIL import Image, ImageDraw

P = Path(r"D:/success/data/真实图片与人工框_150张_20261111")
OUT = Path(r"D:/success/tmp/crops_vn")
OUT.mkdir(parents=True, exist_ok=True)


def iou(a, b):
    lo = np.maximum(a[:2], b[:2]); hi = np.minimum(a[2:], b[2:])
    inter = np.maximum(hi - lo, 0).prod()
    aa = np.maximum(a[2:] - a[:2], 0).prod(); bb = np.maximum(b[2:] - b[:2], 0).prod()
    return inter / max(aa + bb - inter, 1e-9)


def best_negative(arr, box, size):
    """window of `size` with max mean brightness, IoU<=0.1 with box, inside frame."""
    H, W = arr.shape
    w, h = size
    best = None
    for y in range(0, H - h + 1, 8):
        for x in range(0, W - w + 1, 8):
            win = [x, y, x + w, y + h]
            if iou(np.array(win, float), box) > 0.1:
                continue
            m = arr[y:y + h, x:x + w].mean()
            if best is None or m > best[0]:
                best = (m, win)
    return best


def main():
    recs = json.loads((P / "annotations.json").read_text(encoding="utf-8"))["images"]
    recs = [r for r in recs if r["label"] == 1]

    # 5 vortex boxes with box size close to the median, spread over the list
    med_w = 107; med_h = 103
    recs.sort(key=lambda r: abs((r["box_xyxy"][2] - r["box_xyxy"][0]) - med_w)
                          + abs((r["box_xyxy"][3] - r["box_xyxy"][1]) - med_h))
    pool = recs[:60]
    pick = [pool[i] for i in (0, 12, 24, 36, 48)]

    rows = []
    for k, r in enumerate(pick, 1):
        img = Image.open(P / r["image"]).convert("L")
        arr = np.asarray(img).astype(float)
        box = np.array(r["box_xyxy"], float)
        x0, y0, x1, y1 = box
        w, h = int(round(x1 - x0)), int(round(y1 - y0))
        vc = (int(round(x0)), int(round(y0)), int(round(x0)) + w, int(round(y0)) + h)
        vc = (max(vc[0], 0), max(vc[1], 0), min(vc[2], 440), min(vc[3], 440))
        neg = best_negative(arr, box, (w, h))
        if neg is None:
            continue
        rows.append(dict(idx=k, image_id=r["image_id"], image=str(P / r["image"]),
                         batch=r["batch"], vbox=vc, nbox=neg[1],
                         vmean=float(arr[vc[1]:vc[3], vc[0]:vc[2]].mean()),
                         nmean=float(neg[0]), w=w, h=h))

    print(f"{'#':<3}{'image_id':<28}{'box':<26}{'neg box':<26}{'meanV':>7}{'meanN':>7}")
    for r in rows:
        print(f"{r['idx']:<3}{r['image_id']:<28}{str(r['vbox']):<26}{str(r['nbox']):<26}"
              f"{r['vmean']:>7.1f}{r['nmean']:>7.1f}")

    # save crops
    for r in rows:
        img = Image.open(r["image"]).convert("L")
        img.crop(r["vbox"]).save(OUT / f"V{r['idx']}.png")
        img.crop(r["nbox"]).save(OUT / f"N{r['idx']}.png")

    # montage: row 1 = vortex, row 2 = paired negative
    S, pad, lab = 150, 22, 16
    M = Image.new("L", (5 * S + 6 * pad, 2 * S + 3 * pad + lab), 255)
    d = ImageDraw.Draw(M)
    for i, r in enumerate(rows):
        img = Image.open(r["image"]).convert("L")
        for row, (key, tag) in enumerate([("vbox", "V"), ("nbox", "N")]):
            c = img.crop(r[key]).resize((S, S), Image.BICUBIC)
            x = pad + i * (S + pad); y = pad + row * (S + pad)
            M.paste(c, (x, y))
            d.rectangle([x - 1, y - 1, x + S, y + S], outline=140)
            d.text((x + 3, y + 2), f"{tag}{r['idx']}", fill=255)
    d.text((pad, 2), "row 1 = human vortex box   row 2 = same-image bright patch outside it",
           fill=0)
    M.save(OUT / "_montage.png")
    print(f"\nsaved crops + montage -> {OUT}")
    (OUT / "picks.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
