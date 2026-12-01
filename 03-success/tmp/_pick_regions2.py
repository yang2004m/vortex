"""5 human vortex boxes (150-image set) + 5 label-matched non-vortex regions (data/0).

Pairing rule: each negative is a window of the SAME size as its positive box,
taken from a distinct class-0 frame, chosen so its mean brightness is closest
to that positive's box brightness (and not saturated). That controls crop size
and intensity, leaving class as the main difference.

Provenance note: positives are human-confirmed boxes (label==1). Negatives are
labelled at the FRAME level (folder data/0), with the window placed by a fixed
rule -- they are not individually human-boxed.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PIL import Image, ImageDraw

P = Path(r"D:/success/data/真实图片与人工框_150张_20261111")
NEG = Path(r"D:/success/data/0")
OUT = Path(r"D:/success/tmp/crops_vn2")
OUT.mkdir(parents=True, exist_ok=True)

SIZE = (107, 103)          # median human box size
TARGET_W = 72.0            # median positive-box brightness


def best_window(arr, size, target):
    H, W = arr.shape
    w, h = size
    best = None
    for y in range(0, H - h + 1, 6):
        for x in range(0, W - w + 1, 6):
            win = arr[y:y + h, x:x + w]
            if win.max() >= 250:          # skip saturated blobs
                continue
            m = win.mean()
            d = abs(m - target)
            if best is None or d < best[0]:
                best = (d, [x, y, x + w, y + h], m)
    return best


def main():
    recs = [r for r in json.loads((P / "annotations.json").read_text(encoding="utf-8"))["images"]
            if r["label"] == 1]
    recs.sort(key=lambda r: abs((r["box_xyxy"][2] - r["box_xyxy"][0]) - SIZE[0])
                          + abs((r["box_xyxy"][3] - r["box_xyxy"][1]) - SIZE[1]))
    picks = [recs[i] for i in (0, 12, 24, 36, 48)]

    negs = sorted(NEG.glob("*.jpg"))
    neg_idx = [int(round(k * (len(negs) - 1) / 5)) for k in (1, 2, 3, 4, 5)]

    rows = []
    for k, (r, ni) in enumerate(zip(picks, neg_idx), 1):
        pim = Image.open(P / r["image"]).convert("L")
        pa = np.asarray(pim).astype(float)
        x0, y0 = r["box_xyxy"][0], r["box_xyxy"][1]
        vbox = (int(round(x0)), int(round(y0)), int(round(x0)) + SIZE[0], int(round(y0)) + SIZE[1])
        vb = float(pa[vbox[1]:vbox[3], vbox[0]:vbox[2]].mean())

        nf = negs[ni]
        nim = Image.open(nf).convert("L")
        na = np.asarray(nim).astype(float)
        bw = best_window(na, SIZE, TARGET_W)
        rows.append(dict(idx=k, pos_id=r["image_id"], pos_img=str(P / r["image"]), vbox=vbox,
                         vmean=vb, neg_id=nf.stem, neg_img=str(nf), nbox=bw[1], nmean=bw[2],
                         bright_gap=abs(bw[2] - vb)))
        pim.crop(vbox).save(OUT / f"V{k}.png")
        nim.crop(tuple(bw[1])).save(OUT / f"N{k}.png")

    print(f"{'pair':<6}{'pos id':<28}{'vbox':<24}{'V mean':>8}  {'neg id':<22}{'N mean':>8}{'|gap|':>7}")
    for r in rows:
        print(f"V{r['idx']}/N{r['idx']:<3}{r['pos_id']:<28}{str(r['vbox']):<24}{r['vmean']:>8.1f}  "
              f"{r['neg_id']:<22}{r['nmean']:>8.1f}{r['bright_gap']:>7.1f}")

    S, pad, lab = 160, 10, 18
    M = Image.new("L", (5 * S + 6 * pad, 2 * S + 3 * pad + lab), 255)
    d = ImageDraw.Draw(M)
    for r in rows:
        for row, (path, tag) in enumerate([(OUT / f"V{r['idx']}.png", "V"),
                                           (OUT / f"N{r['idx']}.png", "N")]):
            c = Image.open(path).resize((S, S), Image.BICUBIC)
            x = pad + (r["idx"] - 1) * (S + pad); y = pad + lab + row * (S + pad)
            M.paste(c, (x, y))
            d.rectangle([x - 1, y - 1, x + S, y + S], outline=140)
            d.text((x + 3, y + 2), f"{tag}{r['idx']}", fill=255)
    d.text((pad, 2), "row 1 = V: human vortex box (label 1)    row 2 = N: class-0 frame, matched size+brightness",
           fill=0)
    M.save(OUT / "_montage.png")
    (OUT / "picks.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
