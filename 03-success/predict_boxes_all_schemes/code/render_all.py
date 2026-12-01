"""Render every scheme's predicted boxes.

Outputs (under predict_boxes_all_schemes\\viz)

    <scheme>\\<image_id>.jpg        original image + top-5 boxes (+ GT box in green)
    sheets\\<scheme>_contact.jpg    6x4 contact sheet for one scheme
    sheets\\compare_<image_id>.jpg  all schemes side by side for one image
    sheets\\setB_all.jpg           all Set-B images x all schemes
    index.html                     browsable gallery

Boxes: rank 1 red, 2 orange, 3 yellow, 4 magenta, 5 blue; human GT box = green dashed.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

RANK_COLORS = {1: (255, 40, 40), 2: (255, 150, 30), 3: (255, 230, 40),
               4: (235, 60, 220), 5: (40, 160, 255)}
GT_COLOR = (40, 255, 90)
SCHEMES = ["AuroraAlign", "AuroraAlign-CDG", "AuroraAlign-CSDM", "AuroraAlign-MSP",
           "AuroraAlign-ECPR", "AuroraAlign-HVRG", "AuroraAlign-SP",
           "GeoAurora-VL", "GeoAurora-VL-v2"]

_FONT_CANDIDATES = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf",
                    r"C:\Windows\Fonts\calibri.ttf"]


def font(size: int) -> ImageFont.FreeTypeFont:
    for f in _FONT_CANDIDATES:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_preds(scheme: str, split: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, int]]:
    p = C.WORK / "preds" / f"{scheme}_{split}.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    df = df[df["split"] == split]
    out = {}
    for iid, g in df.sort_values("rank").groupby("image_id"):
        boxes = g[["x0", "y0", "x1", "y1"]].to_numpy(float)
        out[str(iid)] = (boxes, g["score"].to_numpy(float), int(g["fold"].iloc[0]))
    return out


def draw_boxes(img: Image.Image, boxes: np.ndarray, scores: np.ndarray,
               gt: Optional[np.ndarray] = None, width: int = 3,
               label_scale: float = 1.0, k: int = 5) -> Image.Image:
    boxes = np.asarray(boxes, float)[:k]
    scores = np.asarray(scores, float)[:k]
    im = img.convert("RGB").copy()
    dr = ImageDraw.Draw(im)
    fs = max(11, int(min(im.width, im.height) * 0.026 * label_scale))
    f = font(fs)
    # dashed green GT first (under the predictions)
    if gt is not None and np.all(np.isfinite(gt)):
        _dashed_rect(dr, gt, GT_COLOR, width + 1)
        dr.text((gt[0] + 2, gt[3] + 1), "GT", fill=GT_COLOR, font=f)
    for r, (b, s) in enumerate(zip(boxes, scores), 1):
        col = RANK_COLORS.get(min(r, 5), (255, 255, 255))
        dr.rectangle([b[0], b[1], b[2], b[3]], outline=col, width=width if r == 1 else max(2, width - 1))
        label = f"#{r} {s:.2f}"
        try:
            tw = dr.textlength(label, font=f)
        except Exception:
            tw = fs * len(label) * 0.6
        tx = min(max(1.0, b[0] + 2), max(1.0, im.width - tw - 3))
        ty = b[1] - fs - 2
        if ty < 0:
            ty = b[1] + 2
        dr.text((tx, ty), label, fill=col, font=f)
    return im


def _dashed_rect(dr: ImageDraw.ImageDraw, b, color, width=4, dash=8):
    x0, y0, x1, y1 = [float(v) for v in b]
    for (xa, ya, xb, yb) in ((x0, y0, x1, y0), (x1, y0, x1, y1),
                             (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = max(abs(xb - xa), abs(yb - ya))
        n = max(1, int(length // dash))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1.0, (k + 1) / n)
            dr.line([xa + (xb - xa) * t0, ya + (yb - ya) * t0,
                     xa + (xb - xa) * t1, ya + (yb - ya) * t1], fill=color, width=width)


def _caption(img: Image.Image, text: str, height: int = 18, scale=1.0) -> Image.Image:
    lines = text.split("\n")
    fs = max(10, int(11 * scale))
    f = font(fs)
    lh = fs + 3
    h = max(height, lh * len(lines) + 4)
    out = Image.new("RGB", (img.width, img.height + h), (16, 16, 20))
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    for i, ln in enumerate(lines):
        dr.text((3, img.height + 2 + i * lh), ln, fill=(225, 225, 225), font=f)
    return out


def cell(img: Image.Image, size: int, caption: str) -> Image.Image:
    im = img.convert("RGB").copy()
    im.thumbnail((size, size), Image.BILINEAR)
    return _caption(im, caption)


def grid(cells: List[Image.Image], cols: int, pad: int = 6,
         bg=(10, 10, 12)) -> Image.Image:
    if not cells:
        return Image.new("RGB", (10, 10), bg)
    cw = max(c.width for c in cells)
    ch = max(c.height for c in cells)
    rows = (len(cells) + cols - 1) // cols
    W = cols * cw + (cols + 1) * pad
    H = rows * ch + (rows + 1) * pad
    out = Image.new("RGB", (W, H), bg)
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        out.paste(c, (pad + k * (cw + pad), pad + r * (ch + pad)))
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--top1", action="store_true",
                    help="只画每个方案分数最高的那 1 个框，输出到 viz_top1/")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sheets-only", action="store_true")
    args = ap.parse_args(sys.argv[1:])
    K = 1 if args.top1 else int(args.k)
    viz = C.WORK / ("viz_top1" if args.top1 else "viz")
    sheets = viz / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    A = C.load_images("A")
    B = C.load_images("B")
    gt = C.gt_boxes()
    preds = {s: {"A": load_preds(s, "A"), "B": load_preds(s, "B")} for s in SCHEMES}

    # ---------- per image, per scheme -------------------------------------
    for split, imgs in ((("A", A), ("B", B)) if not args.sheets_only else ()):
        for _, r in imgs.iterrows():
            iid = str(r["image_id"])
            src = Path(r["path"])
            if not src.exists():
                continue
            base = Image.open(src)
            g = gt.get(iid)
            for s in SCHEMES:
                rec = preds[s][split].get(iid)
                if rec is None:
                    continue
                d = viz / s
                d.mkdir(parents=True, exist_ok=True)
                draw_boxes(base, rec[0], rec[1], g, k=K).save(
                    d / f"{iid}.jpg", quality=88)
        print("overlays", split, "done", flush=True)

    # ---------- contact sheets (one per scheme) ---------------------------
    rng = np.random.default_rng(0)
    pos = A[A.has_gt == 1].image_id.tolist()
    neg = A[A.label == 0].image_id.tolist()
    pick = list(rng.choice(pos, 12, replace=False)) + list(rng.choice(neg, 12, replace=False))
    pick = [str(x) for x in pick]
    img_by_id = {str(r.image_id): r for _, r in A.iterrows()}
    for s in SCHEMES:
        cells = []
        for iid in pick:
            rec = preds[s]["A"].get(iid)
            if rec is None:
                continue
            im = draw_boxes(Image.open(img_by_id[iid]["path"]), rec[0], rec[1],
                            gt.get(iid), width=3, label_scale=2.6, k=min(K, 2))
            tag = "P" if int(img_by_id[iid]["has_gt"]) else "N"
            cells.append(cell(im, 250, f"{tag} {iid[:26]} f{rec[2]}"))
        grid(cells, cols=4).save(sheets / f"{s}_contact.jpg", quality=90)
        print("contact", s, flush=True)

    # ---------- cross-scheme comparison --------------------------------
    cmp_ids = pick[:8]
    for iid in cmp_ids:
        rec = img_by_id[iid]
        base = Image.open(rec["path"])
        g = gt.get(iid)
        cells = [cell(draw_boxes(base, np.zeros((0, 4)), np.zeros(0), g, width=3,
                                 label_scale=3.2), 330, "GT only")]
        for s in SCHEMES:
            p = preds[s]["A"].get(iid)
            if p is None:
                cells.append(cell(base.convert("RGB"), 330, f"{s}\n(no run)"))
                continue
            im = draw_boxes(base, p[0], p[1], g, width=4, label_scale=3.2, k=1)
            cells.append(cell(im, 330, f"{s}\n#1 score={p[1][0]:.2f}"))
        grid(cells, cols=5).save(sheets / f"compare_{iid}.jpg", quality=90)

    # ---------- Set B: every scheme x every new image -------------------
    b_ids = [str(x) for x in B.image_id]
    for iid in b_ids:
        rec = B[B.image_id == iid].iloc[0]
        base = Image.open(rec["path"])
        cells = [cell(base.convert("RGB"), 330, f"IMAGE {iid}")]
        for s in SCHEMES:
            p = preds[s]["B"].get(iid)
            cells.append(cell(base.convert("RGB"), 330, f"{s} (missing)") if p is None
                         else cell(draw_boxes(base, p[0], p[1], None, width=4,
                                              label_scale=3.2, k=1),
                                   330, f"{s}\n#1 score={p[1][0]:.2f}"))
        grid(cells, cols=5).save(sheets / f"setB_{iid}.jpg", quality=90)

    # ---------- one big matrix: rows = images, cols = schemes -----------
    if K == 1:
        rows_ids = [("A", pick[0]), ("A", pick[1]), ("A", pick[2]), ("B", b_ids[0])]
        cells = [text_cell(250, "IMAGE")]
        cells += [text_cell(250, s) for s in SCHEMES]
        for split, iid in rows_ids:
            src = (img_by_id[iid]["path"] if split == "A"
                   else B[B.image_id == iid].iloc[0]["path"])
            base = Image.open(src)
            g = gt.get(iid) if split == "A" else None
            cells.append(text_cell(250, f"{iid}\n({split})"))
            for s in SCHEMES:
                p = preds[s][split].get(iid)
                if p is None:
                    cells.append(text_cell(250, "no run"))
                    continue
                im = draw_boxes(base, p[0], p[1], g, width=4, label_scale=3.0, k=1)
                cells.append(cell(im, 250, f"{s.split('-')[-1]}  #{1} {p[1][0]:.2f}"))
        grid(cells, cols=len(SCHEMES) + 1).save(sheets / "top1_matrix.jpg", quality=90)
        print("matrix", flush=True)

    _write_index(viz, sheets, A, B)
    print("RENDER_DONE", flush=True)


def text_cell(size: int, text: str) -> Image.Image:
    im = Image.new("RGB", (size, int(size * 1.12)), (18, 19, 24))
    dr = ImageDraw.Draw(im)
    f = font(max(12, size // 12))
    y = 8
    for ln in text.split("\n"):
        dr.text((6, y), ln, fill=(225, 225, 230), font=f)
        y += max(12, size // 12) + 5
    return im


def _write_index(viz: Path, sheets: Path, A: pd.DataFrame, B: pd.DataFrame) -> None:
    rel_sheets = sorted(p.name for p in sheets.glob("*.jpg"))
    imgs = []
    for _, r in pd.concat([B, A.head(80)]).iterrows():
        imgs.append(str(r["image_id"]))
    parts = ["""<!doctype html><meta charset="utf-8"><title>9 方案 · top-1 预测框</title>
<style>body{background:#0e0f12;color:#ddd;font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:18px}
h2{font-size:15px;color:#9cd;margin-top:22px} img{max-width:100%;border-radius:6px}
.card{display:inline-block;background:#171920;border:1px solid #2a2d38;border-radius:8px;padding:6px;margin:6px;vertical-align:top}
.cap{font-size:11px;color:#9aa;max-width:250px;word-break:break-all} a{color:#6cf}</style>
<h1>9 个方案 · 每个方案分数最高的框（top-1）</h1>
<p style="color:#9ab">红框 = 该方案的 rank-1 预测框，绿虚线 = 人工 GT 框。</p>
<h2>方案 × 图片 总览</h2>"""]
    if (sheets / "top1_matrix.jpg").exists():
        parts.append('<img src="sheets/top1_matrix.jpg">')
    parts.append("<h2>汇总图（方案对比 / 新图 / 每方案 24 图）</h2>")
    for name in rel_sheets:
        parts.append(f'<div class="card"><a href="sheets/{name}"><img src="sheets/{name}" '
                     f'style="max-width:520px"></a><div class="cap">{name}</div></div>')
    parts.append("<h2>逐图（每方案一张，仅 top-1）</h2>")
    for iid in imgs:
        cards = []
        for s in SCHEMES:
            p = viz / s / f"{iid}.jpg"
            if p.exists():
                cards.append(f'<div class="card"><a href="{s}/{iid}.jpg">'
                             f'<img src="{s}/{iid}.jpg" style="max-width:240px"></a>'
                             f'<div class="cap">{s}</div></div>')
        if cards:
            parts.append(f"<div><b>{html.escape(iid)}</b><br>{''.join(cards)}</div>")
    (viz / "index.html").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
