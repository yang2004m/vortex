# -*- coding: utf-8 -*-
"""把 150 个人工框内的区域裁出来拼成联系表，用于初步判断 S/Z 形态。"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(r"C:\Users\DeepLearningGroup\Desktop\classification\真实图片与人工框_150张_20261111")
OUT = Path(__file__).resolve().parents[1] / "figures"
PER_SHEET = 75
COLS = 10
TILE = 150


def main() -> int:
    data = json.loads((ROOT / "annotations.json").read_text(encoding="utf-8"))
    items = data["images"]
    print(f"n={len(items)}")

    for page in range(0, len(items), PER_SHEET):
        chunk = items[page:page + PER_SHEET]
        rows = (len(chunk) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * TILE, rows * (TILE + 16)), "black")
        draw = ImageDraw.Draw(sheet)
        for i, rec in enumerate(chunk):
            idx = page + i + 1
            cx, cy = (i % COLS) * TILE, (i // COLS) * (TILE + 16)
            img = Image.open(ROOT / rec["image"]).convert("RGB")
            x1, y1, x2, y2 = (float(v) for v in rec["box_xyxy"])
            crop = img.crop((int(x1), int(y1), int(x2), int(y2))).resize((TILE, TILE))
            sheet.paste(crop, (cx, cy))
            draw.text((cx + 3, cy + TILE + 2), f"{idx:03d} {rec['batch'][:4]}", fill=(255, 210, 80))
        out = OUT / f"_real_crops_p{page // PER_SHEET + 1}.png"
        sheet.save(out)
        print("saved", out.name, sheet.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
