# -*- coding: utf-8 -*-
"""把真实集拼成联系表，用于估计形态分布（尤其 S 形占比）。"""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "figures"

SETS = [
    (Path(r"C:\Users\DeepLearningGroup\Desktop\classification\000\1"), 100, "real_1_100"),
    (Path(r"C:\Users\DeepLearningGroup\Desktop\classification\000\11"), 50, "real_11_50"),
]


def sheet(files: list[Path], cols: int, tile: int, out: Path) -> None:
    rows = (len(files) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows * (tile + 14)), "black")
    draw = ImageDraw.Draw(canvas)
    for i, f in enumerate(files):
        cx, cy = (i % cols) * tile, (i // cols) * (tile + 14)
        try:
            img = Image.open(f).convert("RGB").resize((tile, tile))
            canvas.paste(img, (cx, cy))
        except Exception:
            draw.text((cx + 4, cy + tile // 2), "ERR", fill="red")
        draw.text((cx + 3, cy + tile + 1), f"{i+1:03d}", fill=(255, 210, 80))
    canvas.save(out)
    print("saved", out, canvas.size)


for root, limit, tag in SETS:
    files = sorted(root.glob("*.jpg"))[:limit]
    cols = 10 if len(files) > 50 else 8
    sheet(files, cols, 130, OUT / f"_real_{tag}.png")
