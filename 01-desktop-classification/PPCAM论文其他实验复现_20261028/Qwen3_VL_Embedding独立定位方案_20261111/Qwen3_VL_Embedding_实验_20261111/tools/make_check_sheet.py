# -*- coding: utf-8 -*-
"""拼一张用于人工核对的样本图（标签用英文，避免中文字体问题）。"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(
    r"C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028"
    r"\Qwen_PSAM_多模态形态定位_20261107\review\区域文本真实形态12类_20261107\dataset"
)
OUT = Path(__file__).resolve().parents[1] / "figures" / "_check_fold_gap.png"

ITEMS = [
    ("fold_g01_dim", "fold dim"),
    ("fold_g01_bright", "fold bright"),
    ("fold_g02_dim", "fold g02 dim"),
    ("dark_gap_cavity_g01_dim", "gap dim"),
    ("dark_gap_cavity_g01_bright", "gap bright"),
    ("dark_gap_cavity_g02_dim", "gap g02 dim"),
    ("curl_g01_dim", "curl dim"),
    ("curl_g02_dim", "curl g02 dim"),
    ("spiral_g02_dim", "spiral g02 dim"),
]

TILE = 260
COLS = 3
rows = (len(ITEMS) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * TILE, rows * (TILE + 22)), "black")
draw = ImageDraw.Draw(sheet)

for i, (stem, label) in enumerate(ITEMS):
    path = ROOT / "images" / f"{stem}.png"
    cx, cy = (i % COLS) * TILE, (i // COLS) * (TILE + 22)
    if not path.exists():
        draw.text((cx + 6, cy + TILE // 2), f"{label}: MISSING", fill="red")
        continue
    img = Image.open(path).convert("RGB").resize((TILE, TILE))
    sheet.paste(img, (cx, cy))
    draw.text((cx + 6, cy + TILE + 4), label, fill="yellow")

OUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUT)
print("saved", OUT, sheet.size)
