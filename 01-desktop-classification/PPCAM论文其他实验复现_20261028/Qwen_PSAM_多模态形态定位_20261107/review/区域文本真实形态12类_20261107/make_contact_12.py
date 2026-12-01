from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont


root = Path(__file__).resolve().parent
preview = root / "_preview"
manifest = json.loads((preview / "preview_manifest.json").read_text(encoding="utf-8"))
categories = [group["category_id"] for group in manifest["groups"]]
rows = manifest["rows"]
font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
cell_w, image_h, label_h = 220, 210, 28
sheet = Image.new("RGB", (cell_w * 4, (image_h + label_h) * 3), (240, 244, 247))
draw = ImageDraw.Draw(sheet)
for index, category_id in enumerate(categories):
    row = next(
        row
        for row in rows
        if row["category_id"] == category_id and row["brightness"] == "bright"
    )
    x = (index % 4) * cell_w
    y = (index // 4) * (image_h + label_h)
    sheet.paste(Image.open(preview / row["image"]).convert("RGB").resize((210, 210)), (x + 5, y))
    draw.text(
        (x + 8, y + image_h + 2),
        row["category_name_zh"],
        font=font,
        fill=(25, 45, 62),
    )
target = preview / "preview_12.png"
sheet.save(target)
print(target)
