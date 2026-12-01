from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont


root = Path(__file__).resolve().parent
preview = root / "_smoke_50"
manifest = json.loads((preview / "preview_manifest.json").read_text(encoding="utf-8"))
rows = manifest["rows"]
font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
cell_w, image_h, label_h = 220, 170, 44
sheet = Image.new("RGB", (cell_w * 10, (image_h + label_h) * 5), (240, 244, 247))
draw = ImageDraw.Draw(sheet)
for index, category in enumerate(
    sorted({row["category_id"]: row for row in rows if row["variant"] == "target"}.values(),
           key=lambda row: row["category_id"])
):
    x = (index % 10) * cell_w
    y = (index // 10) * (image_h + label_h)
    image = Image.open(preview / category["image"]).convert("RGB").resize((170, 170))
    sheet.paste(image, (x + 25, y))
    draw.text(
        (x + 5, y + 172),
        f"{category['category_id']} · {category['category_name_zh']}",
        font=font,
        fill=(28, 48, 65),
    )
target = preview / "category_contact_sheet.png"
sheet.save(target)
print(target)
