"""Create review-only contact sheets; never modify source images."""
from pathlib import Path
import json
import re
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
REVIEW = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Aurora"
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
records = []
for index, line in enumerate((DATA / "box.txt").read_text(encoding="utf-8-sig").splitlines(), 1):
    parts = line.split()
    boxes = [list(map(float, parts[k:k+4])) for k in range(1, len(parts), 4)]
    records.append({"index": index, "filename": parts[0], "path": str(DATA / "loc_test" / parts[0]), "boxes": boxes})
for offset in range(0, len(records), 9):
    sheet = Image.new("RGB", (1320, 1440), "#202020")
    draw = ImageDraw.Draw(sheet)
    for j, record in enumerate(records[offset:offset+9]):
        x, y = (j % 3) * 440, (j // 3) * 480
        with Image.open(record["path"]) as source:
            tile = source.convert("RGB")
        d = ImageDraw.Draw(tile)
        for box in record["boxes"]:
            d.rectangle(box, outline="#ff6767", width=1)
        sheet.paste(tile, (x, y+40))
        draw.text((x+5, y+3), f'{record["index"]:02d} {record["filename"]}', fill="white", font=font)
    sheet.save(REVIEW / f"loc39_review_page{offset//9+1:02d}.jpg", quality=95)
(REVIEW / "loc39_review_index.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Created {len(records)} image reviews across 5 contact sheets in {REVIEW}")

# This reduces repeat views of prefix variants, without changing any split.
representatives = {}
for path in sorted((DATA / "val" / "0").glob("*.jpg")):
    base_name = re.search(r"N[0-9]+G[0-9]+", path.name).group(0)
    if base_name not in representatives or path.name.startswith("N"):
        representatives[base_name] = path
ordered = sorted(representatives.items())
selected = [ordered[round(i * (len(ordered) - 1) / 119)][1] for i in range(120)]
negative_records = [{"index": i, "filename": p.name, "path": str(p), "base_name": re.search(r"N[0-9]+G[0-9]+", p.name).group(0)} for i, p in enumerate(selected, 1)]
for offset in range(0, len(negative_records), 12):
    sheet = Image.new("RGB", (1320, 1110), "#202020")
    draw = ImageDraw.Draw(sheet)
    for j, record in enumerate(negative_records[offset:offset+12]):
        x, y = (j % 4) * 330, (j // 4) * 370
        with Image.open(record["path"]) as source:
            tile = source.convert("RGB").resize((330, 330), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y+40))
        draw.text((x+4, y+4), f'{record["index"]:03d} {record["filename"]}', fill="white", font=font)
    sheet.save(REVIEW / f"val0_screen_page{offset//12+1:02d}.jpg", quality=95)
(REVIEW / "val0_screen_index.json").write_text(json.dumps(negative_records, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Created 120 negative-class review tiles from {len(ordered)} base names")
