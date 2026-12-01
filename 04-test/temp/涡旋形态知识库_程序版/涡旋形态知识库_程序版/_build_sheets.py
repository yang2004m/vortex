"""把裁图按 3x3 放大拼版，每格带 case_id 标签，供批量目视说明使用。"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "_caption_work"
SHEETS = WORK / "sheets"
MANIFESTS = WORK / "manifests"
SHEET_SIZE = 9
SCALE = 4

FONT_PATH = Path(r"C:\Windows\Fonts\arialbd.ttf")
if not FONT_PATH.is_file():
    FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")


def tile(path, cell, label):
    with Image.open(path) as image:
        gray = image.convert("L")
        width, height = gray.size
        scale = min(8.0, cell / max(width, height))
        scaled = gray.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
    canvas = Image.new("L", (cell, cell + 34), 10)
    x = (cell - scaled.width) // 2
    y = 34 + (cell - scaled.height) // 2
    canvas.paste(scaled, (x, y))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(FONT_PATH), 26)
    draw.rectangle([0, 0, cell, 33], fill=0)
    draw.text((8, 3), label, fill=235, font=font)
    return canvas


def build():
    tasks = [json.loads(line) for line in (WORK / "tasks.jsonl").read_text("utf-8").splitlines() if line.strip()]
    groups = [tasks[i:i + SHEET_SIZE] for i in range(0, len(tasks), SHEET_SIZE)]
    SHEETS.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for old in list(SHEETS.glob("sheet_*.jpg")) + list(MANIFESTS.glob("sheet_*.jsonl")):
        old.unlink()
    cells = []
    for index, group in enumerate(groups, 1):
        cell = 420
        tiles = [tile(task["image_path"], cell, task["case_id"]) for task in group]
        columns = 3
        rows = (len(tiles) + columns - 1) // columns
        gap = 6
        width = columns * cell + (columns + 1) * gap
        height = rows * (cell + 34) + (rows + 1) * gap
        sheet = Image.new("L", (width, height), 6)
        for position, canvas in enumerate(tiles):
            row, column = divmod(position, columns)
            sheet.paste(canvas, (gap + column * (cell + gap), gap + row * (cell + 34 + gap)))
        sheet_path = SHEETS / f"sheet_{index:04d}.jpg"
        sheet.save(sheet_path, quality=90, optimize=True)
        manifest_path = MANIFESTS / f"sheet_{index:04d}.jsonl"
        manifest_path.write_text(
            "".join(json.dumps({**t, "sheet": sheet_path.as_posix()}, ensure_ascii=False) + "\n" for t in group),
            encoding="utf-8")
        cells.append({"sheet": sheet_path.as_posix(), "items": [
            {"case_id": t["case_id"], "image_path": t["image_path"]} for t in group]})
    (WORK / "sheets_index.json").write_text(json.dumps(cells, ensure_ascii=False), encoding="utf-8")
    total_bytes = sum(p.stat().st_size for p in SHEETS.glob("sheet_*.jpg"))
    print(json.dumps({"sheets": len(groups), "per_sheet": SHEET_SIZE, "mb": round(total_bytes / 1048576, 1)},
                     ensure_ascii=False))


if __name__ == "__main__":
    build()
