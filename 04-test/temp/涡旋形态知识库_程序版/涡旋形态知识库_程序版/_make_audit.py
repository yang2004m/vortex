"""抽查用：随机抽若干条 v4 说明，和裁图拼成对照图，便于逐格核对。"""
import argparse
import importlib.util
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V3 = ROOT / "图文数据集_v3_形状判读"
CAPTIONS = ROOT / "图文数据集_v4_逐图说明" / "captions" / "captions.jsonl"
OUT = ROOT / "_caption_work" / "audit"

spec = importlib.util.spec_from_file_location("sheets", ROOT / "_build_sheets.py")
sheets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sheets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    captions = [json.loads(line) for line in CAPTIONS.read_text("utf-8").splitlines() if line.strip()]
    regions = {row["case_id"]: row for row in
               (json.loads(line) for line in (V3 / "regions.jsonl").read_text("utf-8").splitlines() if line.strip())}
    random.Random(args.seed).shuffle(captions)
    picked = captions[:args.count]

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("audit_*.jpg"):
        old.unlink()
    rows = []
    for start in range(0, len(picked), 9):
        group = picked[start:start + 9]
        tiles = [sheets.tile((V3 / regions[item["case_id"]]["crop"]).resolve(), 420, item["case_id"])
                 for item in group]
        columns, gap = 3, 6
        rows_count = (len(tiles) + 2) // 3
        sheet = sheets.Image.new("L", (columns * 420 + 4 * gap, rows_count * 454 + (rows_count + 1) * gap), 6)
        for position, tile in enumerate(tiles):
            row, column = divmod(position, columns)
            sheet.paste(tile, (gap + column * (420 + gap), gap + row * (420 + 34 + gap)))
        path = OUT / f"audit_{start // 9 + 1:02d}.jpg"
        sheet.save(path, quality=90, optimize=True)
        rows.append({"sheet": path.as_posix(), "items": [
            {"case_id": item["case_id"], "caption_zh": item["caption_zh"]} for item in group]})
    (OUT / "audit.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"{item['case_id']}\t{item['caption_zh']}" for group in rows for item in group["items"]]
    (OUT / "audit_captions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"sheets": len(rows), "items": len(picked)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
