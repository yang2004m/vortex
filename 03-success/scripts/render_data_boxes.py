"""Audit existing D8 predictions and render clean overlays without heatmaps."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA, PRED, OUT = ROOT / "data", ROOT / "data_inference", ROOT / "data_boxes_d8"
EXT = {".jpg", ".jpeg", ".png", ".bmp"}
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
SMALL = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)


def render(source):
    rel = source.relative_to(DATA)
    record = PRED / rel.with_suffix(".json")
    if not record.exists():
        return {"image": str(rel), "error": "missing_prediction"}
    try:
        r = json.loads(record.read_text(encoding="utf-8"))
        if Path(r["image"]).as_posix() != rel.as_posix():
            raise ValueError("prediction path mismatch")
        with Image.open(source) as original:
            image = original.convert("RGB")
        if image.size != (r["width"], r["height"]):
            raise ValueError("image dimensions changed")
        draw = ImageDraw.Draw(image)
        for rank, candidate in reversed(list(enumerate(r["top5"], 1))):
            box = list(map(float, candidate["box"]))
            if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
                raise ValueError("invalid coordinates")
            color = "#ff4141" if rank == 1 else "#ffd84d"
            draw.rectangle(box, outline=color, width=3 if rank == 1 else 1)
            label = f"#{rank} s={candidate['score']:.3f}"
            x, y = int(box[0]), max(0, int(box[1]) - 17)
            bounds = draw.textbbox((x + 2, y), label, font=SMALL)
            draw.rectangle((x, y, bounds[2] + 2, bounds[3] + 1), fill="#111111")
            draw.text((x + 2, y), label, font=SMALL, fill=color)
        target = OUT / "images" / rel.parent / (rel.name + ".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, quality=91)
        return {"image": rel.as_posix(), "output": target.relative_to(OUT).as_posix(),
                "width": image.width, "height": image.height, "top5": r["top5"]}
    except Exception as error:
        return {"image": rel.as_posix(), "error": str(error)}


def preview(records):
    # Fixed, filename-based examples; no selection based on prediction quality.
    groups = defaultdict(list)
    for record in records:
        groups[record["image"].split("/")[0]].append(record)
    selections = []
    for group, candidates in sorted(groups.items()):
        clean = [r for r in candidates if "/boxed/" not in r["image"]]
        clean = clean or candidates
        selections.append(clean[len(clean) // 2])
    cards = []
    for r in selections:
        original = Image.open(DATA / r["image"]).convert("RGB")
        top1 = original.copy()
        d = ImageDraw.Draw(top1)
        d.rectangle(r["top5"][0]["box"], outline="#ff4141", width=3)
        card = Image.new("RGB", (900, 496), "#15181d")
        for image, x in [(original, 8), (top1, 454)]:
            image.thumbnail((438, 438))
            card.paste(image, (x + (438 - image.width) // 2, 34 + (438 - image.height) // 2))
        d = ImageDraw.Draw(card)
        d.text((8, 4), "原图", font=FONT, fill="white")
        d.text((454, 4), "D8 第一候选（预测框，非人工真值）", font=FONT, fill="#ff7777")
        d.text((8, 474), r["image"][:102], font=SMALL, fill="#cccccc")
        cards.append(card)
    sheet = Image.new("RGB", (1800, ((len(cards) + 1) // 2) * 496), "#15181d")
    for i, card in enumerate(cards):
        sheet.paste(card, ((i % 2) * 900, (i // 2) * 496))
    sheet.save(OUT / "preview.jpg", quality=92)


def gallery(records):
    pages = []
    for start in range(0, len(records), 100):
        page = start // 100 + 1
        cards = []
        for r in records[start:start + 100]:
            path = quote(r["output"])
            cards.append(f'<a class="card" href="{path}"><img loading="lazy" src="{path}"><span>{html.escape(r["image"])}</span></a>')
        nav = f'<a href="index.html">目录</a> · 第 {page} 页'
        if start:
            nav += f' · <a href="page_{page-1:03}.html">上一页</a>'
        if start + 100 < len(records):
            nav += f' · <a href="page_{page+1:03}.html">下一页</a>'
        content = f'<h1>D8 预测框</h1><p>{nav}</p><p>红色 #1；黄色 #2–5。分数不是概率；未做可靠拒检，负图也可能有候选框。</p><main>{"".join(cards)}</main><p>{nav}</p>'
        (OUT / f"page_{page:03}.html").write_text(document(content), encoding="utf-8")
        pages.append(f'<a href="page_{page:03}.html">{start+1}–{min(start+100,len(records))}</a>')
    (OUT / "index.html").write_text(document(f'<h1>D8 预测框 · {len(records):,} 张</h1><p>使用已有 2B+D8 五折平均预测重新绘制；未新增模型推理。红框为第一候选，黄框为其余候选。结果用于定性查看。</p><a href="preview.jpg"><img style="max-width:100%" src="preview.jpg"></a><h2>逐图浏览</h2><nav>{" · ".join(pages)}</nav>'), encoding="utf-8")


def document(body):
    return '<!doctype html><html lang="zh"><meta charset="utf-8"><title>D8 图片预测框</title><style>body{background:#11151a;color:#eee;font:15px system-ui;margin:24px}a{color:#8bd5ff}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px}.card{display:block;background:#202630;padding:8px;text-decoration:none}.card img{width:100%;height:auto}.card span{display:block;overflow-wrap:anywhere;font-size:12px}nav{line-height:2}</style>' + body + '</html>'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in DATA.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    mapped = [str(p.relative_to(DATA).with_suffix(".json")) for p in files]
    collisions = [p for p, n in Counter(mapped).items() if n > 1]
    if collisions:
        raise ValueError(f"Ambiguous legacy prediction filenames: {collisions[:5]}")
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, result in enumerate(pool.map(render, files), 1):
            (errors if "error" in result else records).append(result)
            if i % 1000 == 0:
                print(f"RENDER {i}/{len(files)}", flush=True)
    (OUT / "predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    audit = {"n_source_images": len(files), "n_rendered": len(records), "errors": errors,
             "model": "Qwen3-VL-Embedding-2B + five-fold D8 score average",
             "new_model_inference": False, "reused_predictions": str(PRED),
             "counts": dict(Counter(r["image"].split("/")[0] for r in records))}
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if records:
        preview(records)
        gallery(records)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
