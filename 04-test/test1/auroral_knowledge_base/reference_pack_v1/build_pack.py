"""Export curated development references and assemble auditable Qwen inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SEED = HERE.parent / "train1_image_kb"
DATA = WORKSPACE / "Aurora-tscam调整后"
FIRST_PASS = ("T02", "R248", "T09")
CORE_SUBTYPES = {"T01": "compact_inward_ridge", "T02": "compact_bright_winding",
                 "T03": "elongated_horizontal_winding", "T09": "open_hairpin",
                 "T10": "repeated_fold", "T14": "field_edge_truncation",
                 "T15": "straight_line_artifact"}
STATUS_NAMES = {
    "strong": "可辨旋绕",
    "candidate": "疑似回卷",
    "contrast": "易混折返或邻弧",
    "insufficient": "像素证据不足",
    "artifact": "局部背景干扰",
}
RULES = [
    "These are grayscale all-sky auroral observations. Search for a local segment of a longer luminous arc, not the full parent arc or the circular field of view.",
    "Prefer a traceable luminous ridge turning inward around one local region. It may be elongated and need not form a closed circular ring. Do not require a particular handedness.",
    "One hairpin turn, successive S/Z bends, two nearby parallel ridges, and a dark gap alone are insufficient. Trace the ridge in context and do not invent missing connections.",
    "Do not interpret mask borders, straight streaks, glare, or unresolved bright patches as winding. A single frame cannot establish actual plasma motion or physical cause.",
]


def timestamp_key(filename):
    date_text = Path(filename).stem.split("N", 1)[1]
    datetime.strptime(date_text, "%Y%m%dG%H%M%S")
    return date_text


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def padded(box, size):
    left, top, right, bottom = box
    pad = round(0.65 * max(right - left, bottom - top))
    return [max(0, left - pad), max(0, top - pad), min(size[0], right + pad), min(size[1], bottom + pad)]


def export(row, val_keys):
    source = DATA / "train" / "1" / row["filename"]
    key = timestamp_key(source.name)
    target = HERE / "cases" / row["id"]
    target.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        frame = opened.copy()
    tight = [int(value) for value in row["bbox_xyxy_px"].split(",")]
    left, top, right, bottom = tight
    if not (0 <= left < right <= frame.width and 0 <= top < bottom <= frame.height):
        raise ValueError(f"Out-of-bounds crop in {row['id']}: {tight}")
    wide = padded(tight, frame.size)
    copyfile(source, target / "original.jpg")
    frame.crop(tight).save(target / "tight.png")
    frame.crop(wide).save(target / "context.png")
    review = frame.convert("RGB")
    draw = ImageDraw.Draw(review)
    for box, color in ((wide, "#68cded"), (tight, "#ffae62")):
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=color, width=2)
    review.save(target / "boxed.png")
    card = {
        **{field: row[field] for field in ("id", "filename", "grade", "subtype", "evidence",
                                          "counterevidence", "context_rule")},
        "review_index": int(row["review_index"]),
        "timestamp_key": key,
        "date_from_filename": key[:8],
        "event_id": None,
        "split": "train/1",
        "overlap_val_timestamp_by_filename": key in val_keys,
        "review_status": "visual_development_review_not_expert_ground_truth",
        "positive_reference_candidate": row["grade"] == "strong",
        "confirmed_negative": False,
        "source_relative_to_workspace": source.relative_to(WORKSPACE).as_posix(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "coordinate_system": "original_xyxy_half_open",
        "tight_xyxy_px": tight,
        "context_xyxy_px": wide,
        "original_size": list(frame.size),
        "files": {kind: (target / name).relative_to(HERE).as_posix() for kind, name in (
            ("original", "original.jpg"), ("boxed", "boxed.png"), ("tight", "tight.png"),
            ("context", "context.png"), ("evidence", "evidence.md"), ("metadata", "card.json")
        )},
    }
    write_json(target / "card.json", card)
    markdown = (
        f"# {row['id']} · {row['filename']}\n\n"
        f"**判读：{STATUS_NAMES[row['grade']]}**。这是开发集单帧目视复核，不是物理或专家真值。\n\n"
        f"![整图标框](boxed.png)\n\n![宽视图](context.png)\n\n![紧裁剪](tight.png)\n\n"
        f"- 可见证据：{row['evidence']}\n- 保留判断：{row['counterevidence']}\n"
        f"- 怎么用宽图：{row['context_rule']}\n- 紧框 `{tight}`；宽框 `{wide}`。\n"
    )
    (target / "evidence.md").write_text(markdown, encoding="utf-8")
    return card


def render(cards, counts):
    opts = "".join(f'<option value="{key}">{value}（{counts[key]}）</option>'
                   for key, value in STATUS_NAMES.items())
    pieces = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>面向 Qwen 的极光图像参考包</title>
<style>
:root{{color-scheme:dark}}body{{margin:28px auto;padding:0 15px;max-width:1350px;
background:#151d27;color:#eeeff5;font:16px/1.6 system-ui,sans-serif}}
a{{color:#a5d9fd}}h2{{font-size:18px;overflow-wrap:anywhere}}
article{{background:#212d3a;padding:16px;margin:16px 0;border-radius:9px}}
span.status{{color:#ffce97}}[data-grade=strong] .status{{color:#a8eecc}}
.strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}}
figure{{margin:0;background:#141b23;padding:8px}}figure img{{width:100%;height:188px;object-fit:contain}}
figcaption{{font-size:13px}}select,input{{font:inherit;padding:4px 8px}}.tools{{display:flex;gap:10px;flex-wrap:wrap}}
</style><main>
<h1>极光实图参考包 · {len(cards)} 组</h1>
<p>只用 train/1。橙框是紧裁剪，蓝框是宽裁剪。“可辨旋绕”是目视参考候选，其余不是整帧负例。</p>
<p><a href="README.md">用法与局限</a> · <a href="startup_brief.md">第一次输入参考包</a></p>
<div class="tools"><label>筛选 <select id="grade"><option value="">全部</option>{opts}</select></label>
<label>查找 <input type="search" id="query" placeholder="编号、文件名或形态"></label>
<span id="count" aria-live="polite">{len(cards)} 组</span></div>
"""]
    for card in cards:
        files = card["files"]
        figures = "".join(f'<figure><a href="{files[kind]}"><img loading="lazy" '
                          f'src="{files[kind]}" alt="{label}"></a><figcaption>{label}</figcaption></figure>'
                          for kind, label in (("boxed", "整图定位"), ("context", "主弧上下文"),
                                              ("tight", "紧裁剪")))
        paired = " · val/1 有同时间戳版本" if card["overlap_val_timestamp_by_filename"] else ""
        pieces.append(
            f'<article id="{card["id"]}" data-grade="{card["grade"]}">'
            f'<h2>{card["id"]} · {escape(card["filename"])} · '
            f'<span class="status">{STATUS_NAMES[card["grade"]]}</span></h2>'
            f'<div class="strip">{figures}</div>'
            f'<p><b>像素证据：</b>{escape(card["evidence"])}</p>'
            f'<p><b>判断边界：</b>{escape(card["counterevidence"])}</p>'
            f'<p><b>看宽图时：</b>{escape(card["context_rule"])}</p>'
            f'<p>紧框 {card["tight_xyxy_px"]}{paired} · <a href="{files["original"]}">原图</a></p></article>'
        )
    pieces.append("""</main><script>
const grade=document.querySelector('#grade'), query=document.querySelector('#query');
const cards=[...document.querySelectorAll('article')], count=document.querySelector('#count');
function refresh(){
  const term=query.value.trim().toLowerCase(), selected=grade.value;
  let shown=0;
  for(const caseCard of cards){
    caseCard.hidden=Boolean((selected && caseCard.dataset.grade!==selected)
      || (term && !caseCard.textContent.toLowerCase().includes(term)));
    shown+=Number(!caseCard.hidden);
  }
  count.textContent=shown+' / '+cards.length+' 组';
}
grade.addEventListener('change',refresh);
query.addEventListener('input',refresh);
</script></html>""")
    return "\n".join(pieces)


def build():
    names = (HERE / "review_names.txt").read_text(encoding="utf-8").splitlines()
    original_rows = read_tsv(SEED / "image_cards_source.tsv")
    rows = [{**row, "review_index": row["sheet"], "bbox_xyxy_px": row["bbox"],
             "subtype": CORE_SUBTYPES.get(row["id"], f"seed_{row['grade']}")} for row in original_rows]
    for addition in read_tsv(HERE / "additions.tsv"):
        number = int(addition["review_index"])
        rows.append({**addition, "id": f"R{number:03}", "filename": names[number - 1]})
    for row in rows:
        if names[int(row["review_index"]) - 1] != row["filename"]:
            raise ValueError(f"Wrong review index: {row['id']}")
    if len({timestamp_key(row["filename"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate timestamp in curated cases")
    val = {timestamp_key(p.name) for p in (DATA / "val" / "1").glob("*.jpg")}
    cards = [export(row, val) for row in rows]
    counts = Counter(card["grade"] for card in cards)
    (HERE / "image_cards.jsonl").write_text(
        "".join(json.dumps(card, ensure_ascii=False) + "\n" for card in cards), encoding="utf-8"
    )
    (HERE / "index.html").write_text(render(cards, counts), encoding="utf-8")
    indexed = {card["id"]: card for card in cards}
    selected = [indexed[card_id] for card_id in FIRST_PASS]
    write_json(HERE / "startup_pack.json", {
        "selection": "fixed development examples, not embedding retrieval",
        "case_roles": dict(zip(FIRST_PASS, ("compact_winding", "elongated_winding", "fold_comparison"))),
        "rules_en": RULES,
        "files": [{"id": card["id"], **{kind: card["files"][kind] for kind in ("tight", "context")}}
                  for card in selected],
        "known_overlap": "Timestamp checks use filenames. Event identity remains unverified.",
    })
    summary = {"reviewed_previews": len(names), "curated_cases": len(cards), "new_cases": len(cards) - len(original_rows),
               "case_files": len(cards) * 6, "grades": dict(counts),
               "date_from_filename_count": len({card["date_from_filename"] for card in cards}),
               "val_timestamp_overlap": sum(card["overlap_val_timestamp_by_filename"] for card in cards)}
    write_json(HERE / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def safe_examples(cards, chosen, query_timestamp, excluded_dates):
    index = {card["id"]: card for card in cards}
    return [index[card_id] for card_id in chosen
            if index[card_id]["timestamp_key"] != query_timestamp
            and index[card_id]["date_from_filename"] not in excluded_dates]


def prepare_input(query, variant, excluded_dates):
    query_timestamp = timestamp_key(query.name)
    cards = [json.loads(line) for line in (HERE / "image_cards.jsonl").read_text(encoding="utf-8").splitlines() if line]
    examples = safe_examples(cards, FIRST_PASS, query_timestamp, excluded_dates) if variant in {"text", "visual"} else []
    if variant in {"text", "visual"} and (sum(card["grade"] == "strong" for card in examples) != 2
                                         or sum(card["grade"] == "contrast" for card in examples) != 1):
        raise ValueError("A fixed reference is excluded for this query; change query or freeze a different reference set.")
    parts = [{"type": "text", "text": "References are examples, not evidence for the target frame."}]
    for rule in RULES if variant != "none" else ():
        parts.append({"type": "text", "text": rule})
    for card in examples:
        parts.append({"type": "text", "text":
                      f"Reference {card['id']}: {STATUS_NAMES[card['grade']]}. "
                      f"可见：{card['evidence']} 判断边界：{card['counterevidence']} 上下文：{card['context_rule']}"})
        for view in ("tight", "context"):
            parts.append({"type": "text", "text": f"Reference {card['id']}, {view} view."})
            if variant == "visual":
                parts.append({"type": "image", "image": (HERE / card["files"][view]).as_uri()})
    parts.extend([
        {"type": "text", "text": "TARGET FRAME (not a reference):"},
        {"type": "image", "image": query.as_uri()},
        {"type": "text", "text": "Return JSON with status, target_phrase and visible_cue. "
         "target_phrase is one affirmative English noun phrase, 3–12 words, for a localized candidate. "
         "Do not claim the target contains a vortex if the figure is unclear. Use uncertain when needed."},
    ])
    return {"variant": variant, "reference_ids": [card["id"] for card in examples],
            "query_timestamp_from_filename": query_timestamp, "excluded_dates": sorted(excluded_dates),
            "image_count": sum(part["type"] == "image" for part in parts),
            "messages": [{"role": "user", "content": parts}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--variant", choices=("none", "rules", "text", "visual"), default="visual")
    parser.add_argument("--exclude-date", action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.query is None:
        build()
        return
    if args.out is None or not args.query.is_file():
        parser.error("--query requires an existing image and --out")
    try:
        date = timestamp_key(args.query.name)[:8]
        result = prepare_input(args.query.resolve(), args.variant, {date, *args.exclude_date})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, result)
    except (ValueError, IndexError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
