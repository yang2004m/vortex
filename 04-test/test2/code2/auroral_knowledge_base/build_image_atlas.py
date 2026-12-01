import csv
import json
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT.parent / "vortex_samples"
STATUS = {
    "winding": "可辨旋绕",
    "candidate": "疑似回卷",
    "fold_like": "折叠或波折样",
    "insufficient": "图像证据不足",
}


def load_annotations():
    annotations = {}
    for path in SAMPLES.glob("*/annotation.json"):
        sample = json.loads(path.read_text(encoding="utf-8"))
        name = sample["source_filename"]
        if name in annotations:
            raise ValueError(f"Duplicate annotation filename: {name}")
        annotations[name] = (path.parent, sample)
    return annotations


def load_evidence():
    knowledge = {
        card["card_id"]: card
        for line in (ROOT / "cards.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for card in [json.loads(line)]
    }
    annotations = load_annotations()
    records = []
    seen = set()
    with (ROOT / "image_observations.tsv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = f"c_N{row['timestamp']}.jpg"
            if name in seen or row["status"] not in STATUS:
                raise ValueError(f"Invalid or duplicate evidence: {name}")
            seen.add(name)
            folder, sample = annotations[name]
            region, = sample["regions"]
            original = folder / sample["original_path"]
            crop = folder / region["crop_path"]
            if not original.is_file() or not crop.is_file():
                raise FileNotFoundError(f"Missing original or crop: {name}")
            citations = []
            for card_id in row["cards"].split(","):
                card = knowledge[card_id]
                citations.append({key: card[key] for key in ("card_id", "doi", "locator", "scope")})
            records.append({
                "image_id": sample["image_id"],
                "review_id": row["id"],
                "source_filename": name,
                "source_sha256": sample["source_sha256"],
                "bbox_xyxy_px": region["bbox_xyxy_px"],
                "original_path": "../" + original.relative_to(ROOT.parent).as_posix(),
                "crop_path": "../" + crop.relative_to(ROOT.parent).as_posix(),
                "review_status": row["status"],
                "reference_positive_candidate": row["status"] == "winding",
                "review_type": "single_frame_visual_assessment_not_expert_ground_truth",
                "observation_zh": row["observation"],
                "limitation_zh": row["limitation"],
                "literature_links": citations,
            })
    if not records or len({record["review_id"] for record in records}) != len(records):
        raise ValueError("Expected a nonempty set of unique review IDs.")
    if seen != set(annotations):
        raise ValueError(f"Unreviewed annotated images: {sorted(set(annotations) - seen)}")
    return records


def href(path):
    return escape(quote(path, safe="/:"), quote=True)


def render_record(record):
    sources = " · ".join(
        f'<a href="{href("https://doi.org/" + item["doi"])}" target="_blank" '
        f'rel="noopener" title="{escape(item["locator"])}">{escape(item["card_id"])}</a>'
        f' <span class="locator">{escape(item["locator"])}</span>'
        for item in record["literature_links"]
    )
    crop = href(record["crop_path"])
    original = href(record["original_path"])
    state = record["review_status"]
    title = escape(record["source_filename"])
    return f"""
<article data-state="{state}">
  <a class="photo" href="{crop}" target="_blank" rel="noopener">
    <img src="{crop}" alt="{title} 的标注裁剪" loading="lazy">
  </a>
  <div class="copy">
    <span class="state">{STATUS[state]}</span>
    <h2>{escape(record["review_id"])} · {title}</h2>
    <p><b>可见证据：</b>{escape(record["observation_zh"])}</p>
    <p><b>保留判断：</b>{escape(record["limitation_zh"])}</p>
    <p class="refs"><b>文献对照：</b>{sources}</p>
    <a href="{original}" target="_blank" rel="noopener">看原图</a> ·
    <a href="{crop}" target="_blank" rel="noopener">看无框线裁剪</a>
  </div>
</article>"""


def render_atlas(records):
    counts = Counter(record["review_status"] for record in records)
    options = "".join(
        f'<option value="{key}">{label}（{counts[key]}）</option>'
        for key, label in STATUS.items()
    )
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>极光涡旋 · 逐图证据图鉴</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#111720;color:#f0f3f6;font:16px/1.65 system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:28px clamp(14px,4vw,50px)}
header{border-bottom:1px solid #334556;margin-bottom:22px;padding-bottom:15px}
h1{font-size:clamp(24px,4vw,37px);margin:0}
h2{font-size:16px;margin:6px 0;overflow-wrap:anywhere}
p{margin:7px 0}a{color:#a6dbfd}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:15px}
input,select{font:inherit;color:inherit;background:#232f3f;border:1px solid #6c8190;border-radius:5px;padding:5px 10px}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,350px),1fr));gap:16px}
article{background:#1c2633;border:1px solid #394755;border-radius:8px;overflow:hidden}
article[hidden]{display:none}.copy{padding:13px}
.photo{display:grid;place-items:center;height:158px;background:#10151c}
.photo img{display:block;max-width:100%;max-height:148px;width:auto;height:148px;object-fit:contain}
.state{font-size:13px;border:1px solid currentColor;border-radius:4px;padding:2px 6px;color:#ffdfac}
[data-state=winding] .state{color:#9debbf}
[data-state=fold_like] .state{color:#ffbfb4}
[data-state=insufficient] .state{color:#b8c8db}
.refs{font-size:13px}.locator{color:#bec9d4}
</style>
</head>
<body><main>
<header>
<h1>极光涡旋 · 逐图证据图鉴</h1>
<p>阅读原图与原标注裁剪，不改动任何标注。状态是可见形态的预审，不是专家真值；只有“可辨旋绕”作为检索正例候选。</p>
<div class="toolbar">
<label for="kind">按判断筛选</label><select id="kind"><option value="">全部</option>""" + options + """</select>
<label for="query">搜索</label><input type="search" id="query" placeholder="编号、文件名、亮脊、卡号…">
<span id="count" aria-live="polite">""" + str(len(records)) + """ 张</span>
</div>
</header>
<section id="grid">""" + "".join(render_record(record) for record in records) + """</section>
</main>
<script>
const filter = document.querySelector('#kind');
const query = document.querySelector('#query');
const cards = [...document.querySelectorAll('article')];
const count = document.querySelector('#count');
function update() {
  const term = query.value.trim().toLowerCase();
  let shown = 0;
  for (const card of cards) {
    const match = (!filter.value || card.dataset.state === filter.value)
      && card.textContent.toLowerCase().includes(term);
    card.hidden = !match;
    shown += Number(match);
  }
  count.textContent = shown + ' / ' + cards.length + ' 张';
}
filter.addEventListener('change', update);
query.addEventListener('input', update);
update();
</script>
</body></html>
"""


def main():
    records = load_evidence()
    data = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    (ROOT / "image_evidence.jsonl").write_text(data, encoding="utf-8")
    (ROOT / "image_atlas.html").write_text(render_atlas(records), encoding="utf-8")
    for state, count in Counter(record["review_status"] for record in records).items():
        print(f"{state}: {count}")


if __name__ == "__main__":
    main()
