# -*- coding: utf-8 -*-
"""生成步骤2 的人工审查页：48 张「区域—描述」配对。

选取：validation 分，每类按 group_id 排序取前 2 个几何组，亮暗两版都取 → 12×2×2 = 48。
每个条目同时给出：原图（画真值框）、实际编码所用裁剪、类别中英文名、全部 8 条描述。
页面上可标记「符合 / 描述不符 / 类别不确定」，并可导出 JSON 供后续换算。

输出：review/pair_review.html + review/assets/*.png
"""

from __future__ import annotations

import base64
import html
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(
    r"C:\Users\DeepLearningGroup\Desktop\classification\PPCAM论文其他实验复现_20261028"
    r"\Qwen_PSAM_多模态形态定位_20261107\review\区域文本真实形态12类_20261107\dataset"
)
OUT = ROOT / "review"
ASSETS = OUT / "assets"
GROUPS_PER_CLASS = 2
THUMB = 300
JPEG_Q = 88


def data_uri(img: Image.Image, max_side: int = THUMB) -> str:
    """转成自包含的 data URI，避免查看器无法读取相对路径的 assets/。"""
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_Q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def select() -> list[dict]:
    rows = [json.loads(l) for l in (DATA / "regions.jsonl").open(encoding="utf-8")]
    by_class: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("split") == "validation":
            by_class[r["category_id"]][r["group_id"]].append(r)
    out = []
    for cid in sorted(by_class):
        for gid in sorted(by_class[cid])[:GROUPS_PER_CLASS]:
            out.extend(sorted(by_class[cid][gid], key=lambda r: r["id"]))
    return out


def main() -> int:
    import sys

    sys.path.insert(0, str(ROOT))
    from src.textbank import load_text_bank, load_zh_translations, validate_zh_alignment

    bank = load_text_bank(ROOT / "bank" / "text_bank.json")
    zh = load_zh_translations(ROOT / "bank" / "text_bank_zh.json")
    validate_zh_alignment(bank, zh)
    gmap = {g.semantic_group_id: g for g in bank.groups}
    pairs = {
        "main": "main",
        "heldout_paraphrase": "paraphrase",
        "attribute_variation": "attribute",
    }

    ASSETS.mkdir(parents=True, exist_ok=True)
    samples = select()
    items = []

    for r in samples:
        img_path = DATA / r["image"]
        img = Image.open(img_path).convert("RGB")
        box = tuple(int(v) for v in r["regions"][0]["bbox_xyxy_original"])
        stem = r["id"]

        drawn = img.copy()
        ImageDraw.Draw(drawn).rectangle(box, outline=(255, 60, 60), width=4)
        crop_img = img.crop(box)
        orig_name = f"{stem}_orig.png"
        crop_name = f"{stem}_crop.png"
        drawn.save(ASSETS / orig_name)
        crop_img.save(ASSETS / crop_name)

        g = gmap[r["category_id"]]
        zh_g = zh.groups[r["category_id"]]

        def paired(zh_purpose: str):
            en_items = g.texts(pairs[zh_purpose])
            zh_items = zh_g[zh_purpose]
            return [[en, z] for en, z in zip(en_items, zh_items)]

        items.append(
            {
                "image_id": stem,
                "group": r["group_id"],
                "category": r["category_id"],
                "name_zh": g.name_zh,
                "brightness": r["brightness"],
                "box": list(box),
                "size": [img.size[0], img.size[1]],
                "orig": f"assets/{orig_name}",
                "crop": f"assets/{crop_name}",
                "orig_uri": data_uri(drawn),
                "crop_uri": data_uri(crop_img),
                "definition_zh": g.definition_zh,
                "main": paired("main"),
                "paraphrase": paired("heldout_paraphrase"),
                "attribute": paired("attribute_variation"),
                "compatible": list(g.compatible_groups),
            }
        )

    focus = [
        "<b>fold</b>：裁剪里是 S/Z 形折返，还是发夹式沿原路返回？（当前文本定义为 S/Z）",
        "<b>multiple_spiral</b>：单个裁剪里是否真的有<b>多个</b>独立中心？",
        "<b>dark_gap_cavity</b>：是闭合环围住暗腔，还是带体被切断成间隙？（当前文本定义为闭合腔）",
        "<b>spiral</b>：是否真的绕中心闭合接近一圈，还是文本写得太严格？",
    ]

    def render_lines(items_):
        return "".join(
            f"<li><div class='en'>{html.escape(en)}</div>"
            f"<div class='zh'>{html.escape(z)}</div></li>"
            for en, z in items_
        )

    cards = []
    for i, it in enumerate(items):
        texts = (
            "<div class='block'><div class='lbl'>主描述 main（4 条，用于主评分）</div>"
            f"<ul>{render_lines(it['main'])}</ul></div>"
            "<div class='block'><div class='lbl'>同义留出 heldout_paraphrase（2 条，仅 Z3）</div>"
            f"<ul>{render_lines(it['paraphrase'])}</ul></div>"
            "<div class='block'><div class='lbl'>属性变体 attribute_variation（2 条，仅诊断）</div>"
            f"<ul>{render_lines(it['attribute'])}</ul></div>"
        )
        comp = "、".join(it["compatible"]) or "无"
        cards.append(
            f"""
<div class="card" id="c{i}">
  <div class="head">
    <span class="idx">#{i+1:02d}</span>
    <span class="cat">{html.escape(it['name_zh'])} <code>{html.escape(it['category'])}</code></span>
    <span class="meta">{html.escape(it['image_id'])} · {html.escape(it['group'])} · {html.escape(it['brightness'])} · box={it['box']} · {it['size'][0]}×{it['size'][1]}</span>
  </div>
  <div class="body">
    <div class="imgs">
      <figure><img src="{it['orig_uri']}" alt="original"><figcaption>原图（红框＝真值区域）</figcaption></figure>
      <figure><img src="{it['crop_uri']}" alt="crop"><figcaption>实际编码裁剪</figcaption></figure>
    </div>
    <div class="txt">
      <div class="def">类别定义：{html.escape(it['definition_zh'])}<br>兼容组：{html.escape(comp)}</div>
      {texts}
      <div class="verdict">
        <label><input type="radio" name="v_{i}" value="ok"> 符合</label>
        <label><input type="radio" name="v_{i}" value="mismatch"> 描述不符</label>
        <label><input type="radio" name="v_{i}" value="unsure"> 类别不确定</label>
        <input class="note" type="text" name="n_{i}" placeholder="备注（可选）">
      </div>
    </div>
  </div>
</div>"""
        )

    page = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>区域—描述配对审查（48 项）</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1f2933}}
 header{{position:sticky;top:0;background:#16324f;color:#fff;padding:12px 20px;z-index:9}}
 header h1{{margin:0 0 6px;font-size:18px}}
 header ol{{margin:4px 0 0 18px;padding:0;font-size:12px;line-height:1.6;opacity:.92}}
 .bar{{margin-top:8px;font-size:13px}}
 .bar b{{color:#ffd166}}
 button{{margin-left:8px;padding:5px 12px;border:0;border-radius:4px;background:#ffd166;color:#16324f;font-weight:600;cursor:pointer}}
 .card{{background:#fff;margin:14px 20px;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.12);overflow:hidden}}
 .head{{display:flex;gap:14px;align-items:baseline;padding:8px 14px;background:#eef2f7;font-size:13px}}
 .idx{{font-weight:700;color:#3b6ea5}}
 .cat{{font-weight:600}}
 .meta{{margin-left:auto;color:#5b7a99;font-size:12px}}
 .body{{display:grid;grid-template-columns:520px 1fr;gap:14px;padding:12px 14px}}
 .imgs{{display:flex;gap:10px}}
 figure{{margin:0;text-align:center}}
 figure img{{width:240px;height:240px;object-fit:contain;background:#111;border-radius:4px}}
 figcaption{{font-size:11px;color:#5b7a99;margin-top:3px}}
 .lbl{{font-size:11px;color:#b4762a;font-weight:600;margin-top:6px}}
 .def{{font-size:12px;color:#4b5563;background:#fffaf0;border-left:3px solid #b4762a;padding:6px 8px}}
 ul{{margin:4px 0 0;padding-left:18px;font-size:12.5px;line-height:1.5}}
 li{{margin-bottom:5px}}
 li .en{{color:#1f2933}}
 li .zh{{color:#7a4a12;font-size:12.5px;margin-top:1px}}
 .block{{margin-top:8px}}
 .verdict{{margin-top:10px;font-size:13px}}
 .verdict label{{margin-right:14px;cursor:pointer}}
 .note{{width:100%;margin-top:6px;padding:5px 8px;border:1px solid #cbd5e1;border-radius:4px}}
</style></head>
<body>
<header>
  <h1>区域—描述配对审查（48 项：12 类 × 2 几何组 × 亮暗）</h1>
  <ol>{''.join(f'<li>{f}</li>' for f in focus)}</ol>
  <div class="bar">已标注 <b id="cnt">0</b> / {len(items)}　
    <button onclick="exportJSON()">导出 JSON</button>
    <button onclick="window.scrollTo(0,0)">回到顶部</button></div>
</header>
{''.join(cards)}
<script>
const TOTAL = {len(items)};
function update(){{
  let n=0;
  for(let i=0;i<TOTAL;i++){{ if(document.querySelector(`input[name="v_${{i}}"]:checked`)) n++; }}
  document.getElementById('cnt').textContent = n;
}}
document.addEventListener('change', update);
function exportJSON(){{
  const out = {{ exported_at: new Date().toISOString(), total: TOTAL, items: [] }};
  for(let i=0;i<TOTAL;i++){{
    const v = document.querySelector(`input[name="v_${{i}}"]:checked`);
    const note = document.querySelector(`input[name="n_${{i}}"]`);
    const card = document.getElementById('c'+i);
    out.items.push({{
      index: i,
      image_id: card.querySelector('.meta').textContent.split(' · ')[0],
      category: card.querySelector('.cat code').textContent,
      verdict: v ? v.value : null,
      note: note ? note.value : ''
    }});
  }}
  const blob = new Blob([JSON.stringify(out,null,2)], {{type:'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'verdicts.json';
  a.click();
}}
update();
</script>
</body></html>"""

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pair_review.html").write_text(page, encoding="utf-8")
    (OUT / "pair_review_items.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {OUT / 'pair_review.html'}  items={len(items)}  assets={len(list(ASSETS.glob('*.png')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
