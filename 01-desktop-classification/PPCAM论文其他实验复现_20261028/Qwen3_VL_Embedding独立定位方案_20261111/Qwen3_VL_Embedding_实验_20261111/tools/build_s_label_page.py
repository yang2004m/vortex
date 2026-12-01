# -*- coding: utf-8 -*-
"""生成 S 形标注页：150 张真实图的人工框区域，键盘快速标注 S / 非S / 不确定。

判据（用户确定）：必须在一次行进中反向两次，形成 S 或 Z；单弯、单钩不算。
输出：review/s_label.html（自包含，图片内嵌）+ s_label_items.json
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(r"C:\Users\DeepLearningGroup\Desktop\classification\真实图片与人工框_150张_20261111")
OUT = Path(__file__).resolve().parents[1] / "review"
TILE = 190
Q = 82


def uri(img: Image.Image) -> str:
    im = img.copy()
    im.thumbnail((TILE, TILE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=Q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    data = json.loads((ROOT / "annotations.json").read_text(encoding="utf-8"))
    items = data["images"]
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, rec in enumerate(items):
        img = Image.open(ROOT / rec["image"]).convert("RGB")
        x1, y1, x2, y2 = (float(v) for v in rec["box_xyxy"])
        crop = img.crop((int(x1), int(y1), int(x2), int(y2)))
        rows.append(
            {
                "index": i,
                "image_id": rec["image_id"],
                "batch": rec["batch"],
                "box": [round(v, 1) for v in rec["box_xyxy"]],
                "crop_uri": uri(crop),
            }
        )

    cards = "\n".join(
        f"""<div class="item" id="it{i}">
  <img src="{r['crop_uri']}" alt="crop">
  <div class="meta"><b>#{i+1:03d}</b> {html.escape(r['image_id'])}</div>
  <div class="btns">
    <button class="b1" data-i="{i}" data-v="s">1 · S/Z</button>
    <button class="b2" data-i="{i}" data-v="not_s">2 · 非S</button>
    <button class="b3" data-i="{i}" data-v="unsure">3 · 不确定</button>
  </div>
</div>"""
        for i, r in enumerate(rows)
    )

    page = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>S 形标注（150）</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1f2933}}
 header{{position:sticky;top:0;background:#16324f;color:#fff;padding:10px 18px;z-index:9}}
 header h1{{margin:0;font-size:17px}}
 header p{{margin:6px 0 0;font-size:12.5px;line-height:1.55;opacity:.95}}
 .bar{{margin-top:6px;font-size:13px}}
 .bar b{{color:#ffd166}}
 button.export{{margin-left:10px;padding:5px 12px;border:0;border-radius:4px;background:#ffd166;color:#16324f;font-weight:600;cursor:pointer}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px;padding:12px 16px}}
 .item{{background:#fff;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.12);padding:8px;text-align:center}}
 .item img{{width:100%;max-width:200px;height:200px;object-fit:contain;background:#111;border-radius:4px}}
 .meta{{font-size:11px;color:#5b7a99;margin:4px 0}}
 .btns button{{font-size:12px;margin:1px;padding:3px 7px;border:1px solid #cbd5e1;border-radius:4px;background:#fff;cursor:pointer}}
 .b1.on{{background:#d9f2d9;border-color:#4a7c59}}
 .b2.on{{background:#fde2e1;border-color:#b03a2e}}
 .b3.on{{background:#fff2cc;border-color:#b4762a}}
 .item.done{{outline:3px solid #4a7c59}}
</style></head><body>
<header>
  <h1>S 形标注：150 张真实图的人工框区域</h1>
  <p><b>判据</b>：必须在一次行进中<b>反向两次</b>，形成 S 或 Z 形，才算 S。<b>单次弯曲、单钩、扇形、弥散团都不算。</b>
     快捷键：<b>1</b>=S/Z，<b>2</b>=非S，<b>3</b>=不确定；选完自动跳到下一张。已标 <b id="cnt">0</b>/150
     <button class="export" onclick="exportJSON()">导出 JSON</button></p>
</header>
<div class="grid">{cards}</div>
<script>
const N = {len(rows)};
const state = new Array(N).fill(null);
function paint(i){{
  const it = document.getElementById('it'+i);
  it.classList.toggle('done', !!state[i]);
  it.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.v === state[i]));
}}
function set(i, v){{
  if(i<0||i>=N) return;
  state[i]=v; paint(i);
  document.getElementById('cnt').textContent = state.filter(Boolean).length;
  const next = state.findIndex(x => !x);
  if(next>=0) document.getElementById('it'+next).scrollIntoView({{block:'center', behavior:'smooth'}});
}}
document.querySelectorAll('.btns button').forEach(b => {{
  b.addEventListener('click', () => set(+b.dataset.i, b.dataset.v));
}});
document.addEventListener('keydown', e => {{
  if(!['1','2','3'].includes(e.key)) return;
  const v = e.key==='1' ? 's' : e.key==='2' ? 'not_s' : 'unsure';
  const i = state.findIndex(x => !x);
  if(i>=0) set(i, v);
}});
function exportJSON(){{
  const items = {json.dumps([{k: r[k] for k in ("index","image_id","batch","box")} for r in rows], ensure_ascii=False)};
  const out = {{exported_at:new Date().toISOString(), criterion:"reverse twice in one traverse (S/Z)",
                items: items.map((it,i)=>({{...it, s_label: state[i]}}))}};
  const blob = new Blob([JSON.stringify(out,null,2)], {{type:'application/json'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='s_labels.json'; a.click();
}}
</script></body></html>"""

    (OUT / "s_label.html").write_text(page, encoding="utf-8")
    (OUT / "s_label_items.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    size = (OUT / "s_label.html").stat().st_size
    print(f"wrote s_label.html  items={len(rows)}  {size / 1024 / 1024:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
