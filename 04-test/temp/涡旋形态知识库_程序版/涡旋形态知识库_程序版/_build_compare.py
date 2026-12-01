"""生成新旧说明对照页：同一张裁图并列 v3 模板句与 v4 逐图说明。"""
import base64
from base64 import b64encode
import json
import random
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V3 = ROOT / "图文数据集_v3_形状判读"
V4 = ROOT / "图文数据集_v4_逐图说明"
OUT = ROOT / "对比_旧模板_新逐图.html"


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def main():
    old = {row["case_id"]: row for row in load(V3 / "regions.jsonl")}
    new = load(V4 / "captions" / "captions.jsonl")
    random.Random(11).shuffle(new)
    picked = new[:24]

    cards = []
    for item in picked:
        row = old[item["case_id"]]
        raw = (V3 / row["crop"]).read_bytes()
        mime = "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg"
        cards.append({
            "case_id": item["case_id"],
            "kind": "涡旋人工框" if row["source_pool"] == "manual_vortex_roi" else "非涡旋裁图",
            "src": f"data:{mime};base64,{b64encode(raw).decode()}",
            "old": row["caption_zh"],
            "new": item["caption_zh"],
        })

    body = "\n".join(
        f"""<tr><td class="id">{c['case_id']}<br><span class="tag">{c['kind']}</span></td>
<td><img src="{c['src']}" alt="{c['case_id']}"></td>
<td class="old">{escape(c['old'])}</td>
<td class="new">{escape(c['new'])}</td></tr>""" for c in cards)

    html = f"""<!doctype html>
<meta charset="utf-8">
<title>旧模板说明与新逐图说明对照</title>
<style>
body{{background:#14161a;color:#e6e6e6;font:15px/1.75 "Microsoft YaHei",sans-serif;margin:24px}}
h1{{font-size:20px;font-weight:600;margin:0 0 6px}}
p.note{{color:#9aa0a6;margin:0 0 18px}}
table{{border-collapse:collapse;width:100%}}
th,td{{border-bottom:1px solid #2a2e35;padding:10px 12px;vertical-align:top;text-align:left}}
th{{color:#9aa0a6;font-weight:500;font-size:13px;position:sticky;top:0;background:#14161a}}
td.id{{font-family:Consolas,monospace;white-space:nowrap;color:#cfd8dc}}
.tag{{color:#7f8c8d;font-size:12px;font-family:"Microsoft YaHei"}}
img{{width:190px;image-rendering:pixelated;border:1px solid #2a2e35}}
.old{{color:#8b9299;width:29%}}
.new{{width:37%}}
</style>
<h1>旧模板说明 → 新逐图说明</h1>
<p class="note">随机 24 张；左为 v3 程序说明（5,255 条只有 40 种句式），右为 v4 逐图目视说明。</p>
<table><thead><tr><th>图号</th><th>裁图</th><th>v3 模板说明</th><th>v4 逐图说明</th></tr></thead>
<tbody>{body}</tbody></table>
"""
    OUT.write_text(html, encoding="utf-8")
    print(OUT, len(cards))


if __name__ == "__main__":
    main()
