import html
import json
from pathlib import Path

root = Path.cwd()
original = root / 'qwen_region_trace_20261118'
revised = root / 'qwen_region_observe_20261118'
before, after = [
    json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    for folder in (original, revised)
]
assert before['prompt'] != after['prompt']
assert all(before[key] == after[key] for key in ('model', 'quantization', 'do_sample', 'max_new_tokens'))
assert len(before['regions']) == len(after['regions']) == 10
blocks = []
for old, new in zip(before['regions'], after['regions'], strict=True):
    assert all(old[k] == new[k] for k in ('id', 'image_id', 'crop_xyxy', 'crop'))
    assert (original / old['crop']).read_bytes() == (revised / new['crop']).read_bytes()
    assert old['description'] and new['description']
    assert 0 < new['generated_tokens'] <= after['max_new_tokens']
    limit_note = '<small>达到输出长度上限</small>' if new['generated_tokens'] == after['max_new_tokens'] else ''
    group = '涡旋（人工框）' if new['id'].startswith('V') else '非涡旋对照（目视挑选）'
    blocks.append(
        f'<article><h2>{new["id"]} · {group}</h2>'
        f'<small>{new["image_id"]} · xyxy {new["crop_xyxy"]}</small>'
        f'<div class="entries"><img src="{new["crop"]}" alt="{new["id"]}">'
        f'<section><h3>逐段追踪提示词</h3><p>{html.escape(old["description"])}</p></section>'
        f'<section><h3>简短目视提示词</h3><p>{html.escape(new["description"])}</p>{limit_note}</section></div></article>'
    )
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen 亮带描述 · 两轮提示词对照</title>
<style>
body{margin:36px auto;padding:0 20px;max-width:1140px;font:16px/1.65 system-ui,sans-serif;color:#162535}
article{border-top:1px solid #ccd5db;padding:16px 0}
.entries{display:grid;grid-template-columns:146px repeat(2,minmax(0,1fr));gap:20px;align-items:start;margin-top:12px}
img{width:100%;height:146px;object-fit:contain;background:#181818}
p,h2,h3{margin:0} h2{font-size:18px} h3{font-size:15px} article p{white-space:pre-wrap}
details{margin:8px 0 14px} summary{cursor:pointer}
blockquote{margin:4px 0;padding:10px 16px;background:#eef3f6}
@media(max-width:680px){.entries{grid-template-columns:1fr} img{width:146px}}
</style>
<h1>Qwen 亮带描述 · 两轮提示词对照</h1>
<p>同一组 10 张裁剪图。两轮均使用本地 Qwen3-VL-4B-Instruct（4-bit NF4），逐张生成，不采样。</p>
<details><summary>逐段追踪提示词</summary><blockquote>''' + html.escape(before['prompt']) + '''</blockquote></details>
<details open><summary>简短目视提示词</summary><blockquote>''' + html.escape(after['prompt']) + '''</blockquote></details>'''
(revised / 'comparison.html').write_text(page + ''.join(blocks) + '</html>', encoding='utf-8')
print('Verified 10 identical crop files and complete comparison.')
for row in after['regions']:
    print(row['id'], row['generated_tokens'], row['description'])

