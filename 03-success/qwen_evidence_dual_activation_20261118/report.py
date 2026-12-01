import html
import json
from pathlib import Path

out = Path(__file__).resolve().parent
read = lambda name: json.loads((out/name).read_text(encoding='utf-8'))
case, c, r = (read(name) for name in ('case.json','captions.json','embedding_results.json'))
assert len(c['positions']['target']) == len(c['positions']['outer']) > 0
assert set(r['summary']) == set(r['rankings']) == set(r['conditions'])
ids = {p['id'] for p in r['proposals']}
assert len(ids) == 10
assert all({p['id'] for p in rows} == ids for rows in r['rankings'].values())
assert any(p['substituted_tokens'] for p in r['rankings']['embedding_only'])
assert r['reference_text_n'] == 2
labels = {'baseline':'都不替换','instruct_only':'只替换 Instruct','embedding_only':'只替换 Embedding',
          'both':'两个模型都替换','instruct_outer':'Instruct 外侧替换对照',
          'embedding_outer':'Embedding 外侧替换对照','clean_text_only':'原图生成文本 + 模糊图像',
          'all_clean':'原图生成文本 + 原图像'}
cap_names = {'clean':'原图','blurred':'局部模糊','patched':'模糊 + 中央激活替换','outer':'模糊 + 外侧激活替换'}
summary = []
for key, label in labels.items():
    s = r['summary'][key]
    top = s['top1']
    ref = next(p for p in r['rankings'][key] if p['id']==r['oracle']['id'])
    summary.append(f'<tr><td>{label}</td><td>{top["id"]}</td><td>{top["iou"]:.3f}</td>'
                   f'<td>{s["best_iou_candidate_rank"]}</td><td>{s["first_IoU_ge_0_5_rank"] or "—"}</td>'
                   f'<td>{ref["score"]:.4f}</td></tr>')
caps = ''.join(f'<tr><td>{label}</td><td>{html.escape(c[name]["text"])}</td></tr>'
               for name,label in cap_names.items())
cards = ''.join(f'<figure><img src="{key}_box.png" alt="{labels[key]}"><figcaption>{labels[key]}</figcaption></figure>'
                for key in list(labels)[:4])
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>极光区域的双模型激活替换</title><style>
body{max-width:1050px;margin:30px auto;padding:0 18px;font:16px/1.6 system-ui,sans-serif;color:#162536}
figure{margin:0} img{width:100%;object-fit:contain;background:#1e2226}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px}
.crops{display:grid;grid-template-columns:repeat(2,minmax(100px,175px));gap:14px}
.crops img{height:150px;image-rendering:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:7px 10px;border-bottom:1px solid #ccd4db;text-align:left}
th{background:#eaf1f5} p{max-width:90ch}
</style>
<h1>极光区域的双模型激活替换</h1>
<p>样本来自 output_evidence_v2 的 val/002，N20031228G020650，区域 R1。以标注文件中的区域框为参考，围绕该框建立 10 个固定候选，包含近邻框和偏移较远的对照框。这是单样本局部定位实验。</p>
<div class="crops"><figure><img src="reference_crop.png"><figcaption>参考框原裁剪</figcaption></figure>
<figure><img src="edited_crop.png"><figcaption>中央局部模糊</figcaption></figure></div>
<h2>JSON 文本</h2>
<p>描述　''' + html.escape(case['description']) + '''</p>
<p>解释　''' + html.escape(case['explanation']) + '''</p>
<p>两个字段各自编码，作为固定检索文本。候选 patch 与 Instruct 输出的文本 A 联合输入 Embedding，取其与两段参考文本的平均余弦相似度来排序。两模型均为本地 NF4，均替换从 0 开始编号的第 3 层入口对应视觉 token。候选较小，所有模型输入裁剪按比例放大至长边 224 像素。大框包含更多上下文。局部模糊也改变了边缘清晰度。</p>
<h2>Instruct 输出原文</h2><table><tbody>''' + caps + '''</tbody></table>
<h2>定位结果</h2><p>青框是 JSON 区域框，黄框是该条件的首选框。最高 IoU 候选指固定候选集中最接近参考框的候选。</p>
<div class="gallery">''' + cards + '''</div>
<table><thead><tr><th>条件</th><th>首选</th><th>首选 IoU</th><th>最高 IoU 候选排名</th><th>首次 IoU≥0.5 排名</th><th>最高 IoU 候选相似度</th></tr></thead>
<tbody>''' + ''.join(summary) + '''</tbody></table>
<p><a href="captions.json">生成原始记录</a> · <a href="embedding_results.json">完整候选分数、坐标和干预记录</a></p></html>'''
(out/'report.html').write_text(page,encoding='utf-8')
for key,s in r['summary'].items():
    print(key,s['top1']['id'],round(s['top1']['iou'],4),s['best_iou_candidate_rank'],s['first_IoU_ge_0_5_rank'])
