import html
import json
from pathlib import Path

from PIL import Image, ImageChops

out = Path(__file__).resolve().parent
base = out.parent / 'qwen_region_contours_refined_20261118'
for label, original in [('V5_clean','V5'),('N2','N2')]:
    with Image.open(out/f'{label}.png') as a, Image.open(base/f'{original}.png') as b:
        assert ImageChops.difference(a,b).getbbox() is None
data = json.loads((out/'results.json').read_text(encoding='utf-8'))
orders = data['orders']
assert set(orders) == {'A','B'}
assert all(len(o['patches']) == 28 and len(o['positions']['target']) == len(o['positions']['other']) == 21 for o in orders.values())
baseline = ''.join(f'<tr><td>{k}</td>'+''.join(f'<td>{o["baseline"][n]["v5_margin"]:+.3f}</td>'
                        for n in ('clean','blurred','dimmed'))+'</tr>' for k,o in orders.items())
rows = []
for label, o in orders.items():
    patch = {(p['layer'],p['receiver'],p['group']):p['delta_margin'] for p in o['patches']}
    for layer in sorted({k[0] for k in patch}):
        changes = [patch[layer,receiver,group] for receiver in ('blurred','clean')
                   for group in ('target','other')]
        rows.append(f'<tr><td>{label}</td><td>{layer}</td>'+''.join(f'<td>{d:+.3f}</td>' for d in changes)+'</tr>')
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen 回卷区域激活替换实验</title>
<style>
body{max-width:940px;margin:32px auto;padding:0 16px;font:16px/1.65 system-ui,sans-serif;color:#172636}
img{width:100%;height:auto} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:6px 10px;border-bottom:1px solid #cad6da;text-align:right} th{background:#edf4f5}
blockquote{margin:8px 0 16px;padding:9px 15px;background:#edf4f5}
</style>
<h1>Qwen 回卷区域激活替换实验</h1>
<p>冻结本地 Qwen3-VL-4B-Instruct（NF4）。每次在 V5 与 N2 之间二选一，交换呈现顺序各跑一遍。V5 的中央回卷位置做局部模糊，将加权平均亮度差补偿回去，另做局部降亮度对照。N2 始终用原裁剪。</p>
<img src="inputs.png" alt="V5 原图、局部模糊、局部降亮度以及 N2 对照">
<blockquote>''' + html.escape(data['prompt']) + '''</blockquote>
<h2>干预前的选框分数</h2>
<p>分数为 V5 选项 logit 减 N2 选项 logit。正数表示模型偏向 V5。</p>
<table><thead><tr><th>V5 选项</th><th>原图</th><th>局部模糊</th><th>局部降亮度</th></tr></thead><tbody>''' + baseline + '''</tbody></table>
<h2>替换后相对同条件基线的分数变化</h2>
<p>每次只替换语言模型指定层入口的 21 个视觉 token。目标 token 位于 V5 的中央回卷区域，外侧对照 token 数量相同。层编号从 0 开始。</p>
<table><thead><tr><th>V5 选项</th><th>层</th><th>原图→模糊图<br>中央</th><th>原图→模糊图<br>外侧</th><th>模糊图→原图<br>中央</th><th>模糊图→原图<br>外侧</th></tr></thead><tbody>''' + ''.join(rows) + '''</tbody></table>
<p>局部模糊同时削弱回卷与其他边缘细节。该实验只比较一对候选，测量分数变化，尚未验证全图定位或泛化。</p>
<p><a href="results.json">原始分数与干预记录</a></p></html>'''
(out/'report.html').write_text(page,encoding='utf-8')
print('Verified two presentation orders and 56 interventions.')
