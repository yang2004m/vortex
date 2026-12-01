"""Read existing single-box predictions and produce an IoU inspection page."""
import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import read, write, sha, utc
from metrics import iou


def main(source):
    source = Path(source).resolve()
    assert source.is_relative_to((ROOT / 'runs').resolve())
    source_page_sha = sha(source / 'index.html')
    assert read(source / 'receipt.json')['status'] == 'PASS'
    for a, b, expected in [([0, 0, 10, 10], [0, 0, 10, 10], 1.),
                           ([0, 0, 10, 10], [20, 20, 30, 30], 0.),
                           ([0, 0, 10, 10], [0, 0, 5, 5], .25),
                           ([0, 0, 10, 10], [5, 5, 15, 15], 1 / 7)]:
        assert abs(float(iou([a], [b])[0, 0]) - expected) < 1e-12
    assert iou([], []).shape == (0, 0)
    out = source.parent / ('single_box_iou_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    old_gallery = read(source / 'gallery_data.json')
    gallery, flat, stats, bindings = {}, [], [], {}
    for dataset in ['real_known', 'synthetic_test', 'real_unboxed']:
        gallery[dataset] = {}
        for checkpoint in ['source', 'selected', 'final']:
            gallery[dataset][checkpoint] = {}
            for arm in ['direct', 'residual_psam']:
                path = source / arm / f'{checkpoint}_{dataset}_predictions.json'
                bindings[str(path)] = sha(path)
                records = read(path)
                computed, per_gt = [], []
                for i, rec in enumerate(records):
                    assert len(rec['predictions']) <= 1
                    assert rec == {k: v for k, v in rec.items()}
                    previous = old_gallery[dataset][checkpoint][arm][i]
                    assert previous['id'] == rec['id'] and previous['predictions'] == rec['predictions']
                    target = source / previous['image']
                    g = rec['known_boxes']
                    pred = rec['predictions']
                    if not g:
                        scores, best = [], None
                        status = 'no_known_annotation'
                    elif not pred:
                        scores, best = [0.] * len(g), 0.
                        status = 'no_prediction_zero_by_evaluation_convention'
                    else:
                        scores = iou([pred[0]['xyxy']], g)[0].tolist()
                        best = max(scores)
                        status = 'computed_from_continuous_xyxy'
                    per_gt.extend(scores)
                    new = {**rec, 'image': os.path.relpath(target, out).replace('\\', '/'),
                           'best_known_iou': best, 'per_known_box_iou': scores,
                           'iou_status': status}
                    computed.append(new)
                    flat.append({'dataset': dataset, 'checkpoint': checkpoint, 'arm': arm,
                                 'id': rec['id'], 'label': rec['label'], 'known_boxes': len(g),
                                 'predicted_boxes': len(pred), 'objectness_score': pred[0]['score'] if pred else None,
                                 'max_known_iou': best, 'per_known_box_iou': json.dumps(scores), 'iou_status': status})
                old_met_path = source / arm / f'{checkpoint}_{dataset}_metrics.json'
                bindings[str(old_met_path)] = sha(old_met_path)
                met = read(old_met_path)
                matches = sum(r['best_known_iou'] is not None and r['best_known_iou'] >= .5 for r in computed)
                if dataset == 'synthetic_test':
                    assert matches == met['localization']['tp']
                elif dataset == 'real_known':
                    assert matches == met['known_matches']
                summary = {'dataset': dataset, 'checkpoint': checkpoint, 'arm': arm,
                           'images_with_known_boxes': sum(bool(r['known_boxes']) for r in records),
                           'known_box_count': len(per_gt),
                           'mean_iou_per_known_box_empty_prediction_as_zero': float(np.mean(per_gt)) if per_gt else None,
                           'images_without_known_boxes_iou_not_applicable': sum(not r['known_boxes'] for r in records)}
                stats.append(summary)
                gallery[dataset][checkpoint][arm] = computed
    write(out / 'iou_records.json', gallery)
    write(out / 'summary.json', stats)
    with (out / '逐图IoU.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    payload = json.dumps({'gallery': gallery, 'stats': stats}, ensure_ascii=False).replace('</', '<\\/')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>单框对照 · 逐图IoU</title>
<style>body{font:17px system-ui;margin:24px;background:#f3f6f8;color:#182838}header{position:sticky;top:0;background:#f3f6f8;z-index:2;padding:8px 0}select,label{font-size:17px;margin:8px}article{background:white;padding:15px;margin:22px 0;border-radius:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{position:relative;max-width:550px}.panel img{width:100%;display:block}.panel svg{position:absolute;inset:0;width:100%;height:100%}.gt{display:none}body.showgt .gt{display:block}.iou{font-size:23px;font-weight:700;color:#174e70}small{display:block;margin:8px 0}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #aaa}.legend{padding:12px;background:#e6eef3}</style>
<body class="showgt"><h1>单框预测对照：查看每张图的IoU</h1>
<div class="legend">橙框＝模型预测，蓝框＝已有标注。IoU＝交集面积÷并集面积，越接近1重合越多；目标分数不是IoU。多标注图片显示与各框的IoU及最大值。这里不自动判断极光语义是否正确。</div>
<p>没有已知标注：IoU不适用；有标注但没有预测：按评估约定记0。真实标注可能漏框，因此这里只展示与已有标注的重合，不计算真实定位F1。预测框、分数、权重、阈值均与原单框图册一致。</p>
<header><select id="dataset"><option value="real_known">真实带框开发集 · 142张</option><option value="synthetic_test">合成测试集 · 384张</option><option value="real_unboxed">真实无框测试集 · 77张</option></select><select id="checkpoint"><option value="selected">真实验证选择权重</option><option value="final">真实最后一轮权重</option><option value="source">合成阶段选择权重</option></select><select id="order"><option value="original">原始顺序</option><option value="direct">按A组IoU从低到高</option><option value="residual_psam">按B组IoU从低到高</option></select><label><input id="gt" type="checkbox" checked>显示已有标注</label><span id="count"></span></header>
<div id="summary"></div><main id="cards"></main><script>const DATA=__DATA__;
const names={direct:'A组：Qwen直接检测',residual_psam:'B组：Qwen＋PSAM修正'};
function rect(b,cls,color){return `<rect class="${cls}" x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${color}" stroke-width="3"/>`}
function panel(r,arm){let p=r.predictions[0],val=r.best_known_iou,label=val===null?'IoU：不适用（无已知标注）':`最大已知IoU：${val.toFixed(4)}`;return `<section><b>${names[arm]}</b><p class="iou">${label}</p><small>${p?'目标分数 '+p.score.toFixed(4):'无候选通过原阈值'+(val===0?'；有标注，IoU按0计':'')}</small>${r.per_known_box_iou.length>1?'<small>逐标注框 '+r.per_known_box_iou.map((v,i)=>`#${i+1}: ${v.toFixed(4)}`).join(' / ')+'</small>':''}<div class="panel"><img loading="lazy" src="${r.image}"><svg viewBox="0 0 440 440">${r.known_boxes.map(b=>rect(b,'gt','#56B4E9')).join('')}${p?rect(p.xyxy,'pred','#E69F00'):''}</svg></div></section>`}
function render(){let n=document.querySelector('#dataset').value,p=document.querySelector('#checkpoint').value,order=document.querySelector('#order').value,rs=DATA.gallery[n][p],a=rs.direct,b=rs.residual_psam;let indices=a.map((_,i)=>i);if(order!=='original')indices.sort((i,j)=>(rs[order][i].best_known_iou??2)-(rs[order][j].best_known_iou??2)||i-j);document.querySelector('#count').textContent=a.length+' 张';let m=DATA.stats.filter(r=>r.dataset===n&&r.checkpoint===p);document.querySelector('#summary').innerHTML='<table><tr><th>模型</th><th>已有标注框数</th><th>逐已知标注框平均IoU（无预测计0）</th><th>无标注、IoU不适用图片数</th></tr>'+m.map(r=>`<tr><td>${names[r.arm]}</td><td>${r.known_box_count}</td><td>${r.mean_iou_per_known_box_empty_prediction_as_zero===null?'不适用':r.mean_iou_per_known_box_empty_prediction_as_zero.toFixed(4)}</td><td>${r.images_without_known_boxes_iou_not_applicable}</td></tr>`).join('')+'</table>';document.querySelector('#cards').innerHTML=indices.map(i=>`<article><p>原序号 ${i+1} / ${a.length} · ${a[i].id} · 图像标签 ${a[i].label} · 已有标注 ${a[i].known_boxes.length} 框</p><div class="pair">${panel(a[i],'direct')}${panel(b[i],'residual_psam')}</div></article>`).join('')}
for(let id of ['dataset','checkpoint','order'])document.querySelector('#'+id).onchange=render;document.querySelector('#gt').onchange=e=>document.body.classList.toggle('showgt',e.target.checked);render();</script></body></html>'''
    (out / 'index.html').write_text(page.replace('__DATA__', payload), encoding='utf-8')
    script = page[page.index('<script>') + len('<script>'):page.index('</script>')].replace('__DATA__', payload)
    (out / 'page_script.js').write_text(script, encoding='utf-8')
    sheet = Image.new('RGB', (880, 2 * 495), 'white')
    for i in range(2):
        for col, arm in enumerate(['direct', 'residual_psam']):
            rec = gallery['real_known']['selected'][arm][i]
            with Image.open(out / rec['image']) as image:
                im = image.convert('RGB')
            d = ImageDraw.Draw(im)
            for b in rec['known_boxes']:
                d.rectangle(b, outline='#56B4E9', width=3)
            for b in rec['predictions']:
                d.rectangle(b['xyxy'], outline='#E69F00', width=3)
            sheet.paste(im, (col * 440, i * 495))
            ImageDraw.Draw(sheet).text((col * 440 + 5, i * 495 + 445),
                                       f'{arm} IoU={rec["best_known_iou"]:.4f}', fill='black')
    sheet.save(out / 'preview.png')
    assert sha(source / 'index.html') == source_page_sha
    assert 'torch' not in sys.modules
    write(out / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'source_gallery': str(source),
          'source_page_sha256_unchanged': source_page_sha, 'script_sha256': sha(__file__),
          'input_sha256': bindings, 'rows': len(flat), 'known_box_iou_only': True,
          'no_annotation_is_null_not_zero': True, 'new_model_forwards': 0, 'optimization_updates': 0,
          'real_localization_f1_computed': False, 'visual_review': 'PENDING',
          'output_sha256': {p.name: sha(p) for p in out.iterdir() if p.is_file()}})
    write(ROOT / 'review/latest_single_box_iou.json', {'path': str(out), 'utc': utc()})
    print('REPORT ' + str(out / 'index.html'))
    print(json.dumps([s for s in stats if s['dataset'] == 'real_known' and s['checkpoint'] == 'selected']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    main(args.source or read(ROOT / 'review/latest_single_box.json')['path'])
