"""CPU-only, separately signed top-1 export of completed, frozen runs."""
import argparse
import copy
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import read, write, sha, utc, verify
from detection import decode, evaluate

ARMS = ['direct', 'residual_psam']
PREFIXES = ['source', 'selected', 'final']
SETS = ['real_known', 'synthetic_test', 'real_unboxed']


def export(run):
    run = Path(run).resolve()
    assert run.is_relative_to((ROOT / 'runs').resolve())
    verify(read(run / 'source_binding.json'))
    audit = read(run / 'integrity_audit.json')
    assert audit['status'] == 'PASS'
    supervisor = read(run / 'supervisor_exit.json')
    assert supervisor['exit_code'] == 0 and supervisor['all_children_durably_waited']
    for name in ['verify_inputs', 'gpu_preflight', *ARMS, 'audit', 'report']:
        receipt = read(run / f'{name}_process_exit.json')
        assert receipt['exit_code'] == 0 and receipt['durable_wait']
    cfg = read(run / 'config.json')
    if shutil.disk_usage(ROOT).free < cfg['min_free_gib'] * 1024**3:
        raise RuntimeError('Disk free budget')
    baseline = {p: sha(run / p) for p in audit['outputs']}
    assert baseline == audit['outputs'], 'Completed output changed since training audit'
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = run / 'review' / f'single_box_{stamp}'
    out.mkdir(exist_ok=False)
    (out / 'assets').mkdir()
    source_hashes = {}
    results = []
    gallery = {}
    images = {}
    view_rows = {}
    for arm in ARMS:
        (out / arm).mkdir()
        for prefix in PREFIXES:
            for name in SETS:
                stem = f'{prefix}_{name}'
                rp = run / arm / f'{stem}_predictions.json'
                mp = run / arm / f'{stem}_metrics.json'
                rawp = run / arm / f'{stem}_raw.npz'
                for p in [rp, mp, rawp]:
                    source_hashes[str(p.relative_to(run))] = sha(p)
                records = read(rp)
                met = copy.deepcopy(read(mp))
                with np.load(rawp) as raw:
                    predictions = decode(raw['O'], raw['boxes'], met['threshold'],
                                         {**cfg, 'max_detections': 1})
                assert len(predictions) == len(records)
                new = []
                for rec, pred in zip(records, predictions):
                    # Verify the cap is the sole change, including deterministic ties.
                    assert pred == rec['predictions'][:1]
                    assert len(pred) <= 1
                    new.append({**rec, 'predictions': pred})
                    key = rec['id']
                    image_path = Path(rec['image'])
                    if key in images:
                        assert images[key]['source'] == str(image_path)
                    else:
                        with Image.open(image_path) as im:
                            assert im.size == (440, 440), (str(image_path), im.size)
                        target = out / 'assets' / (key + image_path.suffix.lower())
                        shutil.copy2(image_path, target)
                        images[key] = {'source': str(image_path), 'asset': target.relative_to(out).as_posix(),
                                       'sha256': sha(image_path)}
                    gallery.setdefault(name, {}).setdefault(prefix, {}).setdefault(arm, []).append({
                        'id': key, 'image': images[key]['asset'], 'label': rec['label'],
                        'known_boxes': rec['known_boxes'], 'predictions': pred})
                rows = [{'boxes': rec['known_boxes']} for rec in records]
                old_loc = copy.deepcopy(met.get('localization', met))
                if name == 'synthetic_test':
                    loc = evaluate(predictions, rows)
                    met['localization'] = loc
                    old_value, new_value = old_loc['f1'], loc['f1']
                elif name == 'real_known':
                    loc = evaluate(predictions, rows, real=True)
                    met.update(loc)
                    old_value, new_value = old_loc['known_matches'], loc['known_matches']
                else:
                    old_value = new_value = None
                met['export_policy'] = 'highest scoring valid local maximum above original fixed threshold; at most one box; empty allowed'
                met['max_detections'] = 1
                met['posthoc_export'] = True
                met['weight_or_threshold_reselected'] = False
                assert met['classification'] == read(mp)['classification']
                write(out / arm / f'{stem}_predictions.json', new)
                write(out / arm / f'{stem}_metrics.json', met)
                results.append({'arm': arm, 'checkpoint': prefix, 'dataset': name,
                                'images': len(new), 'threshold': met['threshold'],
                                'original_boxes': sum(len(r['predictions']) for r in records),
                                'single_boxes': sum(len(r['predictions']) for r in new),
                                'empty_images': sum(not r['predictions'] for r in new),
                                'old_metric': old_value, 'single_box_metric': new_value,
                                'metric_name': 'box_F1_IoU0.5' if name == 'synthetic_test' else 'known_matches_IoU0.5' if name == 'real_known' else None,
                                'classification_macro_f1': met['classification']['macro_f1']})
    for name in SETS:
        for prefix in PREFIXES:
            a, b = gallery[name][prefix].values()
            assert [r['id'] for r in a] == [r['id'] for r in b]
    write(out / 'results.json', results)
    with (out / 'results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    write(out / 'gallery_data.json', gallery)
    write(out / 'image_sources.json', images)
    payload = json.dumps({'gallery': gallery, 'results': results}, ensure_ascii=False).replace('</', '<\\/')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>单框预测对照</title>
<style>body{font:17px system-ui;margin:24px;background:#f3f6f8;color:#182838}header{position:sticky;top:0;background:#f3f6f8;z-index:2;padding:8px 0}select,label{font-size:17px;margin:8px}article{background:white;padding:15px;margin:22px 0;border-radius:9px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{position:relative;max-width:550px}.panel img{width:100%;display:block}.panel svg{position:absolute;inset:0;width:100%;height:100%}.gt{display:none}body.showgt .gt{display:block}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #aaa}small{display:block;margin:8px 0}</style>
<h1>单框预测：Qwen直接检测 / Qwen＋PSAM修正</h1>
<p>每张图最多保留一个通过原阈值的最高分候选，低于阈值留空。橙色为预测框；蓝色已知标注默认隐藏。置信分数不等于正确概率。未重训、未重新选权重或阈值，旧多框结果保留。</p>
<p>真实已知框可能漏标，图册属于已查看开发集，真实定位F1不计算。合成测试集有完整框，可计算定位F1。单框指标属于训练后改变输出规则的补充结果。</p>
<header><select id="dataset"><option value="real_known">真实带框开发集 · 142张</option><option value="synthetic_test">合成测试集 · 384张</option><option value="real_unboxed">真实无框测试集 · 77张</option></select><select id="checkpoint"><option value="selected">真实验证选择权重</option><option value="final">真实最后一轮权重</option><option value="source">合成阶段选择权重</option></select><label><input id="gt" type="checkbox">显示已知标注</label><span id="count"></span></header>
<div id="summary"></div><main id="cards"></main><script>const DATA=__DATA__;
const names={direct:'A组：Qwen直接检测',residual_psam:'B组：Qwen＋PSAM修正'};
function rect(b,cls,color){return `<rect class="${cls}" x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${color}" stroke-width="3"/>`}
function panel(r,arm){let p=r.predictions[0];return `<section><b>${names[arm]}</b><small>${p?'目标分数 '+p.score.toFixed(4):'无候选通过原阈值'}</small><div class="panel"><img loading="lazy" src="${r.image}"><svg viewBox="0 0 440 440">${r.known_boxes.map(b=>rect(b,'gt','#56B4E9')).join('')}${p?rect(p.xyxy,'pred','#E69F00'):''}</svg></div></section>`}
function render(){let n=document.querySelector('#dataset').value,p=document.querySelector('#checkpoint').value,rs=DATA.gallery[n][p],a=rs.direct,b=rs.residual_psam;document.querySelector('#count').textContent=a.length+' 张，顺序固定';let m=DATA.results.filter(r=>r.dataset===n&&r.checkpoint===p);document.querySelector('#summary').innerHTML='<table><tr><th>模型</th><th>原多框数 → 单框数</th><th>空输出图片</th><th>定位检查</th></tr>'+m.map(r=>`<tr><td>${names[r.arm]}</td><td>${r.original_boxes} → ${r.single_boxes}</td><td>${r.empty_images}</td><td>${n==='synthetic_test'?'合成定位F1 '+r.single_box_metric.toFixed(4):n==='real_known'?'已知匹配 '+r.single_box_metric+'/129':'无完整框，不计算定位指标'}</td></tr>`).join('')+'</table>';document.querySelector('#cards').innerHTML=a.map((r,i)=>`<article><p>${i+1} / ${a.length} · ${r.id} · 图像标签 ${r.label}</p><div class="pair">${panel(r,'direct')}${panel(b[i],'residual_psam')}</div></article>`).join('')}
document.querySelector('#dataset').onchange=render;document.querySelector('#checkpoint').onchange=render;document.querySelector('#gt').onchange=e=>document.body.classList.toggle('showgt',e.target.checked);render();</script></html>'''
    (out / 'index.html').write_text(page.replace('__DATA__', payload), encoding='utf-8')
    # A compact, inspectable preview uses the first four fixed development images.
    sheet = Image.new('RGB', (880, 4 * 470), 'white')
    for i in range(4):
        for col, arm in enumerate(ARMS):
            r = gallery['real_known']['selected'][arm][i]
            with Image.open(out / r['image']) as im:
                im = im.convert('RGB')
            d = ImageDraw.Draw(im)
            for box in r['predictions']:
                d.rectangle(box['xyxy'], outline='#E69F00', width=3)
            sheet.paste(im, (col * 440, i * 470))
            ImageDraw.Draw(sheet).text((col * 440 + 5, i * 470 + 445),
                                       f'{arm} #{i+1} boxes={len(r["predictions"])}', fill='black')
    sheet.save(out / 'preview.png')
    assert 'torch' not in sys.modules, 'CPU postprocessing must not import torch'
    assert baseline == {p: sha(run / p) for p in baseline}, 'Original outputs changed'
    verify(read(run / 'source_binding.json'))
    current_bytes = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    assert current_bytes < cfg['project_gib'] * 1024**3, 'Project storage budget'
    write(out / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'source_run': str(run),
          'policy': 'top1_above_original_threshold_empty_allowed', 'max_detections': 1,
          'selection_uses_ground_truth': False, 'original_training_selection_preserved': True,
          'new_encoder_forwards': 0, 'new_head_forwards': 0, 'optimization_updates': 0,
          'original_outputs_unchanged': True, 'visual_review': 'PENDING',
          'source_sha256': source_hashes, 'exporter_sha256': sha(__file__),
          'output_sha256': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}})
    write(ROOT / 'review' / 'latest_single_box.json', {'path': str(out), 'utc': utc()})
    print('REPORT ' + str(out / 'index.html'))
    for r in results:
        if r['dataset'] == 'real_known' and r['checkpoint'] == 'selected':
            print(json.dumps(r, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    export(args.run or read(ROOT / 'latest_run.json')['path'])
