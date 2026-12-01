"""All real-image versions: bounded serial GPU inference, frozen weights, no training."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_original_ppcam import ROOT, OLD, BASE, read, write, sha, utc, event, frozen_state, check_inputs


def max_iou(pred, boxes):
    if not boxes:
        return None
    if not pred:
        return 0.
    p = np.asarray(pred[0]['xyxy']); g = np.asarray(boxes)
    lo = np.maximum(p[:2], g[:, :2]); hi = np.minimum(p[2:], g[:, 2:])
    inter = np.maximum(hi-lo, 0).prod(-1)
    union = np.maximum(p[2:]-p[:2], 0).prod() + np.maximum(g[:, 2:]-g[:, :2], 0).prod(-1) - inter
    return float((inter / np.maximum(union, 1e-12)).max())


def live(out, units=None):
    units = units or read(out / 'inference_units.json')
    results = {}
    for name in ['original_ppcam', 'latest_qwen_psam']:
        p = out / name / 'predictions.json'
        results[name] = {r['id']: r for r in read(p)} if p.exists() else {}
    view = {}
    for u in units:
        r = {'id': u['id'], 'image': 'images/' + u['id'] + Path(u['image']).suffix.lower(),
             'width': u['width'], 'height': u['height'], 'known_boxes': u['known_boxes'],
             'old_train_overlap': u['original_training_exact_overlap']}
        for name in results:
            p = results[name].get(u['id'])
            r[name] = {'predictions': p['predictions'], 'iou': max_iou(p['predictions'], u['known_boxes'])} if p else None
        view[u['id']] = r
    progress = {'units': len(units), **{k: len(v) for k, v in results.items()},
                'both_complete': sum(all(u['id'] in r for r in results.values()) for u in units), 'utc': utc()}
    write(out / 'progress.json', progress)
    temp = out / 'data.js.tmp'
    temp.write_text('const UNITS=' + json.dumps(view, ensure_ascii=False) + ';\nconst PROGRESS=' + json.dumps(progress) + ';', encoding='utf-8')
    os.replace(temp, out / 'data.js')


PAGE = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>全部真实图片 · PPCAM与Qwen＋PSAM</title><style>body{font:16px system-ui;background:#f3f6f8;color:#182838;margin:20px}header{position:sticky;top:0;z-index:2;background:#f3f6f8;padding:9px}select,input,button{font-size:16px;margin:5px;padding:5px}article{background:white;margin:22px 0;padding:12px}.panels{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.image{position:relative}.image img{display:block;width:100%}.image svg{position:absolute;inset:0;width:100%;height:100%}.gt{display:none}body.showgt .gt{display:block}small{display:block;min-height:40px;margin:8px 0}.path{font-size:13px;overflow-wrap:anywhere}.note{padding:12px;background:#e2ebf1}</style>
<body><h1>所有真实极光图片：原图 / 原版PPCAM / 最新Qwen＋PSAM</h1>
<div class="note">全部亮度、翻转等增强版本和所有文件副本都在清单中。只有SHA完全相同的副本共享同一推理结果；内容不同的图片分别推理。每个模型最多一个预测框，原本无框的情况保留。若仍在计算，可点“刷新进度”。</div>
<p>原版PPCAM＝封存final100、原M3=PSA×SAF、阈值0.2、最大连通域单框；最新框架＝Qwen冻结视觉特征＋PSAM残差＋检测头，真实验证选择第6轮、阈值0.3、最高分单框。无训练或调参。部分图片曾用于训练，此页不是独立测试。真实标注可能漏框，IoU仅与已有标注比较，不计算真实定位F1。</p>
<header><div id="status"></div><select id="dataset"><option value="all">全部文件（含所有版本及副本）</option></select><input id="search" placeholder="搜索文件名、路径或编号"><select id="mode"><option value="files">每个文件都展示</option><option value="unique">只看不同文件内容</option></select><label><input id="gt" type="checkbox">显示已有标注（蓝框）</label><button id="refresh">刷新进度</button><div><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><input id="jump" type="number" min="1" style="width:70px"><button id="go">跳页</button></div></header><main id="cards"></main>
<script src="files.js"></script><script src="data.js"></script><script>
let currentPage=1;const pageSize=24;let filtered=[];
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function rect(b,k,color){return `<rect class="${k}" x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${color}" stroke-width="3"/>`}
function panel(u,key){const r=key?u[key]:null,p=r?.predictions[0],title=key==='original_ppcam'?'原版PPCAM（不含Qwen）':key?'最新Qwen＋PSAM':'原图';let text=!key?'':!r?'尚未完成推理':!p?'没有输出框':key==='original_ppcam'?`最大连通域 ${p.area_pixels} 像素`:`目标分数 ${p.score.toFixed(4)}`;if(r)text+='<br>'+(r.iou===null?'IoU不适用（无已知标注）':`与已有框最大IoU ${r.iou.toFixed(4)}`);return `<section><b>${title}</b><small>${text}</small><div class="image"><img loading="lazy" src="${u.image}"><svg viewBox="0 0 ${u.width} ${u.height}">${u.known_boxes.map(b=>rect(b,'gt','#56B4E9')).join('')}${p?rect(p.xyxy,'pred','#E69F00'):''}</svg></div></section>`}
function render(){const maxPage=Math.max(1,Math.ceil(filtered.length/pageSize));currentPage=Math.max(1,Math.min(currentPage,maxPage));const rows=filtered.slice((currentPage-1)*pageSize,currentPage*pageSize);document.querySelector('#page').textContent=`第 ${currentPage}/${maxPage} 页 · 当前筛选 ${filtered.length} 个文件`;document.querySelector('#cards').innerHTML=rows.map(f=>{let u=UNITS[f.unit_id];return `<article><p>${f.file_id} · ${escapeHtml(f.dataset)} · 原PPCAM训练精确重叠：${u.old_train_overlap?'是':'未命中（不保证事件独立）'}</p><p class="path">${escapeHtml(f.path)}</p><div class="panels">${panel(u,null)}${panel(u,'original_ppcam')}${panel(u,'latest_qwen_psam')}</div></article>`}).join('');document.querySelector('#prev').disabled=currentPage===1;document.querySelector('#next').disabled=currentPage===maxPage}
function filter(){const ds=document.querySelector('#dataset').value,q=document.querySelector('#search').value.toLowerCase(),unique=document.querySelector('#mode').value==='unique';let seen=new Set();filtered=FILES.filter(f=>{if(ds!=='all'&&f.dataset!==ds)return false;if(q&&!`${f.path} ${f.file_id} ${f.unit_id}`.toLowerCase().includes(q))return false;if(unique&&seen.has(f.unit_id))return false;seen.add(f.unit_id);return Boolean(UNITS[f.unit_id])});currentPage=1;render()}
for(const ds of [...new Set(FILES.map(f=>f.dataset))]){const o=document.createElement('option');o.value=ds;o.textContent=ds;document.querySelector('#dataset').appendChild(o)}
document.querySelector('#status').textContent=`文件总数 ${FILES.length}；不同内容 ${PROGRESS.units}；两模型均完成 ${PROGRESS.both_complete}/${PROGRESS.units}；原PPCAM ${PROGRESS.original_ppcam}，最新框架 ${PROGRESS.latest_qwen_psam}`;
for(const id of ['dataset','mode'])document.querySelector('#'+id).onchange=filter;document.querySelector('#search').oninput=filter;document.querySelector('#gt').onchange=e=>document.body.classList.toggle('showgt',e.target.checked);document.querySelector('#prev').onclick=()=>{currentPage--;render()};document.querySelector('#next').onclick=()=>{currentPage++;render()};document.querySelector('#go').onclick=()=>{currentPage=Number(document.querySelector('#jump').value)||1;render()};document.querySelector('#refresh').onclick=()=>location.reload();filter();</script></body></html>'''


def prepare(out):
    inv = read(out / 'inventory_receipt.json')
    assert inv['status'] == 'PASS'
    assert not (out / 'protocol.json').exists(), 'No duplicate launch or automatic resume'
    latest = Path(read(ROOT / 'latest_run.json')['path'])
    prior = Path(inv['prior_comparison'])
    pp = read(prior / 'protocol.json')
    check_inputs(pp)
    assert read(prior / 'supervisor_exit.json')['exit_code'] == 0
    units = read(out / 'inference_units.json')
    assert len(units) == 6122
    old = {r['image_sha256']: r for r in read(prior / 'original_ppcam/predictions.json')}
    new = {r['image_sha256']: r for r in read(prior / 'latest_qwen_psam/predictions.json')}
    inputs = dict(pp['input_sha256'])
    for p in [prior / 'completion_receipt.json', prior / 'original_ppcam/predictions.json',
              prior / 'latest_qwen_psam/predictions.json', out / 'all_files.json', out / 'inference_units.json',
              BASE / 'Qwen_PPCAM_合成预训练_20261102/runs/20261102_211843_550978/real_encoder.json']:
        inputs[str(p)] = sha(p)
    assert shutil.disk_usage(out).free > 20 * 1024**3
    (out / 'images').mkdir()
    for u in units:
        shutil.copy2(u['image'], out / 'images' / (u['id'] + Path(u['image']).suffix.lower()))
    for name, records in [('original_ppcam', old), ('latest_qwen_psam', new)]:
        target = out / name
        target.mkdir()
        reused = []
        for u in units:
            oldrec = records.get(u['image_sha256'])
            if oldrec:
                reused.append({'id': u['id'], 'image_sha256': u['image_sha256'], 'predictions': oldrec['predictions'],
                               'provenance': 'exact-SHA reuse of completed previous comparison',
                               'source_json': str(prior / name / 'predictions.json'), 'source_id': oldrec['id']})
        assert len(reused) == 219
        write(target / 'predictions.json', reused)
    files = read(out / 'all_files.json')
    compact = [{k: r[k] for k in ['file_id', 'unit_id', 'dataset', 'path']} for r in files]
    (out / 'files.js').write_text('const FILES=' + json.dumps(compact, ensure_ascii=False) + ';', encoding='utf-8')
    (out / 'index.html').write_text(PAGE, encoding='utf-8')
    write(out / 'protocol.json', {'status': 'PREPARED', 'utc': utc(), 'latest_run': str(latest),
          'prior_comparison': str(prior), 'input_sha256': inputs, 'script_sha256': sha(__file__),
          'total_file_aliases': len(files), 'unique_images': len(units), 'reused_predictions_per_model': 219,
          'old_new_image_forwards': len(units)-219, 'old_parity_forwards': 1,
          'latest_new_head_images': len(units)-219, 'latest_new_encoder_images': 5395,
          'cached_features_to_read': 508, 'new_optimization_updates': 0,
          'old_single_box': 'original M3 threshold0.2, largest connected-component area',
          'latest_single_box': 'validation-selected real_best epoch6, original threshold0.3, top1',
          'original_checkpoint': 'final100', 'no_real_localization_f1': True,
          'budget': {'max_wall_seconds': 14400, 'max_output_bytes': 2*1024**3,
                     'max_gpu_allocated_bytes': int(3.5*1024**3), 'min_free_disk_bytes': 20*1024**3},
          'all_variants_retained': True, 'automatic_retry_or_resume': False})
    live(out, units)
    write(BASE / 'review/full_real_comparison_20261103/latest_run.json', {'path': str(out), 'utc': utc()})
    print('PREPARED ' + str(out / 'index.html'), flush=True)


def check_budget(out, started):
    import torch
    if time.monotonic()-started > 14400:
        raise RuntimeError('Inference wall budget')
    if torch.cuda.max_memory_allocated() > int(3.5*1024**3):
        raise RuntimeError('Inference GPU allocation budget')
    if shutil.disk_usage(out).free < 20*1024**3:
        raise RuntimeError('Disk free budget')


def old_worker(out):
    import torch
    sys.path.insert(0, str(OLD / 'code'))
    import model_adapter as adapter
    protocol = read(out / 'protocol.json'); check_inputs(protocol)
    units = read(out / 'inference_units.json'); target = out / 'original_ppcam'
    records = read(target / 'predictions.json'); done = {r['id'] for r in records}
    assert len(done) == 219
    counts = {'reused_images': 219, 'new_images_started': 0, 'new_images_completed': 0,
              'parity_started': 0, 'parity_completed': 0, 'updates': 0}
    started = time.monotonic()
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    cp = torch.load(OLD / 'results/checkpoints/final.pt', map_location='cpu', weights_only=False)
    assert cp['epoch_completed'] == 100
    model = adapter.build_model().eval(); model.load_state_dict(cp['model'], strict=True); del cp
    model.requires_grad_(False); before = frozen_state(model); model.cuda()
    try:
        with torch.inference_mode():
            ref = read(OLD / 'results/maps_final/predictions.json')[0]
            x, _, _ = adapter.ManifestDataset([{'image_path': ref['image_path'], 'class_label': 1, 'source_id': ref['source_id']}])[0]
            counts['parity_started'] += 1; event(out, 'old_parity_start', counts=counts.copy())
            logits, maps, _ = adapter.four_maps(model, x[None].cuda(), class_index=1)
            counts['parity_completed'] += 1
            raw_ref = np.load(OLD / 'results/maps_final' / (ref['source_id']+'.npz'))
            errors = {}
            for k, a in maps.items():
                a = a[0, 0].cpu().numpy(); np.testing.assert_allclose(a, raw_ref[k], rtol=1e-4, atol=1e-6)
                errors[k] = float(np.abs(a-raw_ref[k]).max())
            write(target / 'gpu_parity.json', {'status': 'PASS', 'errors': errors, 'counts': counts.copy()})
            for u in units:
                if u['id'] in done:
                    continue
                assert sha(u['image']) == u['image_sha256']
                x, _, _ = adapter.ManifestDataset([{'image_path': u['image'], 'class_label': 0, 'source_id': u['id']}])[0]
                counts['new_images_started'] += 1; event(out, 'old_forward_started', id=u['id'], counts=counts.copy())
                logits, maps, _ = adapter.four_maps(model, x[None].cuda(), class_index=1)
                counts['new_images_completed'] += 1
                raw = {k: a[0, 0].cpu().numpy() for k, a in maps.items()}
                assert all(np.isfinite(a).all() for a in raw.values())
                _, candidates = adapter.normalize_resize_and_boxes(raw['M3_PPCAM'], u['width'], u['height'], threshold=.2)
                ranked = sorted(enumerate(candidates), key=lambda p: (-p[1]['area_pixels'], p[0]))
                records.append({'id': u['id'], 'image_sha256': u['image_sha256'],
                                'predictions': [ranked[0][1]] if ranked else [], 'all_original_candidates': candidates,
                                'classification_logits': logits[0].cpu().numpy().tolist(), 'provenance': 'new GPU FP32 inference'})
                np.savez_compressed(target / (u['id']+'.npz'), **raw, logits=logits[0].cpu().numpy())
                event(out, 'old_forward_completed', id=u['id'], counts=counts.copy())
                check_budget(out, started)
                if counts['new_images_completed'] % 128 == 0:
                    write(target / 'predictions.json', records); live(out, units)
                    print(f'Original PPCAM {len(records)}/{len(units)} distinct images', flush=True)
        assert counts['new_images_started'] == counts['new_images_completed'] == 5903
        model.cpu(); assert frozen_state(model) == before
        write(target / 'predictions.json', records)
        write(target / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'counts': counts,
              'model_state_sha256_before_after': before, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()})
        live(out, units)
    except BaseException:
        write(target / 'failure.json', {'utc': utc(), 'traceback': traceback.format_exc(), 'counts': counts})
        raise


def new_worker(out):
    import torch
    sys.path.insert(0, str(ROOT))
    from network import Model
    from vendor.models import QwenEncoder
    from geometry import dense_boxes_v1
    from detection import decode
    protocol = read(out / 'protocol.json'); check_inputs(protocol)
    latest = Path(protocol['latest_run']); cfg = read(latest / 'config.json')
    units = read(out / 'inference_units.json'); target = out / 'latest_qwen_psam'
    records = read(target / 'predictions.json'); done = {r['id'] for r in records}
    assert len(done) == 219
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    cp = torch.load(latest / 'residual_psam/real_best.pt', map_location='cpu', weights_only=False)
    assert cp['state']['epoch'] == 6
    model = Model('residual_psam', cfg).eval(); model.load_state_dict(cp['model'], strict=True); del cp
    model.requires_grad_(False); before = frozen_state(model); model.cuda()
    source = BASE / 'Qwen_PPCAM_合成预训练_20261102'
    encoder = QwenEncoder(read(source / 'config.json')['model_path'], torch.device('cuda:0'))
    expected = read(source / 'runs/20261102_211843_550978/real_encoder.json')
    assert encoder.receipt['loaded_vision_tensor_sha256'] == expected['loaded_vision_tensor_sha256']
    assert encoder.receipt['preprocessor_sha256'] == expected['preprocessor_sha256']
    write(target / 'encoder_receipt.json', encoder.receipt)
    counts = {'reused_images': 219, 'head_images_started': 0, 'head_images_completed': 0,
              'encoder_images_started': 0, 'encoder_images_completed': 0, 'cached_feature_images': 0,
              'updates': 0}
    remaining = [u for u in units if u['id'] not in done]
    # Separate cache/no-cache batches so every real brightness variant is encoded independently when needed.
    tasks = [[u for u in remaining if u['cached_qwen_feature']], [u for u in remaining if not u['cached_qwen_feature']]]
    started = time.monotonic()
    try:
        with torch.inference_mode():
            for group in tasks:
                for start in range(0, len(group), 2):
                    batch = group[start:start+2]
                    for u in batch:
                        assert sha(u['image']) == u['image_sha256']
                    if batch[0]['cached_qwen_feature']:
                        features = []
                        for u in batch:
                            f = u['cached_qwen_feature']; assert sha(f['path']) == f['sha256']
                            a = np.load(f['path'], allow_pickle=False)
                            assert a.shape == (2560, 14, 14) and a.dtype == np.float16
                            features.append(a)
                        features = torch.from_numpy(np.stack(features)).cuda().float()
                        counts['cached_feature_images'] += len(batch)
                    else:
                        images = []
                        for u in batch:
                            with Image.open(u['image']) as im:
                                images.append(im.convert('RGB'))
                        counts['encoder_images_started'] += len(batch)
                        event(out, 'qwen_encoder_started', ids=[u['id'] for u in batch], counts=counts.copy())
                        features = encoder.encode(images, 448).half().float()
                        counts['encoder_images_completed'] += len(batch)
                        event(out, 'qwen_encoder_completed', ids=[u['id'] for u in batch], counts=counts.copy())
                    counts['head_images_started'] += len(batch)
                    event(out, 'latest_head_started', ids=[u['id'] for u in batch], counts=counts.copy())
                    o = model(features)
                    raw = {'P': o['P'].cpu().numpy(), 'O': o['objectness'].sigmoid()[:, 0].cpu().numpy(),
                           'boxes': dense_boxes_v1(o['boxes']).cpu().numpy(),
                           **{k: o[k].cpu().numpy() for k in ['class_score', 'presence_score', 'delta_ratio']}}
                    assert all(np.isfinite(a).all() for a in raw.values())
                    preds = decode(raw['O'], raw['boxes'], .3, {**cfg, 'max_detections': 1})
                    counts['head_images_completed'] += len(batch)
                    for i, (u, p) in enumerate(zip(batch, preds)):
                        for b in p:
                            b['xyxy'] = [v * (u['width'] if j % 2 == 0 else u['height']) / 440 for j, v in enumerate(b['xyxy'])]
                        records.append({'id': u['id'], 'image_sha256': u['image_sha256'], 'predictions': p,
                                        'classification_logit': float(raw['class_score'][i]),
                                        'provenance': 'new GPU head inference; ' + ('signed existing feature' if u['cached_qwen_feature'] else 'new frozen Qwen encoding')})
                        np.savez_compressed(target / (u['id']+'.npz'), **{k: v[i] for k, v in raw.items()})
                    event(out, 'latest_head_completed', ids=[u['id'] for u in batch], counts=counts.copy())
                    check_budget(out, started)
                    if counts['head_images_completed'] % 64 == 0:
                        write(target / 'predictions.json', records); live(out, units)
                        print(f'Latest Qwen+PSAM {len(records)}/{len(units)}; new encoder {counts["encoder_images_completed"]}/5395', flush=True)
        assert counts['head_images_started'] == counts['head_images_completed'] == 5903
        assert counts['encoder_images_started'] == counts['encoder_images_completed'] == 5395
        assert counts['cached_feature_images'] == 508
        model.cpu(); assert frozen_state(model) == before
        write(target / 'predictions.json', records)
        write(target / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'counts': counts,
              'model_state_sha256_before_after': before, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'encoder_frozen': True, 'language_model_loaded': False})
        live(out, units)
    except BaseException:
        write(target / 'failure.json', {'utc': utc(), 'traceback': traceback.format_exc(), 'counts': counts})
        raise


def audit(out):
    import concurrent.futures
    protocol = read(out / 'protocol.json'); check_inputs(protocol)
    units = read(out / 'inference_units.json'); files = read(out / 'all_files.json')
    source_units = {r['id']: r for r in units}
    for name in ['original_ppcam', 'latest_qwen_psam']:
        assert read(out / name / 'receipt.json')['status'] == 'PASS'
        rows = read(out / name / 'predictions.json')
        assert len(rows) == len({r['id'] for r in rows}) == 6122
        assert {r['id'] for r in rows} == set(source_units)
        for r in rows:
            assert r['image_sha256'] == source_units[r['id']]['image_sha256']
            assert len(r['predictions']) <= 1
            for b in r['predictions']:
                assert len(b['xyxy']) == 4 and np.isfinite(b['xyxy']).all()
    def check_file(f):
        assert f['unit_id'] in source_units
        assert f['sha256'] == source_units[f['unit_id']]['image_sha256']
        assert sha(f['path']) == f['sha256'], f['path']
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check_file, files))
    assert len(files) == 28382
    live(out, units)
    write(out / 'completion_receipt.json', {'status': 'PASS', 'utc': utc(), 'all_real_files': len(files),
          'distinct_images': len(units), 'all_file_aliases_covered': True,
          'original_ppcam_counts': read(out / 'original_ppcam/receipt.json')['counts'],
          'latest_counts': read(out / 'latest_qwen_psam/receipt.json')['counts'],
          'optimization_updates': 0, 'all_inputs_sha256_rechecked': True,
          'real_localization_f1': None, 'visual_review': 'PENDING',
          'output_sha256': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.suffix != '.log'}})
    print('ALL FILES COVERED: ' + str(out / 'index.html'), flush=True)


def execute(out):
    sys.path.insert(0, str(ROOT))
    from runtime import guard, single_gpu_lock
    assert read(out / 'protocol.json')['status'] == 'PREPARED'
    assert not (out / 'supervisor_start.json').exists(), 'No duplicate execute/resume'
    started = time.monotonic()
    env = os.environ.copy(); env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
                                       HF_HUB_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    write(out / 'supervisor_start.json', {'utc': utc(), 'pid': os.getpid(), 'updates': 0})
    try:
        with single_gpu_lock():
            for stage in ['old', 'new', 'audit']:
                if stage != 'audit':
                    guard(out / (stage + '_gpu_guard.json'))
                child_env = dict(env)
                if stage == 'audit':
                    child_env['CUDA_VISIBLE_DEVICES'] = ''
                with (out / (stage + '.log')).open('w', encoding='utf-8') as log:
                    proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), stage, '--out', str(out)],
                                            cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT)
                    write(out / (stage + '_launch.json'), {'pid': proc.pid, 'utc': utc()})
                    try:
                        with (out / (stage + '.log')).open(encoding='utf-8') as reader:
                            while True:
                                try:
                                    code = proc.wait(timeout=1)
                                except subprocess.TimeoutExpired:
                                    code = None
                                chunk = reader.read()
                                if chunk:
                                    print(chunk, end='', flush=True)
                                if code is not None:
                                    break
                                if time.monotonic()-started > 14400:
                                    raise RuntimeError('Whole inference time budget')
                                if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 2*1024**3:
                                    raise RuntimeError('Output budget')
                    finally:
                        if proc.poll() is None:
                            proc.terminate(); proc.wait(timeout=20)
                        write(out / (stage + '_process_exit.json'), {'pid': proc.pid, 'exit_code': proc.returncode,
                              'durable_wait': True, 'utc': utc()})
                if code != 0:
                    raise RuntimeError('Inference stage failed; preserve errors/counts, no automatic retry: ' + stage)
        assert read(out / 'completion_receipt.json')['status'] == 'PASS'
        write(out / 'supervisor_exit.json', {'exit_code': 0, 'all_children_durably_waited': True, 'utc': utc()})
    except BaseException:
        write(out / 'supervisor_failure.json', {'utc': utc(), 'traceback': traceback.format_exc()})
        write(out / 'supervisor_exit.json', {'exit_code': 1, 'utc': utc(), 'automatic_retry': False})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'execute', 'old', 'new', 'audit'])
    p.add_argument('--out', type=Path); a = p.parse_args()
    out = a.out or Path(read(BASE / 'review/full_real_comparison_20261103/latest_inventory.json')['path'])
    {'prepare': prepare, 'execute': execute, 'old': old_worker, 'new': new_worker, 'audit': audit}[a.stage](out)
