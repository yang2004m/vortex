"""Actual frozen original-PPCAM and current-Qwen/PSAM inference on identical real images."""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT.parent.parent / 'PPCAM原方案复现_20261027'
BASE = ROOT.parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, p)


def event(out, kind, **fields):
    with (out / 'journal.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'utc': utc(), 'event': kind, **fields}, ensure_ascii=False) + '\n')
        f.flush()


def frozen_state(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_inputs(protocol):
    for path, h in protocol['input_sha256'].items():
        assert sha(path) == h, path


def old_worker(out):
    import numpy as np
    import torch
    sys.path.insert(0, str(OLD / 'code'))
    import model_adapter as adapter
    protocol = read(out / 'protocol.json')
    check_inputs(protocol)
    rows = read(out / 'manifest.json')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cp = torch.load(OLD / 'results/checkpoints/final.pt', map_location='cpu', weights_only=False)
    assert cp['epoch_completed'] == 100
    model = adapter.build_model().cpu().eval()
    model.load_state_dict(cp['model'], strict=True)
    model.requires_grad_(False)
    before = frozen_state(model)
    del cp
    target = out / 'original_ppcam'
    target.mkdir()
    counts = {'comparison_forward_started': 0, 'comparison_forward_completed': 0,
              'parity_forward_started': 0, 'parity_forward_completed': 0, 'updates': 0}
    try:
        with torch.inference_mode():
            # One explicit parity forward checks the preserved original 4-map readout.
            ref = read(OLD / 'results/maps_final/predictions.json')[0]
            counts['parity_forward_started'] += 1
            event(out, 'old_parity_started', counts=counts.copy())
            x, _, _ = adapter.ManifestDataset([{'image_path': ref['image_path'], 'class_label': 1, 'source_id': ref['source_id']}])[0]
            logits, maps, _ = adapter.four_maps(model, x[None], class_index=1)
            counts['parity_forward_completed'] += 1
            reference = np.load(OLD / 'results/maps_final' / (ref['source_id'] + '.npz'))
            parity = {}
            for name, tensor in maps.items():
                a = tensor[0, 0].numpy()
                np.testing.assert_allclose(a, reference[name], rtol=1e-4, atol=1e-6)
                parity[name] = float(np.abs(a - reference[name]).max())
            np.testing.assert_allclose(logits[0].numpy(), ref['logits'], rtol=1e-4, atol=1e-4)
            write(target / 'cpu_parity.json', {'status': 'PASS', 'source_id': ref['source_id'],
                  'raw_max_abs_error': parity, 'cpu_vs_original_gpu_tolerance': {'rtol': 1e-4, 'atol_maps': 1e-6, 'atol_logits': 1e-4}})
            records = []
            for i, r in enumerate(rows):
                counts['comparison_forward_started'] += 1
                event(out, 'old_forward_started', index=i, id=r['id'], counts=counts.copy())
                x, _, _ = adapter.ManifestDataset([{'image_path': r['image'], 'class_label': r['label'], 'source_id': r['id']}])[0]
                logits, maps, _ = adapter.four_maps(model, x[None], class_index=1)
                counts['comparison_forward_completed'] += 1
                raw = {name: t[0, 0].numpy() for name, t in maps.items()}
                normalized, candidates = adapter.normalize_resize_and_boxes(raw['M3_PPCAM'], 440, 440, threshold=.2)
                # Original CAM has no comparable objectness score. Largest component is a predeclared single-box readout.
                ranked = sorted(enumerate(candidates), key=lambda p: (-p[1]['area_pixels'], p[0]))
                picked = [ranked[0][1]] if ranked else []
                records.append({**r, 'predictions': picked, 'all_original_candidates': candidates,
                                'classification_logits': logits[0].numpy().tolist(), 'readout': 'M3_PPCAM=ReLU(PSA*SAF_class1)',
                                'single_box_rule': 'largest connected-component pixel area; component index breaks ties'})
                np.savez_compressed(target / (r['id'] + '.npz'), **raw, logits=logits[0].numpy())
                event(out, 'old_forward_completed', index=i, id=r['id'], counts=counts.copy())
                if (i + 1) % 20 == 0 or i + 1 == len(rows):
                    write(target / 'predictions.json', records)
                    print(f'Original PPCAM: {i+1}/{len(rows)} real images', flush=True)
            assert before == frozen_state(model)
            assert not torch.cuda.is_initialized()
            write(target / 'predictions.json', records)
            write(target / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'counts': counts,
                  'model_state_sha256_before_after': before, 'cuda_initialized': False})
    except BaseException:
        write(target / 'failure.json', {'utc': utc(), 'traceback': traceback.format_exc(), 'counts': counts})
        raise


def new_worker(out):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT))
    from network import Model
    from worker import Loader
    from geometry import dense_boxes_v1
    from detection import decode
    protocol = read(out / 'protocol.json')
    check_inputs(protocol)
    rows = read(out / 'manifest.json')
    run = Path(protocol['latest_run'])
    cfg = read(run / 'config.json')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cp = torch.load(run / 'residual_psam/real_best.pt', map_location='cpu', weights_only=False)
    epoch = cp['state']['epoch']
    assert cp['state']['phase'] == 'real' and epoch == 6
    model = Model('residual_psam', cfg).cpu().eval()
    model.load_state_dict(cp['model'], strict=True)
    model.requires_grad_(False)
    before = frozen_state(model)
    del cp
    target = out / 'latest_qwen_psam'
    target.mkdir()
    loader = Loader()
    arrays = {k: [] for k in ['P', 'O', 'boxes', 'class_score', 'presence_score', 'delta_ratio']}
    counts = {'head_images_started': 0, 'head_images_completed': 0, 'qwen_encoder_forwards': 0, 'updates': 0}
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), 8):
                batch = rows[start:start+8]
                counts['head_images_started'] += len(batch)
                event(out, 'latest_forward_started', start=start, counts=counts.copy())
                o = model(loader(batch, torch.device('cpu'), real=True, view=0))
                a = {'P': o['P'], 'O': o['objectness'].sigmoid()[:, 0], 'boxes': dense_boxes_v1(o['boxes']),
                     **{k: o[k] for k in ['class_score', 'presence_score', 'delta_ratio']}}
                for k, v in a.items():
                    raw = v.numpy()
                    assert np.isfinite(raw).all()
                    arrays[k].append(raw.copy())
                counts['head_images_completed'] += len(batch)
                event(out, 'latest_forward_completed', start=start, counts=counts.copy())
                if (start + len(batch)) % 40 == 0 or start + len(batch) == len(rows):
                    print(f'Latest Qwen+PSAM: {start+len(batch)}/{len(rows)} real images', flush=True)
        raw = {k: np.concatenate(v) for k, v in arrays.items()}
        predictions = decode(raw['O'], raw['boxes'], .3, {**cfg, 'max_detections': 1})
        records = [{**r, 'predictions': p, 'classification_logit': float(raw['class_score'][i])}
                   for i, (r, p) in enumerate(zip(rows, predictions))]
        np.savez_compressed(target / 'raw.npz', **raw)
        write(target / 'predictions.json', records)
        write(target / 'feature_sha256.json', loader.seen)
        assert before == frozen_state(model)
        assert not torch.cuda.is_initialized()
        # Fresh CPU predictions should agree with the earlier frozen single-box export (within FP32 roundoff).
        source = Path(protocol['prior_single_box_export'])
        parity = []
        for split in ['real_known', 'real_unboxed']:
            old = read(source / 'residual_psam' / ('selected_' + split + '_predictions.json'))
            current = [r for r in records if r['dataset'] == split]
            assert [r['id'] for r in old] == [r['id'] for r in current]
            for a, b in zip(old, current):
                assert len(a['predictions']) == len(b['predictions'])
                if a['predictions']:
                    assert a['predictions'][0]['grid_index'] == b['predictions'][0]['grid_index']
                    np.testing.assert_allclose(a['predictions'][0]['xyxy'], b['predictions'][0]['xyxy'], rtol=1e-5, atol=.005)
            parity.append({'dataset': split, 'images': len(current), 'status': 'PASS'})
        write(target / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'counts': counts,
              'model_state_sha256_before_after': before, 'real_selected_epoch': epoch,
              'prior_prediction_parity': parity, 'cuda_initialized': False})
    except BaseException:
        write(target / 'failure.json', {'utc': utc(), 'traceback': traceback.format_exc(), 'counts': counts})
        raise


def build(out):
    import numpy as np
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(ROOT))
    from metrics import iou
    protocol = read(out / 'protocol.json')
    check_inputs(protocol)
    original = read(out / 'original_ppcam/predictions.json')
    latest = read(out / 'latest_qwen_psam/predictions.json')
    assert len(original) == len(latest) == 219
    gallery, summary = [], []
    (out / 'images').mkdir()
    for a, b in zip(original, latest):
        assert a['id'] == b['id'] and a['image_sha256'] == b['image_sha256']
        im = Path(a['image'])
        target = out / 'images' / (a['id'] + im.suffix.lower())
        shutil.copy2(im, target)
        entry = {k: a[k] for k in ['id', 'dataset', 'label', 'boxes', 'original_ppcam_training_exact_sha_overlap', 'latest_real_training_exact_sha_overlap']}
        entry['image'] = target.relative_to(out).as_posix()
        for name, rec in [('original_ppcam', a), ('latest_qwen_psam', b)]:
            pred = rec['predictions']
            assert len(pred) <= 1
            scores = iou([pred[0]['xyxy']], a['boxes'])[0].tolist() if pred and a['boxes'] else [0.] * len(a['boxes'])
            entry[name] = {'predictions': pred, 'known_iou': scores, 'max_known_iou': max(scores) if scores else None}
        gallery.append(entry)
    for dataset in ['real_known', 'real_unboxed']:
        rr = [r for r in gallery if r['dataset'] == dataset]
        for model in ['original_ppcam', 'latest_qwen_psam']:
            values = [v for r in rr for v in r[model]['known_iou']]
            summary.append({'dataset': dataset, 'model': model, 'images': len(rr),
                'images_with_prediction': sum(bool(r[model]['predictions']) for r in rr),
                'known_targets': len(values), 'known_mean_iou_empty_as_zero': float(np.mean(values)) if values else None,
                'localization_f1': None, 'old_training_exact_overlap': sum(r['original_ppcam_training_exact_sha_overlap'] for r in rr)})
    write(out / 'gallery_data.json', gallery)
    write(out / 'summary.json', summary)
    payload = json.dumps({'rows': gallery, 'summary': summary}, ensure_ascii=False).replace('</', '<\\/')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>原版PPCAM与最新Qwen＋PSAM真实图对照</title><style>body{font:17px system-ui;background:#f3f6f8;color:#182838;margin:24px}header{position:sticky;top:0;background:#f3f6f8;padding:10px 0;z-index:2}select,label{font-size:17px;margin:8px}article{background:white;margin:24px 0;padding:14px}.panels{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.image{position:relative}.image img{width:100%;display:block}.image svg{position:absolute;inset:0;width:100%;height:100%}.gt{display:none}body.showgt .gt{display:block}small{display:block;min-height:40px;margin:8px 0}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:8px}.iou{font-weight:700}</style>
<h1>同一批真实图片：原图 / 原版PPCAM / 最新Qwen＋PSAM</h1>
<p>本页两边均为本次重新推理。原版PPCAM不含Qwen：锁定final100、440灰度、原M3=PSA×SAF、原热图阈值0.2；为满足单框要求，只保留最大连通域。最新框架：Qwen冻结特征＋PSAM残差＋检测头，真实验证选择第6轮，目标阈值0.3，最高分单框。未重训、未看标注选框。</p>
<p>两模型的骨干、训练数据和出框机制不同，此页用于观察差异，不是严格消融。原版PPCAM训练集可能包含这些图片；逐图标明精确SHA重叠，不将本页称为独立测试。真实标注可能漏框，不计算真实定位F1；无标注IoU显示不适用。IoU仅衡量与已有框重合，不能自动确认极光语义。</p>
<header><select id="dataset"><option value="real_known">真实带框开发集 · 142张</option><option value="real_unboxed">真实无框测试集 · 77张</option><option value="all">全部219张</option></select><label><input id="gt" type="checkbox">显示已有标注（蓝框）</label><span id="count"></span></header><div id="summary"></div><main id="cards"></main>
<script>const DATA=__DATA__;
function rect(b,kind,color){return `<rect class="${kind}" x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}" fill="none" stroke="${color}" stroke-width="3"/>`}
function panel(r,kind){let d=kind?r[kind]:null,p=d?.predictions[0],title=kind==='original_ppcam'?'原版PPCAM（无Qwen）':kind==='latest_qwen_psam'?'最新Qwen＋PSAM':'原图';let text=!d?'':!p?'没有输出框':kind==='original_ppcam'?`最大连通域 · ${p.area_pixels} 像素`:`目标分数 ${p.score.toFixed(4)}`;let ov=!d?'':d.max_known_iou===null?'IoU不适用（无标注）':`与已有框最大IoU ${d.max_known_iou.toFixed(4)}`;return `<section><b>${title}</b><small>${text}<br><span class="iou">${ov}</span></small><div class="image"><img loading="lazy" src="${r.image}"><svg viewBox="0 0 440 440">${r.boxes.map(b=>rect(b,'gt','#56B4E9')).join('')}${p?rect(p.xyxy,'prediction','#E69F00'):''}</svg></div></section>`}
function render(){let filter=document.querySelector('#dataset').value,rows=DATA.rows.filter(r=>filter==='all'||r.dataset===filter);document.querySelector('#count').textContent=rows.length+' 张（顺序固定）';let ss=DATA.summary.filter(s=>filter==='all'||s.dataset===filter);document.querySelector('#summary').innerHTML='<table><tr><th>集合</th><th>模型</th><th>有预测框图片</th><th>已知框平均IoU（无预测计0）</th><th>与原PPCAM训练集精确SHA重叠</th></tr>'+ss.map(s=>`<tr><td>${s.dataset==='real_known'?'带框开发集':'无框集'}</td><td>${s.model==='original_ppcam'?'原版PPCAM':'最新Qwen＋PSAM'}</td><td>${s.images_with_prediction}/${s.images}</td><td>${s.known_mean_iou_empty_as_zero===null?'不适用':s.known_mean_iou_empty_as_zero.toFixed(4)}</td><td>${s.old_training_exact_overlap}/${s.images}</td></tr>`).join('')+'</table>';document.querySelector('#cards').innerHTML=rows.map((r,i)=>`<article><p>${i+1}/${rows.length} · ${r.id} · 图像标签${r.label} · 原PPCAM训练精确重叠：${r.original_ppcam_training_exact_sha_overlap?'是':'未命中（不保证事件独立）'}</p><div class="panels">${panel(r,null)}${panel(r,'original_ppcam')}${panel(r,'latest_qwen_psam')}</div></article>`).join('')}
document.querySelector('#dataset').onchange=render;document.querySelector('#gt').onchange=e=>document.body.classList.toggle('showgt',e.target.checked);render();</script></html>'''
    text = page.replace('__DATA__', payload)
    (out / 'index.html').write_text(text, encoding='utf-8')
    (out / 'page_script.js').write_text(text.split('<script>', 1)[1].split('</script>', 1)[0], encoding='utf-8')
    preview = Image.new('RGB', (1320, 2 * 480), 'white')
    for i, r in enumerate(gallery[:2]):
        for col, key in enumerate([None, 'original_ppcam', 'latest_qwen_psam']):
            with Image.open(out / r['image']) as im:
                im = im.convert('RGB')
            draw = ImageDraw.Draw(im)
            if key:
                for b in r[key]['predictions']:
                    draw.rectangle(b['xyxy'], outline='#E69F00', width=3)
            preview.paste(im, (col * 440, i * 480))
            ImageDraw.Draw(preview).text((col * 440 + 4, i * 480 + 445), key or 'original image', fill='black')
    preview.save(out / 'preview.png')
    for name in ['original_ppcam', 'latest_qwen_psam']:
        assert read(out / name / 'receipt.json')['status'] == 'PASS'
    write(out / 'completion_receipt.json', {'status': 'PASS', 'utc': utc(), 'real_images': 219,
          'original_model_forwards': read(out / 'original_ppcam/receipt.json')['counts'],
          'latest_head_forwards': read(out / 'latest_qwen_psam/receipt.json')['counts'],
          'new_optimizer_updates': 0, 'new_qwen_encoder_forwards': 0,
          'old_sources_and_checkpoints_unchanged': True, 'visual_review': 'PENDING',
          'outputs_sha256': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.suffix != '.log'}})
    print('REPORT ' + str(out / 'index.html'), flush=True)


def prepare():
    latest = Path(read(ROOT / 'latest_run.json')['path'])
    assert read(latest / 'supervisor_exit.json')['exit_code'] == 0
    assert read(latest / 'integrity_audit.json')['status'] == 'PASS'
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3
    old_lock = read(OLD / 'review/checkpoint_lock.json')
    inputs = {}
    for item in read(OLD / 'review/freeze.json')['files']:
        p = OLD / item['path']
        assert sha(p) == item['sha256'], str(p)
        inputs[str(p)] = item['sha256']
    old_cp = OLD / 'results/checkpoints/final.pt'
    assert sha(old_cp) == old_lock['checkpoints']['final']['sha256']
    inputs[str(old_cp)] = sha(old_cp)
    new_audit = read(latest / 'integrity_audit.json')['outputs']
    for rel, h in read(latest / 'source_binding.json').items():
        p = ROOT / rel
        assert sha(p) == h
        inputs[str(p)] = h
    new_cp = latest / 'residual_psam/real_best.pt'
    assert sha(new_cp) == new_audit.get('residual_psam/real_best.pt', new_audit.get('residual_psam\\real_best.pt'))
    inputs[str(new_cp)] = sha(new_cp)
    real = read(ROOT / 'data/real.json')
    with (OLD / 'data/train_5475.csv').open(encoding='utf-8-sig', newline='') as f:
        old_train_hashes = {r['image_sha256'] for r in csv.DictReader(f)}
    new_train_hashes = {r['image_sha256'] for r in real['rows'] if r['split'] == 'train'}
    manifest = []
    for dataset, rows in [('real_known', real['known_box_development']),
                          ('real_unboxed', [r for r in real['rows'] if r['split'] == 'test_unboxed'])]:
        for r in rows:
            h = sha(r['image'])
            assert h == r['image_sha256']
            inputs[r['image']] = h
            manifest.append({**r, 'dataset': dataset,
                'original_ppcam_training_exact_sha_overlap': h in old_train_hashes,
                'latest_real_training_exact_sha_overlap': h in new_train_hashes})
    assert len(manifest) == len({r['id'] for r in manifest}) == 219
    parity = read(OLD / 'results/maps_final/predictions.json')[0]
    for p in [OLD / 'results/maps_final/predictions.json', OLD / 'results/maps_final' / (parity['source_id']+'.npz'),
              Path(parity['image_path']), ROOT / 'data/real.json', OLD / 'data/train_5475.csv']:
        inputs[str(p)] = sha(p)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = latest / 'review' / ('real_ppcam_vs_qwen_' + stamp)
    out.mkdir(exist_ok=False)
    protocol = {'utc': utc(), 'latest_run': str(latest), 'original_root': str(OLD),
                'original_checkpoint': 'final100', 'latest_checkpoint': 'residual_psam/real_best.pt; validation-selected real epoch6',
                'original_single_box_rule': 'largest original component by pixel area; stable component-index tie',
                'original_threshold': .2, 'latest_threshold': .3,
                'prior_single_box_export': read(ROOT / 'review/latest_single_box.json')['path'],
                'input_sha256': inputs, 'script_sha256': sha(__file__),
                'max_wall_seconds': 2400, 'max_output_bytes': 512*1024**2,
                'planned_original_comparison_forwards': 219, 'planned_original_parity_forwards': 1,
                'planned_latest_head_images': 219, 'planned_new_qwen_encoder_forwards': 0,
                'optimization_updates': 0, 'device': 'CPU; CUDA hidden', 'classification_gates_boxes': False,
                'real_localization_f1': None, 'old_automations_or_training_resumed': False}
    write(out / 'protocol.json', protocol)
    write(out / 'manifest.json', manifest)
    print('COMPARISON ' + str(out), flush=True)
    return out


def launch():
    out = prepare()
    started = time.monotonic()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1')
    for stage in ['old', 'new', 'report']:
        with (out / (stage + '.log')).open('w', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--stage', stage, '--out', str(out)],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            write(out / (stage + '_launch.json'), {'pid': proc.pid, 'utc': utc(), 'device': 'cpu'})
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
                        if time.monotonic() - started > 2400:
                            raise RuntimeError('Comparison time budget')
                        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 512*1024**2:
                            raise RuntimeError('Comparison output budget')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=20)
                write(out / (stage + '_process_exit.json'), {'pid': proc.pid, 'exit_code': proc.returncode,
                      'durable_wait': True, 'utc': utc()})
        if code != 0:
            raise RuntimeError('Stage failed, source/error/counts preserved; no automatic retry: ' + str(out))
    write(out / 'supervisor_exit.json', {'exit_code': 0, 'utc': utc(), 'all_children_durably_waited': True})
    write(ROOT / 'review/latest_real_original_comparison.json', {'path': str(out), 'utc': utc()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['old', 'new', 'report'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.stage:
        {'old': old_worker, 'new': new_worker, 'report': build}[args.stage](args.out)
    else:
        launch()
