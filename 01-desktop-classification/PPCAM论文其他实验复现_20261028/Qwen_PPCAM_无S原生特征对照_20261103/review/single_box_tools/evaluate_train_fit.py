"""Bounded CPU evaluation of frozen synthetic checkpoints, no optimization."""
import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import read, write, append, sha, utc, verify

ARMS = ['direct', 'residual_psam']
CHECKPOINTS = ['source_best', 'source_final']
SPLITS = ['train', 'validation']


def statistics(values):
    import numpy as np
    if not values:
        return None
    x = np.asarray(values, dtype=float)
    return {'count': len(values), 'mean': float(x.mean()), 'p10': float(np.quantile(x, .1)),
            'median': float(np.median(x)), 'p90': float(np.quantile(x, .9)),
            'min': float(x.min()), 'max': float(x.max())}


def summarize(raw, rows, predictions):
    import numpy as np
    from detection import evaluate
    from metrics import iou, classification
    from scipy.ndimage import maximum_filter
    counts = {'positive_images': 0, 'negative_images': 0, 'positive_no_box': 0,
              'negative_with_box': 0, 'positive_iou_below_05': 0,
              'positive_match_05': 0, 'positive_match_075': 0,
              'wrong_top1_but_gt_cell_matches_05': 0,
              'oracle_gt_cell_matches_05': 0, 'gt_centers_outside_valid_grid': 0}
    distributions = {k: [] for k in ['iou_all_positive_empty_as_zero', 'center_error_pixels',
        'center_error_over_gt_diagonal', 'width_ratio', 'height_ratio', 'absolute_log_width_ratio',
        'absolute_log_height_ratio', 'positive_max_objectness', 'negative_max_objectness', 'oracle_gt_cell_iou']}
    yy, xx = np.mgrid[:14, :14]
    valid = (xx - 6.5)**2 + (yy - 6.5)**2 < 6.9**2
    records = []
    for i, (r, pp) in enumerate(zip(rows, predictions)):
        assert len(pp) <= 1 and len(r['boxes']) <= 1
        positive = bool(r['boxes'])
        assert positive == bool(r['label'])
        counts['positive_images' if positive else 'negative_images'] += 1
        mx = float(raw['O'][i][valid].max())
        distributions['positive_max_objectness' if positive else 'negative_max_objectness'].append(mx)
        rec = {'id': r['id'], 'image': r['image'], 'label': r['label'], 'known_boxes': r['boxes'],
               'parent_group_id': r['parent_group_id'], 'predictions': pp,
               'max_objectness': mx, 'class_logit': float(raw['class_score'][i])}
        if not positive:
            counts['negative_with_box'] += bool(pp)
            rec['outcome'] = 'negative_false_detection' if pp else 'negative_no_detection'
        else:
            g = np.asarray(r['boxes'][0], dtype=float)
            center = (g[:2] + g[2:]) / 2
            gx, gy = [min(13, int(v / 440 * 14)) for v in center]
            counts['gt_centers_outside_valid_grid'] += not valid[gy, gx]
            oracle = np.clip(raw['boxes'][i, gy, gx], 0, 1) * 440
            oracle_iou = float(iou([oracle], [g])[0, 0])
            distributions['oracle_gt_cell_iou'].append(oracle_iou)
            counts['oracle_gt_cell_matches_05'] += oracle_iou >= .5
            rec['oracle_gt_cell_iou_DIAGNOSTIC_ONLY'] = oracle_iou
            overlap = 0.
            if not pp:
                counts['positive_no_box'] += 1
                rec['outcome'] = 'positive_no_detection'
            else:
                b = np.asarray(pp[0]['xyxy'], dtype=float)
                overlap = float(iou([b], [g])[0, 0])
                center_error = float(np.linalg.norm((b[:2] + b[2:]) / 2 - center))
                ratio = (b[2:] - b[:2]) / (g[2:] - g[:2])
                values = {'center_error_pixels': center_error,
                          'center_error_over_gt_diagonal': center_error / float(np.linalg.norm(g[2:] - g[:2])),
                          'width_ratio': float(ratio[0]), 'height_ratio': float(ratio[1]),
                          'absolute_log_width_ratio': float(abs(np.log(ratio[0]))),
                          'absolute_log_height_ratio': float(abs(np.log(ratio[1])))}
                rec.update(values)
                for k, v in values.items():
                    distributions[k].append(v)
                counts['positive_match_05'] += overlap >= .5
                counts['positive_match_075'] += overlap >= .75
                counts['positive_iou_below_05'] += overlap < .5
                counts['wrong_top1_but_gt_cell_matches_05'] += overlap < .5 and oracle_iou >= .5
                rec['outcome'] = 'positive_match_05' if overlap >= .5 else 'positive_wrong_box'
            distributions['iou_all_positive_empty_as_zero'].append(overlap)
            rec['iou'] = overlap
        records.append(rec)
    result = {'images': len(rows), 'counts': {k: int(v) for k, v in counts.items()},
              'localization_iou05': evaluate(predictions, rows),
              'classification': classification(raw['class_score'], [r['label'] for r in rows]),
              'distributions': {k: statistics(v) for k, v in distributions.items()},
              'geometry_distribution_scope': 'Positive images with an emitted prediction only; IoU distribution separately includes empty positives as zero.',
              'oracle_scope': 'GT cell is selected using ground truth for diagnosis only, not valid detection performance.'}
    tp = counts['positive_match_075']
    predicted = sum(bool(pp) for pp in predictions)
    npos = counts['positive_images']
    result['localization_iou075'] = {'tp': int(tp), 'fp': int(predicted - tp), 'fn': int(npos - tp),
        'precision': tp / max(1, predicted), 'recall': tp / max(1, npos),
        'f1': 2 * tp / max(1, predicted + npos)}
    assert result['localization_iou05']['tp'] == counts['positive_match_05']
    assert result['localization_iou05']['fn'] == npos - counts['positive_match_05']
    assert result['localization_iou05']['fp'] == counts['negative_with_box'] + counts['positive_iou_below_05']
    # Independently reconstruct peak score ordering without reading any GT.
    for a, dense, pp in zip(raw['O'], raw['boxes'], predictions):
        candidates = np.flatnonzero(((a >= maximum_filter(a, size=3, mode='constant', cval=-1)) &
                                     (a >= .3) & valid).flatten())
        candidates = sorted(candidates, key=lambda k: (-float(a.flat[k]), int(k)))
        candidates = [k for k in candidates if (np.clip(dense.reshape(-1, 4)[k], 0, 1)[2:] >
                      np.clip(dense.reshape(-1, 4)[k], 0, 1)[:2]).all()]
        assert bool(pp) == bool(candidates)
        if pp:
            assert pp[0]['grid_index'] == candidates[0]
    return result, records


def state_sha(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_report(out, rows, examples):
    from PIL import Image, ImageDraw
    (out / 'examples').mkdir()
    cards = []
    for key, recs in examples.items():
        errors = [r for r in recs if r['outcome'] in ['positive_no_detection', 'positive_wrong_box', 'negative_false_detection']]
        good = [r for r in recs if r['outcome'] == 'positive_match_05']
        for i, rec in enumerate(errors[:12] + good[:4]):
            with Image.open(rec['image']) as im:
                im = im.convert('RGB')
            assert im.size == (440, 440)
            d = ImageDraw.Draw(im)
            for b in rec['known_boxes']:
                d.rectangle(b, outline='#56B4E9', width=3)
            for b in rec['predictions']:
                d.rectangle(b['xyxy'], outline='#E69F00', width=3)
            path = 'examples/' + key + f'_{i:02}.jpg'
            im.save(out / path, quality=92)
            cards.append(f'<figure><figcaption>{html.escape(key)} · {html.escape(rec["id"])} · {rec["outcome"]} · IoU {rec.get("iou", 0):.3f}</figcaption><img loading="lazy" src="{path}"></figure>')
    table = '<table><tr><th>模型</th><th>权重</th><th>数据</th><th>选择轮次</th><th>F1@0.5</th><th>F1@0.75</th><th>平均IoU（含漏检0）</th><th>正图无框</th><th>负图出框</th><th>宽/高比中位数</th></tr>'
    for r in rows:
        values = [r['arm'], r['checkpoint'], r['split'], r['checkpoint_epoch'],
                  f"{r['f1_05']:.2%}", f"{r['f1_075']:.2%}", f"{r['mean_iou']:.4f}",
                  r['positive_no_box'], r['negative_with_box'], f"{r['width_ratio_median']:.3f}/{r['height_ratio_median']:.3f}"]
        table += '<tr>' + ''.join(f'<td>{v}</td>' for v in values) + '</tr>'
    table += '</table>'
    page = '''<!doctype html><meta charset="utf-8"><title>合成训练集拟合核查</title><style>body{font:17px system-ui;margin:25px;background:#f5f7f9;color:#182838}table{border-collapse:collapse;background:white}td,th{border:1px solid #aaa;padding:8px}section{display:flex;flex-wrap:wrap;gap:12px}figure{margin:12px 0;background:white;width:440px;padding:8px}img{width:100%}figcaption{font-size:14px;overflow-wrap:anywhere}</style>
<h1>现有合成权重：训练集拟合与验证泛化核查</h1><p>两个模型 × source_best/source_final × 1536训练图/384验证图。单框、原阈值0.3、原始缓存特征，CPU FP32评估。没有重新训练或Qwen编码；没有使用测试集选择任何参数。</p>
<p>训练集成绩仅检验拟合，不代表泛化。source_best原先按多框验证规则选择，本页只按统一单框规则重评，未重选权重或阈值。宽高/中心误差统计限于有预测的正图，IoU均值另将正图空输出记0。</p>''' + table + '<p>下方为各组合按固定原顺序选取的前12个错误和前4个正确样例，不代表总体比例。蓝框=合成标注；橙框=预测。其余所有预测和诊断见各子目录JSON/NPZ。</p><section>' + ''.join(cards) + '</section>'
    (out / 'index.html').write_text(page, encoding='utf-8')
    with (out / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'summary.json', rows)
    lines = ['# 合成训练集拟合核查', '',
             'CPU评估，无重新训练；单框、阈值0.3。训练1536张（768正/768负），验证384张（192正/192负）。', '',
             '|模型|权重|集合|F1@0.5|F1@0.75|正图平均IoU（含漏检0）|正图无框|负图出框|',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['arm']}|{r['checkpoint']}|{r['split']}|{r['f1_05']:.2%}|{r['f1_075']:.2%}|{r['mean_iou']:.4f}|{r['positive_no_box']}|{r['negative_with_box']}|")
    lines += ['', '每个子目录包含完整逐图预测、未经阈值筛选的模型原始输出、IoU0.5/0.75、中心偏差、归一化中心偏差、宽高比及绝对对数误差分布、正负目标分数分布、标注中心网格回归诊断。标注中心诊断不算正式定位成绩。', '',
              'source_best原训练按多框验证选择，当前只统一单框重评，不更改原选择。CPU/GPU浮点计算可有微小差异。模型状态前后哈希一致，源权重/代码哈希留存。']
    (out / '训练集拟合核查.md').write_text('\n'.join(lines), encoding='utf-8')


def worker(out):
    import numpy as np
    import torch
    from network import Model
    from geometry import dense_boxes_v1
    from detection import decode
    from worker import Loader
    out = Path(out)
    receipt = read(out / 'launch_receipt.json')
    run = Path(receipt['source_run'])
    cfg = read(run / 'config.json')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    source = read(ROOT / 'data/source.json')['rows']
    assert sum(r['split'] == 'train' for r in source) == 1536
    assert sum(r['split'] == 'train' and r['label'] for r in source) == 768
    counts = {'head_images_started': 0, 'head_images_completed': 0, 'head_forward_batches_started': 0,
              'head_forward_batches_completed': 0, 'qwen_encoder_forwards': 0, 'optimization_updates': 0}
    summary, examples = [], {}
    ld = Loader()
    write(out / 'worker_start.json', {'pid': os.getpid(), 'utc': utc(), 'device': 'cpu', 'counts': counts})
    try:
        for arm in ARMS:
            for cpname in CHECKPOINTS:
                path = run / arm / (cpname + '.pt')
                assert sha(path) == receipt['checkpoint_sha256'][path.relative_to(run).as_posix()]
                cp = torch.load(path, map_location='cpu', weights_only=False)
                m = Model(arm, cfg).cpu()
                m.load_state_dict(cp['model'], strict=True)
                m.eval()
                m.requires_grad_(False)
                before = state_sha(m)
                assert cp['state']['phase'] == 'source'
                epoch = cp['state']['epoch']
                del cp
                for split in SPLITS:
                    rows = [r for r in source if r['split'] == split]
                    key = f'{arm}_{cpname}_{split}'
                    target = out / key
                    target.mkdir()
                    arrays = {k: [] for k in ['P', 'O', 'boxes', 'class_score', 'presence_score', 'delta_ratio']}
                    with torch.inference_mode():
                        for start in range(0, len(rows), 8):
                            batch = rows[start:start + 8]
                            counts['head_images_started'] += len(batch)
                            counts['head_forward_batches_started'] += 1
                            append(out / 'journal.jsonl', {'event': 'batch_started', 'key': key,
                                   'start': start, 'images': len(batch), 'counts': counts.copy()})
                            o = m(ld(batch, torch.device('cpu')))
                            raw = {'P': o['P'], 'O': o['objectness'].sigmoid()[:, 0],
                                   'boxes': dense_boxes_v1(o['boxes']), **{k: o[k] for k in ['class_score', 'presence_score', 'delta_ratio']}}
                            for k, v in raw.items():
                                a = v.numpy()
                                assert np.isfinite(a).all()
                                arrays[k].append(a.copy())
                            counts['head_images_completed'] += len(batch)
                            counts['head_forward_batches_completed'] += 1
                            append(out / 'journal.jsonl', {'event': 'batch_completed', 'key': key,
                                   'start': start, 'images': len(batch), 'counts': counts.copy()})
                            if (start + len(batch)) % 256 == 0 or start + len(batch) == len(rows):
                                print(f'{key}: {start + len(batch)}/{len(rows)}; total head images {counts["head_images_completed"]}', flush=True)
                    raw = {k: np.concatenate(v) for k, v in arrays.items()}
                    predictions = decode(raw['O'], raw['boxes'], .3, {**cfg, 'max_detections': 1})
                    met, records = summarize(raw, rows, predictions)
                    met.update(arm=arm, checkpoint=cpname, checkpoint_epoch=epoch, split=split,
                               threshold=.3, max_detections=1, evaluation_device='cpu',
                               original_multibox_selection_preserved=True)
                    np.savez_compressed(target / 'raw.npz', **raw)
                    write(target / 'metrics.json', met)
                    write(target / 'predictions.json', records)
                    examples[key] = records
                    summary.append({'arm': arm, 'checkpoint': cpname, 'checkpoint_epoch': epoch, 'split': split,
                        'images': len(rows), 'f1_05': met['localization_iou05']['f1'],
                        'f1_075': met['localization_iou075']['f1'],
                        'mean_iou': met['distributions']['iou_all_positive_empty_as_zero']['mean'],
                        'center_error_median': met['distributions']['center_error_pixels']['median'],
                        'width_ratio_median': met['distributions']['width_ratio']['median'],
                        'height_ratio_median': met['distributions']['height_ratio']['median'],
                        'positive_no_box': met['counts']['positive_no_box'],
                        'negative_with_box': met['counts']['negative_with_box']})
                    print('METRIC ' + json.dumps(summary[-1]), flush=True)
                assert before == state_sha(m), 'Evaluation altered model state'
                write(out / f'{arm}_{cpname}_state_check.json', {'status': 'PASS', 'before_sha256': before,
                       'after_sha256': state_sha(m), 'gradients_enabled': False, 'model_training': m.training})
                del m
        assert counts['head_images_started'] == counts['head_images_completed'] == 7680
        assert counts['head_forward_batches_started'] == counts['head_forward_batches_completed'] == 960
        assert not torch.cuda.is_initialized()
        verify(read(run / 'source_binding.json'))
        for p, h in receipt['checkpoint_sha256'].items():
            assert sha(run / p) == h
        build_report(out, summary, examples)
        write(out / 'evaluated_feature_sha256.json', ld.seen)
        write(out / 'completion_receipt.json', {'status': 'PASS', 'utc': utc(), 'counts': counts,
              'training_weights_unchanged': True, 'model_states_unchanged': True, 'cuda_initialized': False,
              'no_parameter_or_threshold_selection': True, 'visual_review': 'PENDING',
              'output_sha256': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'worker.log'}})
        write(out / 'worker_exit.json', {'exit_code': 0, 'utc': utc(), 'counts': counts})
        print('REPORT ' + str(out / 'index.html'), flush=True)
    except BaseException:
        write(out / 'failure.json', {'utc': utc(), 'traceback': traceback.format_exc(), 'counts': counts})
        write(out / 'worker_exit.json', {'exit_code': 1, 'utc': utc(), 'counts': counts})
        raise


def launch():
    run = Path(read(ROOT / 'latest_run.json')['path'])
    assert run.resolve().is_relative_to((ROOT / 'runs').resolve())
    verify(read(run / 'source_binding.json'))
    assert read(run / 'integrity_audit.json')['status'] == 'PASS'
    end = read(run / 'supervisor_exit.json')
    assert end['exit_code'] == 0 and end['all_children_durably_waited']
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3
    assert sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) < 1.5 * 1024**3
    audit = read(run / 'integrity_audit.json')['outputs']
    hashes = {}
    for arm in ARMS:
        for cp in CHECKPOINTS:
            rel = f'{arm}/{cp}.pt'
            rel_win = str(Path(arm) / (cp + '.pt'))
            h = sha(run / rel)
            assert h == audit.get(rel, audit.get(rel_win))
            hashes[rel] = h
    out = run / 'review' / ('train_fit_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    write(out / 'launch_receipt.json', {'utc': utc(), 'source_run': str(run),
          'checkpoint_sha256': hashes, 'script_sha256': sha(__file__),
          'source_manifest_sha256': sha(ROOT / 'data/source.json'),
          'planned_head_images': 7680, 'planned_encoder_forwards': 0, 'planned_updates': 0,
          'device': 'cpu', 'max_wall_seconds': 1800, 'output_budget_mib': 256,
          'threshold': .3, 'max_detections': 1, 'test_images_evaluated': 0})
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1')
    started = time.monotonic()
    print('EVALUATION ' + str(out), flush=True)
    with (out / 'worker.log').open('w', encoding='utf-8') as log:
        proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', str(out)],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(out / 'process_launch.json', {'pid': proc.pid, 'utc': utc(), 'device': 'cpu'})
        try:
            with (out / 'worker.log').open(encoding='utf-8') as reader:
                while True:
                    try:
                        code = proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        code = None
                    text = reader.read()
                    if text:
                        print(text, end='', flush=True)
                    if code is not None:
                        break
                    if time.monotonic() - started > 1800:
                        raise RuntimeError('Evaluation time budget exceeded')
                    if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > 256 * 1024**2:
                        raise RuntimeError('Evaluation output budget exceeded')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
            write(out / 'process_exit.json', {'pid': proc.pid, 'exit_code': proc.returncode,
                  'durable_wait': True, 'utc': utc()})
    if code != 0:
        raise RuntimeError('Evaluation failed; history preserved, no automatic retry. ' + str(out))
    assert read(out / 'worker_exit.json')['exit_code'] == 0
    assert read(out / 'completion_receipt.json')['status'] == 'PASS'
    write(ROOT / 'review/latest_train_fit.json', {'path': str(out), 'utc': utc()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        launch()
