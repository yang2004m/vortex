"""CPU-only evaluation of immutable human-review snapshot and saved final outputs."""
import collections
import csv
import hashlib
import html
import json
import math
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / 'review/100图冻结解冻对照_20261106_0600'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def csvwrite(p, rows):
    with Path(p).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def iou(a, b):
    if a is None or b is None:
        return 0.0
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return x * y / (aa + bb - x * y) if aa + bb - x * y > 0 else 0.0


def counts(gt, pred, threshold=.5):
    hit = gt is not None and pred is not None and iou(gt, pred) >= threshold
    return int(hit), int(pred is not None and not hit), int(gt is not None and not hit)


def ratio(a, b):
    return a / b if b else 0.0


def valid_box(b, w, h):
    return (isinstance(b, list) and len(b) == 4 and all(math.isfinite(x) for x in b)
            and 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h)


def selftest():
    a, b = [0., 0., 10., 10.], [20., 20., 30., 30.]
    assert iou(a, a) == 1 and iou(a, b) == 0
    assert counts(a, a) == (1, 0, 0)
    assert counts(a, b) == (0, 1, 1)
    assert counts(a, None) == (0, 0, 1)
    assert counts(None, b) == (0, 1, 0)
    assert counts(None, None) == (0, 0, 0)
    assert iou(a, [0., 0., 5., 10.]) == .5
    assert counts(a, [0., 0., 5., 10.]) == (1, 0, 0)


def main():
    selftest()
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = ROOT / 'review' / ('100张人工确认框_F1评估_' + stamp)
    out.mkdir(exist_ok=False)
    snap = out / 'annotation_snapshot'
    snap.mkdir()
    prediction_path = REVIEW / 'review_data.json'
    prediction_sha = sha(prediction_path)
    shutil.copyfile(prediction_path, out / 'saved_final_predictions.json')
    data = json.loads((out / 'saved_final_predictions.json').read_text(encoding='utf-8'))
    images = {x['key']: x for x in data['images']}
    assert len(images) == 100 and len(data['models_data']) == 105
    annotations, inputs, y = {}, [], {}
    source_counts = collections.Counter()
    edited = 0
    exact_selected = 0
    for p in sorted((REVIEW / 'state/current').glob('*.json')):
        raw = p.read_bytes()
        a = json.loads(raw.decode('utf-8-sig'))
        key = a['image_key']
        assert key in images and key not in annotations
        assert a['status'] == 'accepted' and a['human_confirmed'] is True
        im = images[key]
        assert a['image_sha256'] == im['image_sha256']
        original = Path(im['original_path'])
        assert sha(original) == im['image_sha256'], str(original)
        assert a['width'] == im['width'] and a['height'] == im['height']
        assert a['label'] in (0, 1)
        if a['label']:
            assert valid_box(a['box'], a['width'], a['height']), key
        else:
            assert a.get('box') is None
        (snap / p.name).write_bytes(raw)
        annotations[key] = a
        y[key] = a['label']
        source = a.get('source') or {}
        source_counts[source.get('job', 'unspecified')] += 1
        edited += int(a.get('manually_adjusted', False))
        pb = source.get('predicted_boxes') or []
        exact_selected += int(bool(pb) and a.get('box') == pb[0]['xyxy'])
        inputs.append({'key': key, 'annotation_file': p.name, 'annotation_sha256': hashlib.sha256(raw).hexdigest(),
                       'original_image_sha256': im['image_sha256']})
    assert set(annotations) == set(images)
    inputs.sort(key=lambda r: r['key'])
    save(out / 'input_manifest.json', inputs)
    policy = {
        'scope': 'All 105 saved final models (96 historical + 9 frozen/unfrozen); 100 human-confirmed images',
        'classification': 'sigmoid(logit)>=0.5, equivalently logit>=0; original labels 0/1; zero_division=0',
        'classification_macro': 'Fixed labels [0,1], includes zero-support class; supplementary, not primary on positive-only data',
        'localization': 'Saved first-valid single box, original objectness threshold 0.3; no classifier gating; no new decoding',
        'localization_match': 'continuous original-image xyxy IoU>=0.5, at most one GT and one prediction',
        'localization_wrong_box': 'Unmatched prediction counts FP; unmatched GT counts FN; a wrong box on positive counts both',
        'localization_supplementary_iou_thresholds': [0.3, 0.7],
        'empty_outputs': 'Preserved; FN on positive; mean IoU includes empty as zero',
        'weight_selection': 'Fixed final; no model or threshold selection in evaluation',
        'new_optimizer_updates': 0, 'new_encoder_forwards': 0, 'new_head_forwards': 0,
        'classifier_untrained': 'CLASS0 raw classification metrics computed but excluded from primary trained-classifier ranking',
        'evaluation_ground_truth': 'One user-selected main target per image; candidate-assisted, post-hoc, not blind independent benchmark',
    }
    save(out / 'evaluation_policy.json', policy)
    provenance = {'images': len(y), 'class_support': dict(collections.Counter(y.values())),
                  'source_job_counts': dict(source_counts), 'manually_adjusted': edited,
                  'exactly_equal_to_selected_candidate': exact_selected,
                  'frame_name_training_overlap': sum(bool(im.get('frame_name_training_overlap')) for im in images.values()),
                  'latest_reviewed_china': max(a.get('reviewed_china', '') for a in annotations.values())}
    save(out / 'annotation_provenance.json', provenance)
    rows, per_image, per_class = [], [], []
    keys = sorted(images)
    truth = [y[k] for k in keys]
    for model in data['models_data']:
        records = {r['key']: r for r in model['records']}
        assert len(records) == 100 and set(records) == set(images)
        predicted = []
        loc_counts = {t: [0, 0, 0] for t in (.3, .5, .7)}
        ious = []
        empty = 0
        class_untrained = not model['classifier_trained']
        for key in keys:
            r, a = records[key], annotations[key]
            logit = float(r['classification_logit'])
            assert math.isfinite(logit)
            pred_label = int(logit >= 0)
            predicted.append(pred_label)
            boxes = r['predictions']
            assert len(boxes) <= 1
            box = boxes[0]['xyxy'] if boxes else None
            score = float(boxes[0]['score']) if boxes else None
            if box is not None:
                assert valid_box(box, a['width'], a['height']), (model['job'], key, box)
                assert math.isfinite(score) and score >= .3 - 1e-7
            else:
                empty += 1
            gt = a.get('box') if a['label'] else None
            ov = iou(gt, box)
            if gt is not None:
                ious.append(ov)
            for threshold in loc_counts:
                c = counts(gt, box, threshold)
                loc_counts[threshold] = [x + z for x, z in zip(loc_counts[threshold], c)]
            tp, fp, fn = counts(gt, box)
            prob = 1. / (1. + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1. + math.exp(logit))
            per_image.append({'configuration': model['id'], 'job': model['job'], 'seed': model['seed'],
                'image_key': key, 'filename': a['filename'], 'true_label': a['label'],
                'classification_logit': logit, 'positive_probability': prob, 'predicted_label': pred_label,
                'classifier_trained': not class_untrained,
                'ground_truth_xyxy': json.dumps(gt), 'prediction_xyxy': json.dumps(box),
                'objectness_score': score, 'iou': ov, 'localization_tp_iou50': tp,
                'localization_fp_iou50': fp, 'localization_fn_iou50': fn,
                'annotation_source_job': (a.get('source') or {}).get('job', 'unspecified'),
                'annotation_manually_adjusted': a.get('manually_adjusted', False)})
        report = classification_report(truth, predicted, labels=[0, 1], output_dict=True, zero_division=0)
        tn, fp_c, fn_c, tp_c = confusion_matrix(truth, predicted, labels=[0, 1]).ravel().tolist()
        independent_positive_f1 = ratio(2 * tp_c, 2 * tp_c + fp_c + fn_c)
        assert abs(independent_positive_f1 - report['1']['f1-score']) < 1e-12
        tp, fp, fn = loc_counts[.5]
        row = {'configuration': model['id'], 'job': model['job'], 'seed': model['seed'],
               'classifier_trained': not class_untrained, 'images': 100,
               'localization_f1_iou50': ratio(2 * tp, 2 * tp + fp + fn),
               'localization_precision_iou50': ratio(tp, tp + fp), 'localization_recall_iou50': ratio(tp, tp + fn),
               'localization_tp': tp, 'localization_fp': fp, 'localization_fn': fn,
               'empty_box_count': empty, 'mean_iou_all_positives_empty_zero': statistics.mean(ious) if ious else 0.,
               'classification_positive_f1': independent_positive_f1,
               'classification_positive_precision': report['1']['precision'], 'classification_positive_recall': report['1']['recall'],
               'classification_macro_f1_labels_0_1': report['macro avg']['f1-score'],
               'classification_weighted_f1': report['weighted avg']['f1-score'],
               'classification_micro_f1': f1_score(truth, predicted, labels=[0, 1], average='micro', zero_division=0),
               'classification_accuracy': ratio(tp_c + tn, 100),
               'classification_tn': tn, 'classification_fp': fp_c, 'classification_fn': fn_c, 'classification_tp': tp_c,
               'support_class_0': truth.count(0), 'support_class_1': truth.count(1),
               'annotations_selected_from_this_job': source_counts[model['job']]}
        for threshold in (.3, .7):
            ct, cf, cn = loc_counts[threshold]
            row['localization_f1_iou' + str(round(threshold * 100))] = ratio(2 * ct, 2 * ct + cf + cn)
        # On one-positive/one-box tasks F1 must equal 2*matched/(GT_count+box_count).
        assert abs(row['localization_f1_iou50'] - ratio(2 * tp, sum(truth) + 100 - empty)) < 1e-12
        rows.append(row)
        for cls in ('0', '1'):
            per_class.append({'configuration': model['id'], 'job': model['job'], 'seed': model['seed'],
                              'classifier_trained': not class_untrained, 'class': int(cls), **report[cls]})
    csvwrite(out / '所有105模型_F1.csv', rows)
    csvwrite(out / '所有105模型_逐类分类指标.csv', per_class)
    csvwrite(out / '全部10500条逐图评估.csv', per_image)
    save(out / 'all_model_metrics.json', rows)
    summaries = []
    grouped = collections.defaultdict(list)
    for r in rows:
        grouped[r['configuration']].append(r)
    metric_keys = ['localization_f1_iou50', 'localization_precision_iou50', 'localization_recall_iou50',
                   'mean_iou_all_positives_empty_zero', 'classification_positive_f1',
                   'classification_macro_f1_labels_0_1', 'classification_micro_f1', 'classification_accuracy',
                   'localization_f1_iou30', 'localization_f1_iou70']
    for config, group in grouped.items():
        assert sorted(r['seed'] for r in group) == [26, 27, 28]
        s = {'configuration': config, 'models': 3, 'classifier_trained': group[0]['classifier_trained']}
        for field in metric_keys:
            vals = [r[field] for r in group]
            s[field + '_mean'] = statistics.mean(vals)
            s[field + '_sample_sd'] = statistics.stdev(vals)
        summaries.append(s)
    summaries.sort(key=lambda r: -r['localization_f1_iou50_mean'])
    csvwrite(out / '35种配置_三种子汇总.csv', summaries)
    save(out / 'configuration_summary.json', summaries)
    provenance_text = '；'.join(f'{k}：{v}张' for k, v in sorted(source_counts.items()))
    limitations = [
        '100张全部为正例：分类主列是正类F1；不能评估负例误报、特异性或完整二分类能力。固定[0,1]宏F1包含support=0的负类且zero_division=0，因此仅作为附表口径。',
        '标注由人工选择/编辑已有模型候选得到。与被选模型存在相关性，成绩反映本批人工确认框的一致程度，不能视作独立盲测或据此证明某模型普遍优于其他模型。',
        '每图仅评估一个人工确定的主要涡旋；不代表图中所有目标均已穷尽标注。',
        'CLASS0三模型的分类头未训练：仍列出原始分类输出的指标，但不参与训练过分类头的主排名。',
        '24张有既有记录的训练帧名重叠，且旧B11与新U0执行精度/缓存方式不同；不得将所有差异归因于解冻。',
    ]
    lines = ['# 100张人工确认框：全部105个模型F1评估', '',
             f'生成时间：{datetime.now().astimezone().isoformat()}。105个固定final模型，100张同SHA原图，共10500条逐图记录。', '',
             '定位主指标：IoU≥0.5，原阈值0.3的first-valid单框；错误位置同时计FP和FN，空框保留并计FN。不以分类结果过滤定位框。',
             '分类：原始logit≥0判为1，无新阈值搜索；逐图与人工标签核对。', '',
             '标注来源：' + provenance_text + '。',
             f'人工调整标志为真的有{edited}张；与所选候选坐标完全相同的有{exact_selected}张。', '',
             '## 35种配置（三种子均值±样本标准差，单位%）', '',
             '|配置|定位F1@0.5|分类正类F1|分类头已训练|', '|---|---:|---:|---|']
    for s in summaries:
        def fmt(k):
            return f"{s[k+'_mean']*100:.2f} ± {s[k+'_sample_sd']*100:.2f}"
        lines.append(f"|{s['configuration']}|{fmt('localization_f1_iou50')}|{fmt('classification_positive_f1')}|{'是' if s['classifier_trained'] else '否，仅诊断'}|")
    lines += ['', '## 解释限制', ''] + ['- ' + l for l in limitations]
    lines += ['', '## 文件与复核', '',
              '- 所有105模型_F1.csv：每个模型的定位TP/FP/FN、precision/recall/F1，分类混淆矩阵和各平均方式。',
              '- 所有105模型_逐类分类指标.csv：类别0/1的precision、recall、F1、support。',
              '- 全部10500条逐图评估.csv：人工框、原预测框、IoU、空框和分类原始logit。',
              '- annotation_snapshot：本次使用的100份人工标注不可变副本；原标注不修改。',
              '- evaluation_policy.json、input_manifest.json和completion_receipt.json：口径、SHA及计数。',
              '- 新增优化0、编码前向0、任务头前向0。仅CPU对已保存输出统计。',
              '- IoU手算边界案例及空框/错框计数通过；分类F1与sklearn及独立混淆矩阵公式一致。']
    (out / 'F1评估报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    head = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>100张人工确认框 · 全模型F1</title><style>body{font:16px system-ui;max-width:1320px;margin:28px auto;padding:0 20px;color:#182638}h1{font-size:26px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #dde2ea;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf2f8;cursor:pointer;position:sticky;top:0}.note{background:#fff5d9;border-left:4px solid #dfa80b;padding:14px;line-height:1.7}a{color:#245c9d}.dim{color:#777}details{margin:18px 0}tr:hover{background:#f0f6fc}</style>'
    page = [head, '<h1>100张人工确认框 · 105个模型F1</h1>', '<p>35种配置 × 3种子；10500条固定final预测。定位 IoU≥0.5；原单框阈值0.3；不重新训练或推理。</p>',
            '<div class="note">' + '<br>'.join(html.escape(x) for x in limitations[:3]) + '<br><b>候选框来源：</b>' + html.escape(provenance_text) + f'。{exact_selected}张与被选候选坐标完全相同。</div>',
            '<p><a href="所有105模型_F1.csv">105模型CSV</a> · <a href="35种配置_三种子汇总.csv">35配置CSV</a> · <a href="全部10500条逐图评估.csv">逐图IoU与分类记录</a> · <a href="F1评估报告.md">完整说明</a></p>',
            '<h2>配置汇总（均值 ± 样本标准差，%）</h2><table><thead><tr><th>配置</th><th>定位F1@0.5</th><th>分类正类F1</th><th>平均IoU</th><th>分类头</th></tr></thead><tbody>']
    for s in summaries:
        cells = [html.escape(s['configuration'])]
        for k in ('localization_f1_iou50', 'classification_positive_f1', 'mean_iou_all_positives_empty_zero'):
            cells.append(f"{s[k+'_mean']*100:.2f} ± {s[k+'_sample_sd']*100:.2f}")
        cells.append('已训练' if s['classifier_trained'] else '未训练，仅诊断')
        page.append('<tr>' + ''.join('<td>'+c+'</td>' for c in cells) + '</tr>')
    page.append('</tbody></table><h2>全部105个模型（%）</h2><p>点击表头可排序。TP/FP/FN为定位计数。空输出已计入。</p><table><thead><tr>')
    page.append(''.join('<th>'+h+'</th>' for h in ['模型', '定位F1', '分类正类F1', 'TP', 'FP', 'FN', '空框', '框源自本模型的标注数', '分类头']))
    page.append('</tr></thead><tbody>')
    for r in sorted(rows, key=lambda r: -r['localization_f1_iou50']):
        cells = [r['job'], f"{r['localization_f1_iou50']*100:.2f}", f"{r['classification_positive_f1']*100:.2f}", str(r['localization_tp']), str(r['localization_fp']), str(r['localization_fn']), str(r['empty_box_count']), str(r['annotations_selected_from_this_job']), '已训练' if r['classifier_trained'] else '未训练']
        page.append('<tr>' + ''.join('<td>'+html.escape(c)+'</td>' for c in cells) + '</tr>')
    page.append('</tbody></table><p>分类负类support=0；其他平均方式及逐类指标见CSV。CLASS0分类头未训练。辅助IoU0.3/0.7结果仅供描述，不用于改阈值。</p><script>document.querySelectorAll("th").forEach(th=>th.onclick=()=>{const t=th.closest("table"),b=t.tBodies[0],i=[...th.parentNode.children].indexOf(th);th.asc=!th.asc;[...b.rows].sort((a,c)=>{let x=a.cells[i].innerText,y=c.cells[i].innerText;return (th.asc?1:-1)*(!isNaN(parseFloat(x))&&!isNaN(parseFloat(y))?parseFloat(x)-parseFloat(y):x.localeCompare(y));}).forEach(r=>b.appendChild(r));});</script></html>')
    (out / 'index.html').write_text(''.join(page), encoding='utf-8')
    shutil.copyfile(__file__, out / Path(__file__).name)
    # Confirm annotations and prediction file did not change during evaluation.
    for item in inputs:
        assert sha(REVIEW / 'state/current' / item['annotation_file']) == item['annotation_sha256']
    assert sha(prediction_path) == prediction_sha
    outputs = {str(p.relative_to(out)).replace('\\', '/'): sha(p) for p in out.rglob('*') if p.is_file()}
    receipt = {'status': 'PASS', 'completed_utc': datetime.now(timezone.utc).isoformat(),
               'output_directory': str(out), 'models': 105, 'configurations': 35, 'images': 100,
               'prediction_records': len(per_image), 'class_support': provenance['class_support'],
               'prediction_input_sha256': prediction_sha, 'new_optimizer_updates': 0,
               'new_encoder_forwards': 0, 'new_head_forwards': 0, 'input_snapshot_stable': True,
               'selftests': 'PASS: IoU boundary, correct/wrong/empty boxes; sklearn and independent confusion formulas',
               'files_sha256': outputs}
    save(out / 'completion_receipt.json', receipt)
    print(json.dumps({'status': 'PASS', 'output': str(out), 'provenance': provenance,
                      'top_configurations': summaries[:8],
                      'core': [s for s in summaries if s['configuration'] in ('B11', 'U0', 'U3', 'U6')]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
