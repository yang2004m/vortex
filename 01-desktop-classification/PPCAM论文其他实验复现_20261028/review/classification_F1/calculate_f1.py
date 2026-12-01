"""CPU-only post-hoc classification F1 from saved raw predictions; no model imports."""
import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TZ = timezone(timedelta(hours=8))
VAL_SHA = '8b742f85243e1c402c678c0068ec7e07f139b68739fd893547dfcb4fb5ffb7a0'
TRAIN_SHA = 'dd05321f276727adfd9252e1709b9e738bf44b14ecd74fbf5f89eccfe328073f'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(path):
    with path.open('rb') as f:
        size = path.stat().st_size
        data = f.read(size)
    assert len(data) == size
    return data, {'path': str(path), 'prefix_bytes': size, 'prefix_sha256': digest(data)}


def jsonl_snapshot(path):
    data, receipt = snapshot(path)
    lines = data.splitlines(keepends=True)
    discarded_tail = bool(lines and not lines[-1].endswith(b'\n'))
    if discarded_tail:
        lines.pop()
    records = [json.loads(line) for line in lines if line.strip()]
    receipt.update(complete_json_records=len(records), incomplete_final_line_ignored=discarded_tail)
    return records, receipt


def manifest(path, expected_sha):
    data, receipt = snapshot(path)
    assert digest(data) == expected_sha, f'Manifest SHA mismatch: {path}'
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')))), receipt


def metrics(records, rows, expected_accuracy):
    assert len(records) == len(rows)
    ids = [r['source_id'] for r in records]
    assert ids == [r['source_id'] for r in rows] and len(set(ids)) == len(ids)
    y = np.asarray([int(r['label']) for r in records], dtype=np.int64)
    assert y.tolist() == [int(r['class_label']) for r in rows]
    logits = np.asarray([r['logits'] for r in records], dtype=np.float64)
    assert logits.shape == (len(rows), 2) and np.isfinite(logits).all()
    pred = logits.argmax(axis=1)
    assert pred.tolist() == [int(r['prediction']) for r in records]
    assert set(y.tolist()) <= {0, 1}
    cm = np.zeros((2, 2), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    accuracy = float(np.trace(cm) / len(rows))
    assert abs(accuracy - float(expected_accuracy)) < 1e-12
    classes = []
    for k in range(2):
        tp = int(cm[k, k]); support = int(cm[k].sum()); predicted = int(cm[:, k].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        # 2*TP/(2*TP+FP+FN), pooled across the full set; zero_division=0.
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        classes.append({'label': k, 'support': support, 'precision': precision, 'recall': recall, 'F1': f1})
    # Cross-check harmonic-mean and count definitions without changing predictions.
    for c in classes:
        p, r = c['precision'], c['recall']
        assert abs(c['F1'] - (2*p*r/(p+r) if p+r else 0.0)) < 1e-12
    return {'n': len(rows), 'correct': int(np.trace(cm)), 'accuracy': accuracy,
            'confusion_matrix_true_rows_predicted_columns_labels_0_1': cm.tolist(),
            'per_class': classes, 'macro_F1': sum(c['F1'] for c in classes)/2,
            'weighted_F1': sum(c['F1']*c['support'] for c in classes)/len(rows),
            'micro_F1': accuracy, 'class1_binary_F1': classes[1]['F1']}


def calculate_method(name, folder, out):
    journal = folder/'results/events.jsonl'
    if not journal.exists():
        return {'method': name, 'state': 'PENDING_FORMAL_RUN', 'new_model_forwards': 0, 'new_optimizer_updates': 0}
    events, event_receipt = jsonl_snapshot(journal)
    epochs = [e for e in events if e.get('event') == 'epoch_complete']
    assert [e['epoch'] for e in epochs] == list(range(1, len(epochs)+1))
    if not epochs:
        return {'method': name, 'state': 'PENDING_FIRST_COMPLETE_EPOCH'}
    rows, val_receipt = manifest(folder/'data/validation_edited603.csv', VAL_SHA)
    assert len(rows) == 603
    raw, raw_receipt = jsonl_snapshot(folder/'results/validation_predictions.jsonl')
    grouped = defaultdict(list)
    for r in raw:
        if int(r['epoch']) <= len(epochs):
            grouped[int(r['epoch'])].append(r)
    all_metrics = []
    for e in epochs:
        m = metrics(grouped[e['epoch']], rows, e['validation']['accuracy_existing_image_labels'])
        all_metrics.append({'method': name, 'epoch': e['epoch'], 'actual_optimizer_updates': e['actual_optimizer_updates'],
                            'AMP_skips': e['AMP_skips'], 'train_CE': e['train_CE'],
                            'validation_CE': e['validation']['legacy_batch_weighted_CE'], **m})
    latest = epochs[-1]['epoch']; selected = epochs[-1]['best_epoch']
    selected_rows = []
    fields = ['method', 'epoch', 'actual_optimizer_updates', 'AMP_skips', 'train_CE', 'validation_CE',
              'n', 'correct', 'accuracy', 'macro_F1', 'weighted_F1', 'micro_F1', 'class1_binary_F1',
              'class0_precision', 'class0_recall', 'class0_F1', 'class0_support',
              'class1_precision', 'class1_recall', 'class1_F1', 'class1_support', 'confusion_matrix']
    path = out/f'{name}_validation_every_epoch_F1.csv'
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for m in all_metrics:
            flat = {k: m[k] for k in fields if k in m}
            for c in m['per_class']:
                for key in ['precision', 'recall', 'F1', 'support']:
                    flat[f"class{c['label']}_{key}"] = c[key]
            flat['confusion_matrix'] = json.dumps(m['confusion_matrix_true_rows_predicted_columns_labels_0_1'])
            writer.writerow(flat)
    for ep in sorted({latest, selected}):
        selected_rows.extend(grouped[ep])
    raw_path = out/f'{name}_reported_epochs_raw_predictions.jsonl'
    raw_path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected_rows), encoding='utf-8')
    sources = {'events': event_receipt, 'validation_predictions': raw_receipt, 'validation_manifest': val_receipt,
               'protocol_sha256': digest((folder/'protocol.json').read_bytes()),
               'reported_raw_subset_sha256': digest(raw_path.read_bytes()), 'per_epoch_csv_sha256': digest(path.read_bytes())}
    result = {'method': name, 'state': 'FINAL100_METRICS' if latest == 100 else 'CURRENT_COMPLETE_EPOCH_NOT_FINAL',
              'latest_complete_epoch': latest, 'latest_validation': all_metrics[-1],
              'accuracy_selected_epoch': selected, 'accuracy_selected_validation': all_metrics[selected-1],
              'selection_unchanged': 'maximum validation accuracy, earlier tie; no F1 reselection',
              'new_model_forwards': 0, 'new_optimizer_updates': 0, 'sources': sources}
    completion = folder/'review/completion_receipt.json'
    if completion.exists():
        result['prior_technical_completion_receipt_sha256'] = digest(completion.read_bytes())
    final_train = folder/'results/final_training_predictions.jsonl'
    if latest == 100 and final_train.exists():
        train_rows, train_receipt = manifest(folder/'data/train_5475.csv', TRAIN_SHA)
        train_raw, train_raw_receipt = jsonl_snapshot(final_train)
        # An in-progress final evaluation is recorded as pending until all5475 rows exist.
        if len(train_raw) == len(train_rows) == 5475:
            train_accuracy = sum(r['prediction'] == r['label'] for r in train_raw)/5475
            result['final_unaugmented_training'] = metrics(train_raw, train_rows, train_accuracy)
            sources.update(final_training_predictions=train_raw_receipt, train_manifest=train_receipt)
        else:
            result['final_unaugmented_training_state'] = 'PENDING_COMPLETE_SAVED_PREDICTIONS'
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--methods', nargs='+', choices=['PPCAM','CAM','BCAM','TSCAM','CATR'], default=['PPCAM','CAM','BCAM','TSCAM','CATR'])
    args = parser.parse_args()
    stamp = datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')
    out = ROOT/'review/classification_F1'/f'run_{stamp}'; out.mkdir(parents=True, exist_ok=False)
    methods = []
    for name in args.methods:
        folder = ROOT.parent/'PPCAM原方案复现_20261027' if name == 'PPCAM' else ROOT/name
        methods.append(calculate_method(name, folder, out))
    result = {'created_at': datetime.now(TZ).isoformat(), 'metric_scope': 'classification only',
              'primary_display': 'macro F1; also class0/class1, weighted and micro F1',
              'definition': 'pooled samples; argmax of saved raw two-class logits, no new threshold; zero_division=0',
              'validation_lineage': '603 fixed contrast1.05/brightness0.90 edits of training parents; not independent observations',
              'posthoc_metrics_do_not_change_frozen_training_protocol_or_selection': True,
              'localization_metrics_computed': False, 'source_code_sha256': digest(Path(__file__).read_bytes()), 'methods': methods}
    if 'PPCAM' in args.methods:
        result['PSAM_readout_variants'] = {'without_PSAM': 'reuse PPCAM classification metrics', 'with_PSAM': 'reuse identical PPCAM classification metrics',
            'supplementary_M0_M2_M3': 'same shared classifier; same classification F1', 'new_forwards': 0, 'new_updates': 0,
            'reason': 'localization readouts differ while locked weights and saved classification logits are identical'}
    (out/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines = ['# 各实验分类F1补充结果', '', 'F1从既有原始logits的argmax预测与固定类别标签逐图汇总；不新增模型前向或训练。主表展示宏平均F1，类别1F1另列。验证集603张为训练父图的固定修改图，不是独立泛化证据。', '',
             '| 方法 | 状态/轮次 | 验证accuracy | 宏平均F1 | 类别1 F1 | 加权F1 |', '|---|---|---:|---:|---:|---:|']
    for m in methods:
        if 'latest_validation' not in m:
            lines.append(f"| {m['method']} | 正式结果待产生 | — | — | — | — |")
            continue
        a=m['latest_validation']; label='最终' if m['latest_complete_epoch']==100 else '当前'
        lines.append(f"| {m['method']} | {label}第{a['epoch']}轮 | {a['accuracy']:.4%} | {a['macro_F1']:.4%} | {a['class1_binary_F1']:.4%} | {a['weighted_F1']:.4%} |")
    lines += ['', '验证accuracy选择权重保持原规则，不依据F1重新选轮次：', '', '| 方法 | 原选择轮次 | 宏平均F1 | 类别1 F1 |', '|---|---:|---:|---:|']
    for m in methods:
        if 'accuracy_selected_validation' in m:
            a=m['accuracy_selected_validation']; lines.append(f"| {m['method']} | {a['epoch']} | {a['macro_F1']:.4%} | {a['class1_binary_F1']:.4%} |")
    lines += ['', 'PSAM有／无及M0/M2/M3补充读出共用同一锁定分类输出，因此分类F1与同轮PPCAM完全相同，不另训练。', '',
              '所有完成轮次的每类precision/recall/F1、类别支持数、宏／加权／微平均F1和分类混淆矩阵见CSV；原始预测子集、源路径及SHA见metrics.json。类别编号沿用原manifest，不推断类别语义。这里只计算分类指标。', '',
              '结果完整性核验与框语义正确性仍是不同事项；后续方法补算相同口径，不改变冻结配置。']
    (out/'F1结果.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps({'output_directory': str(out), 'methods': [{k:m[k] for k in ['method','state','latest_complete_epoch','latest_validation'] if k in m} for m in methods]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
