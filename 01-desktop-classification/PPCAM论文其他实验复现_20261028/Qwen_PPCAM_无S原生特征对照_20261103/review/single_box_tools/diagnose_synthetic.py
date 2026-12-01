"""Post-hoc error diagnosis; no model loading, optimization, or threshold selection."""
import json
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import read, write, sha, utc
from metrics import iou


def main():
    run = Path(read(ROOT / 'latest_run.json')['path'])
    single = Path(read(ROOT / 'review/latest_single_box.json')['path'])
    out = run / 'review' / ('synthetic_diagnosis_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    inputs = {}

    def load(path):
        inputs[str(path)] = sha(path)
        return read(path)

    source = load(ROOT / 'data/source.json')['rows']
    splits = {}
    for split in ['train', 'validation', 'test']:
        rows = [r for r in source if r['split'] == split]
        boxes = np.array([r['boxes'][0] for r in rows if r['boxes']])
        sizes = boxes[:, 2:] - boxes[:, :2]
        splits[split] = {'images': len(rows), 'positive': len(boxes),
                         'parent_ids': sorted(set(r['parent_group_id'] for r in rows)),
                         'median_width': float(np.median(sizes[:, 0])),
                         'median_height': float(np.median(sizes[:, 1]))}
    result = {'splits': splits, 'arms': {}}
    for arm in ['direct', 'residual_psam']:
        history = load(run / arm / 'history.json')
        src = [h for h in history if h['phase'] == 'source']
        result['arms'][arm] = {'source_history': src, 'checkpoints': {}}
        for prefix in ['source', 'selected', 'final']:
            stem = f'{prefix}_synthetic_test'
            records = load(single / arm / f'{stem}_predictions.json')
            metric = load(single / arm / f'{stem}_metrics.json')
            raw_path = run / arm / f'{stem}_raw.npz'
            inputs[str(raw_path)] = sha(raw_path)
            counts = Counter()
            wrong = []
            with np.load(raw_path) as raw:
                for i, r in enumerate(records):
                    pred, gt = r['predictions'], r['known_boxes']
                    if not gt:
                        counts['negative_images'] += 1
                        counts['negative_with_box'] += bool(pred)
                        continue
                    counts['positive_images'] += 1
                    if not pred:
                        counts['positive_no_box'] += 1
                        continue
                    g, b = np.array(gt[0]), np.array(pred[0]['xyxy'])
                    overlap = float(iou([b], [g])[0, 0])
                    if overlap >= .5:
                        counts['positive_match'] += 1
                        continue
                    counts['positive_wrong_box'] += 1
                    center = (g[:2] + g[2:]) / 2
                    ix, iy = [min(13, int(v * 14 / 440)) for v in center]
                    oracle = np.clip(raw['boxes'][i, iy, ix], 0, 1) * 440
                    wrong.append({'id': r['id'], 'iou': overlap,
                                  'center_error_pixels': float(np.linalg.norm((b[:2] + b[2:]) / 2 - center)),
                                  'width_ratio': float((b[2] - b[0]) / (g[2] - g[0])),
                                  'height_ratio': float((b[3] - b[1]) / (g[3] - g[1])),
                                  'oracle_gt_cell_iou': float(iou([oracle], [g])[0, 0])})
            result['arms'][arm]['checkpoints'][prefix] = {
                'single_box_metrics': metric['localization'], 'counts': dict(counts),
                'wrong_boxes': wrong,
                'wrong_iou_between_03_and_05': sum(.3 <= r['iou'] < .5 for r in wrong),
                'wrong_median_center_error_pixels': float(np.median([r['center_error_pixels'] for r in wrong])),
                'wrong_median_width_ratio': float(np.median([r['width_ratio'] for r in wrong])),
                'wrong_median_height_ratio': float(np.median([r['height_ratio'] for r in wrong]))}
    write(out / 'diagnosis.json', result)
    lines = ['# 合成定位F1诊断', '',
             '仅用已保存预测和日志做CPU事后统计；没有重新训练、模型前向、选阈值或选权重。测试集错误分析用于解释本次结果，后续超参数选择必须使用训练/验证数据。', '',
             '| 模型 | 纯合成选择权重单框F1 | 真实微调选择权重单框F1 | 真实最后一轮单框F1 |',
             '|---|---:|---:|---:|']
    for arm, a in result['arms'].items():
        fs = [a['checkpoints'][p]['single_box_metrics']['f1'] for p in ['source', 'selected', 'final']]
        lines.append('| ' + arm + ' | ' + ' | '.join(f'{f:.4%}' for f in fs) + ' |')
    a = result['arms']['residual_psam']
    h = a['source_history']
    best = max(h, key=lambda x: (x['synthetic_validation']['f1'], x['synthetic_validation']['threshold'], -x['epoch']))
    lines += ['', f"PSAM训练20轮，每轮96次更新。学习率从1e-4余弦下降到1e-5。合成验证F1最好在第{best['epoch']}轮，为{best['synthetic_validation']['f1']:.4%}；第20轮为{h[-1]['synthetic_validation']['f1']:.4%}。这不支持仅靠增加轮数就必然改善验证定位。",
              '', f"训练目标存在性损失由{h[0]['loss_parts']['objectness']:.6f}下降至{h[-1]['loss_parts']['objectness']:.6f}；框回归损失由{h[0]['loss_parts']['box']:.6f}下降至{h[-1]['loss_parts']['box']:.6f}。现有程序没有训练集定位F1，不能仅凭这些损失严格区分训练集欠拟合和泛化问题。", '']
    for prefix in ['source', 'selected']:
        d = a['checkpoints'][prefix]
        lines.append(f"{prefix}：{json.dumps(d['counts'], ensure_ascii=False)}。错误框中{d['wrong_iou_between_03_and_05']}个IoU位于[0.3,0.5)，错误框宽/高与GT比值中位数为{d['wrong_median_width_ratio']:.4f}/{d['wrong_median_height_ratio']:.4f}，中心偏差中位数{d['wrong_median_center_error_pixels']:.2f}像素。该比值仅针对错误框子集，不代表所有预测框。")
    lines += ['', '训练/验证/测试父形态数为3/1/1，验证集不是训练集。验证和测试各仅一个父形态，评估容易受单一形态影响。', '',
              '现有结果支持：一部分主要误差是框范围偏小、IoU未达0.5；真实图像级适配后合成负图误检增多。它们不能仅凭日志归因为学习率，需受控对照。', '',
              '建议先增加训练集定位指标和64张固定小集过拟合检查，再在纯合成训练中比较3e-5/1e-4/3e-4与20/60轮预算；只用验证集选择，固定测试集。单框策略须训练前固定并用于验证选权重。不得按本测试集宽高误差直接乘常数扩框。']
    (out / '合成F1诊断.md').write_text('\n'.join(lines), encoding='utf-8')
    assert 'torch' not in sys.modules
    write(out / 'receipt.json', {'status': 'PASS', 'utc': utc(), 'source_run': str(run),
          'new_model_forwards': 0, 'new_optimization_updates': 0,
          'inputs_sha256': inputs, 'script_sha256': sha(__file__),
          'output_sha256': {p.name: sha(p) for p in out.iterdir() if p.is_file()}})
    print(str(out))


if __name__ == '__main__':
    main()
