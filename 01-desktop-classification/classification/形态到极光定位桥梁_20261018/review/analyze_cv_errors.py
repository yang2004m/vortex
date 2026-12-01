"""Post-hoc descriptive error decomposition; never changes inference or selection.

Saved top-10 proposals only. Categories explain the fixed detector's numerical
failure modes relative to provided boxes; they do not identify shortcut causes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'error_analysis'
SCORE, IOU = .3, .5


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xy(box):
    return [box[k] for k in ('x1', 'y1', 'x2', 'y2')] if isinstance(box, dict) else box


def iou(a, b):
    a, b = xy(a), xy(b)
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


def gt_category(record, g):
    if g not in record['fn_gt_indices']:
        return 'matched_TP'
    gt = record['ground_truth_boxes_native'][g]
    proposals = record['top10_candidates_before_threshold_and_nms_native']
    good = [p for p in proposals if iou(p, gt) > IOU]
    if not good:
        return 'FN_no_good_box_among_saved_top10'
    if not any(p['score'] >= SCORE for p in good):
        return 'FN_good_top10_box_below_fixed_score'
    if not any(iou(p, gt) > IOU for p in record['predictions_native']):
        return 'FN_good_scored_proposal_removed_by_filtering'
    return 'FN_one_to_one_assignment_competition'


def fixture():
    gt = [0., 0., 10., 10.]
    p = dict(x1=0., y1=0., x2=10., y2=10., score=.2)
    r = dict(ground_truth_boxes_native=[gt], fn_gt_indices=[0],
             predictions_native=[], top10_candidates_before_threshold_and_nms_native=[])
    assert iou(gt, gt) == 1. and iou(gt, [20., 20., 30., 30.]) == 0.
    assert gt_category(r, 0) == 'FN_no_good_box_among_saved_top10'
    r['top10_candidates_before_threshold_and_nms_native'] = [p]
    assert gt_category(r, 0) == 'FN_good_top10_box_below_fixed_score'
    p['score'] = SCORE
    assert gt_category(r, 0) == 'FN_good_scored_proposal_removed_by_filtering'
    r['predictions_native'] = [p]
    assert gt_category(r, 0) == 'FN_one_to_one_assignment_competition'
    r['fn_gt_indices'] = []
    assert gt_category(r, 0) == 'matched_TP'
    print(json.dumps({'fixture': 'PASS', 'real_images_used': 0, 'optimizer_updates': 0}))


def run():
    cvdir = ROOT / 'results' / 'legacy39_cv'
    state = read(cvdir / 'status.json')
    if state.get('state') != 'complete' or state.get('completed_optimizer_updates') != 10800:
        raise RuntimeError('All predeclared CV updates must finish first; no partial result analysis output')
    summary = read(cvdir / 'summary.json')
    if summary.get('status') != 'complete':
        raise RuntimeError('Missing complete CV summary')
    rows, inputs, counts = [], [], Counter()
    seen = set()
    for fold in range(3):
        for seed in (26, 42, 2026):
            for arm in ('box_pretrained', 'geometry_pretrained'):
                directory = cvdir / f'fold_{fold}' / f'seed_{seed}' / 'evaluation' / 'test' / arm
                receipt = read(directory / 'complete.json')
                for item in receipt['files']:
                    if sha(item['path']) != item['sha256']:
                        raise RuntimeError('Evaluation artifact signature mismatch')
                s = read(directory / 'summary.json')
                infer = s['thresholds']
                if infer['score_threshold'] != SCORE or infer['iou_threshold'] != IOU:
                    raise RuntimeError('Fixed thresholds mismatch')
                for path in sorted(directory.glob('*.json')):
                    if path.name in ('summary.json', 'complete.json'):
                        continue
                    r = read(path)
                    key = (seed, arm, r['id'])
                    if key in seen:
                        raise RuntimeError('Non-OOF duplicate')
                    seen.add(key)
                    inputs.append({'path': str(path), 'sha256': sha(path)})
                    for g, gt in enumerate(r['ground_truth_boxes_native']):
                        proposals = r['top10_candidates_before_threshold_and_nms_native']
                        overlaps = [iou(p, gt) for p in proposals]
                        best = max(range(len(proposals)), key=lambda j: overlaps[j]) if proposals else None
                        category = gt_category(r, g)
                        best_iou = overlaps[best] if best is not None else 0.
                        saved = r['gt_region_scores'][g]['candidate_max_iou']
                        if not math.isclose(best_iou, saved, abs_tol=1e-8):
                            raise RuntimeError('Independent IoU disagrees with saved proposal diagnostic')
                        row = dict(fold=fold, seed=seed, arm=arm, image_id=r['id'],
                                   group_id=r['group_id'], gt_index=g, category=category,
                                   best_saved_top10_iou=best_iou,
                                   best_iou_proposal_score=proposals[best]['score'] if best is not None else None,
                                   gt_region_max_score=r['gt_region_scores'][g]['max_score'])
                        rows.append(row)
                        counts[(seed, arm, category)] += 1
    if len(seen) != 234 or len(rows) != 270:
        raise RuntimeError('Expected 234 image-arm-seed records and 270 GT-arm-seed rows')
    grouped = [dict(seed=k[0], arm=k[1], category=k[2], count=v) for k, v in sorted(counts.items())]
    for seed in (26, 42, 2026):
        for arm in ('box_pretrained', 'geometry_pretrained'):
            actual = Counter(r['category'] for r in rows if r['seed'] == seed and r['arm'] == arm)
            target = next(s for s in summary['seed_metrics'] if s['seed'] == seed and s['arm'] == arm)
            if sum(actual.values()) != 45 or actual['matched_TP'] != target['tp']:
                raise RuntimeError('Error decomposition disagrees with pooled TP/GT counts')
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [('gt_error_source.csv', rows), ('error_counts.csv', grouped)]:
        with (OUT / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    result = dict(status='complete', description='Post-hoc description of fixed saved predictions; no new selection',
                  limitations=['Only saved top-10 proposals, not every dense head output',
                               'Provided boxes are the reference; no new expert annotation claim',
                               'Failure category is not proof of shortcut or semantic mechanism',
                               'All39 images have provided positives; deployment negative false alarms untested'],
                  score_threshold=SCORE, strict_iou_threshold=IOU, ground_truth_rows=len(rows), counts=grouped,
                  script_sha256=sha(__file__), cv_binding_sha256=sha(cvdir / 'binding.json'),
                  cv_summary_sha256=sha(cvdir / 'summary.json'), prediction_inputs=inputs,
                  outputs=[{'path': str(OUT / n), 'sha256': sha(OUT / n)} for n in ('gt_error_source.csv', 'error_counts.csv')])
    (OUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'complete', 'gt_rows': len(rows), 'counts': grouped}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-fixture', action='store_true')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.check_fixture:
        fixture()
    elif args.run:
        run()
    else:
        parser.error('Choose --check-fixture or --run')
