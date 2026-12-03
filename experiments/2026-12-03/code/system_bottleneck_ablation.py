"""Diagnose input, shortlist and score bottlenecks with frozen Qwen and DINO."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from aurora_qwen.adapters import Instruct, image_with_limit, loaded
from aurora_qwen.five_view_experiment import fit_head, read_frames
from aurora_qwen.prompts import Request
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import logits
from hybrid_b_prompt_rescue import calibrate, decide, measures
from qwen_candidate_review import FIXED_REQUEST, crop, full_image, request
from qwen_region_input_ablation import diagnostic_curves, from_cache, record_key, score_rows
from strict_date_recheck import batch_features, paired_stats


BUDGETS = (.03, .04, .05)
MODES = ('blank_overview', 'crop_only', 'wide_context', 'neighbour_candidates')
CROP_REQUEST = ('这是一张极光候选区域图，包含候选框和少量周边。只判断区域中央是否覆盖局部回卷的极光亮弧。'
                '核对卷头、返回亮段、暗区和连通性，区分普通折返、交叉亮弧和相邻亮带。')


def prepare(frames, item, mode, side):
    if mode == 'neighbour_candidates':
        return request(frames, item, None)
    image = full_image(frames[item['frame']]['path'])
    roi = crop(image, item['box'])
    if mode == 'crop_only':
        return Request([roi], ['candidate'], CROP_REQUEST, [], 1)
    if mode == 'blank_overview':
        overview = Image.new('RGB', image_with_limit(image, side).size, (127, 127, 127))
        return Request([overview, roi], ['full', 'candidate'], FIXED_REQUEST, [], 2)
    x1, y1, x2, y2 = item['box']
    px, py = round((x2 - x1) * .50), round((y2 - y1) * .50)
    wider = image.crop((max(0, x1 - px), max(0, y1 - py), min(image.width, x2 + px), min(image.height, y2 + py)))
    return Request([image, wider], ['full', 'candidate'], FIXED_REQUEST, [], 2)


def pool_inputs(source, top_k):
    result = []
    for raw, frame in zip(top_k, source, strict=True):
        if frame['id'] != raw['id']:
            raise ValueError('Candidate pool order changed')
        for rank, candidate in enumerate(raw['candidates'][:3], 1):
            if candidate['box'] != frame['candidate']['box']:
                result.append({'frame': frame['id'], 'box': candidate['box'], 'candidate': candidate, 'rank': rank})
    return result


def score_new(wrapper, state, frames, inputs, mode, out, batch):
    values = {}
    side = wrapper.cfg.models['image_side']
    for part, group in inputs.items():
        path = out / f'{part}-{mode}-scores.jsonl'
        keys = [record_key(r) for r in group]
        if path.exists():
            cached = read_jsonl(path)
            if [r['key'] for r in cached] != keys:
                raise ValueError(f'Unexpected cache keys {path}')
            values[part] = np.asarray([r['logit'] for r in cached])
            continue
        blocks = []
        for i in range(0, len(group), batch):
            items = group[i:i + batch]
            v = batch_features(wrapper, [prepare(frames, r, mode, side) for r in items])
            blocks.extend(logits(v, state))
            if i % (batch * 48) == 0 or i + batch >= len(group):
                print(f'Qwen {mode} {part} {len(blocks)}/{len(group)}', flush=True)
        write_jsonl(path, [{'key': key, 'logit': score} for key, score in zip(keys, blocks, strict=True)])
        values[part] = np.asarray(blocks)
    return values


def metric_rows(name, arms, out, reference, validation=None):
    report = {'test_posthoc_at_13_and_18': diagnostic_curves(arms['test'])}
    for budget in BUDGETS:
        _, threshold = calibrate(arms['val'] if validation is None else validation, budget)
        val, test = (decide(arms[p], threshold) for p in ('val', 'test'))
        tag = str(budget)
        report[tag] = {'threshold': threshold, 'val': measures(val, arms['val']), 'test': measures(test, arms['test'])}
        if budget == .05:
            report[tag]['paired_vs_locked_hybrid'] = paired_stats(reference, test)
        if validation is not None:
            report[tag]['calibration_rows'] = len(validation)
            report[tag]['calibration'] = measures(decide(validation, threshold), validation)
        write_jsonl(out / f'test-{name}-{budget}.jsonl', test)
    print(name, report['0.05']['test']['hits'], report['0.05']['test']['false_boxes'], flush=True)
    return report


def shortlist(rows, inputs, local_logits, norm, cutoff=None):
    stored = defaultdict(list)
    for item, review in zip(inputs, local_logits, strict=True):
        stored[item['frame']].append({**item['candidate'], 'local_logit': float(review)})
    result = []
    center, scale, weight, threshold = norm
    for frame in rows:
        active = cutoff is None or abs(frame['logit'] - threshold) <= cutoff
        pool = stored[frame['id']] if active else []
        optimal = frame['candidate']
        score = frame['logit']
        for candidate in pool:
            evidence = np.asarray([candidate['local_logit'], candidate['score'], frame['whole_logit']])
            proposal = float(((evidence - center) / scale) @ weight) - .15
            if proposal > score:
                score, optimal = proposal, candidate
        result.append({**frame, 'candidate': optimal, 'iou': optimal['iou'], 'logit': score,
                       'extra_candidate_reviews': len(pool), 'candidate_changed': optimal is not frame['candidate']})
    return result


def matrices(cached_original, cached_inputs, source, records, state):
    result = {}
    for part, group in records.items():
        with np.load(cached_inputs / f'vectors-dense_crop-{part}.npz', allow_pickle=False) as dense, \
             np.load(cached_inputs / f'vectors-marked_full-{part}.npz', allow_pickle=False) as marked:
            keys = [record_key(item) for item in group]
            if dense['ids'].tolist() != keys or marked['ids'].tolist() != keys:
                raise ValueError(f'Cached region proposal alignment {part}')
            result[part] = np.asarray([logits(cached_original[part], state), logits(dense['vectors'], state),
                            logits(marked['vectors'], state), [r['candidate']['score'] for r in source[part]],
                            [r['whole_logit'] for r in source[part]]], dtype=float).T
    return result


def choose_dates(val):
    dates = sorted({r['date'] for r in val})
    random.Random(42).shuffle(dates)
    left = set(dates[::2])
    return [i for i, row in enumerate(val) if row['date'] in left], [i for i, row in enumerate(val) if row['date'] not in left]


def estimate_auc(rows):
    a = np.asarray([r['logit'] for r in rows if r['label'] and r['iou'] >= .5])
    b = np.asarray([r['logit'] for r in rows if r['label'] and r['iou'] < .5])
    delta = a[:, None] - b
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'pool', 'old_b', 'hybrid', 'features', 'region', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    previous = read_json(args.old_b / 'selected-epoch.json')['epoch']
    checkpoint = args.old_b / f'epoch-{previous:02d}'
    state = torch.load(checkpoint / 'head.pt', map_location='cpu', weights_only=True)
    source = {p: read_jsonl(args.hybrid / f'{p}-0.05-hybrid.jsonl') for p in ('val', 'test')}
    records = {}
    for part, group in source.items():
        if [r['id'] for r in group] != [r['id'] for r in frames.values() if r['split'] == part]:
            raise ValueError(f'Frame identity mismatch: {part}')
        records[part] = [{'frame': row['id'], 'box': row['candidate']['box']} for row in group]
    expanded = {p: pool_inputs(group, read_jsonl(args.pool / f'{p}-top5.jsonl')) for p, group in source.items()}
    cfg = configuration(args.config)
    original = from_cache(args.features, records)
    mat = matrices(original, args.region, source, records, state)
    write_json(args.out / 'setup.json', {'frozen_checkpoint': str(checkpoint), 'parts': {p: len(a) for p, a in records.items()},
               'new_vision_modes': list(MODES), 'extra_candidates': {p: len(a) for p, a in expanded.items()},
               'candidate_fusion_thresholds': BUDGETS, 'batch': args.batch, 'bf16': True})
    print('Frozen inputs', {p: len(a) for p, a in records.items()}, 'extra Top-3 review', {p: len(a) for p, a in expanded.items()}, flush=True)
    with loaded(lambda: Instruct(cfg, checkpoint / 'adapter')) as model, torch.inference_mode():
        screened = {mode: score_new(model, state, frames, expanded if mode == 'neighbour_candidates' else records,
                                    mode, args.out, args.batch) for mode in MODES}
    scores = {'original': {p: a[:, 0] for p, a in mat.items()}, 'dense_crop': {p: a[:, 1] for p, a in mat.items()},
              'marked_full': {p: a[:, 2] for p, a in mat.items()},
              **{mode: screened[mode] for mode in MODES[:-1]}}
    scores['baseline_hybrid'] = {p: [r['logit'] for r in group] for p, group in source.items()}
    full = {p: np.column_stack((mat[p], *[screened[k][p] for k in MODES[:-1]])) for p in source}
    mean, std = full['val'].mean(axis=0), full['val'].std(axis=0).clip(1e-8)
    scaled = {p: (x - mean) / std for p, x in full.items()}
    scores['dense_mark_mean'] = {p: x[:, [1, 2]].mean(axis=1) for p, x in scaled.items()}
    scores['dense_wide_mean'] = {p: x[:, [1, 7]].mean(axis=1) for p, x in scaled.items()}
    scores['local_views_median'] = {p: np.median(x[:, [0, 1, 2, 7]], axis=1) for p, x in scaled.items()}
    audit = {}
    for name, values in scores.items():
        arms = {p: score_rows(source[p], np.asarray(v, dtype=float).tolist()) for p, v in values.items()}
        audit[name] = {**metric_rows(name, arms, args.out, source['test']), 'within_vortex_iou50_auc': estimate_auc(arms['test'])}
    old_policy = read_json(args.hybrid / 'summary.json')
    baseline = old_policy['budgets']['0.05']
    fitted = old_policy['normalization']
    norm = (np.asarray(fitted['mean']), np.asarray(fitted['std']), np.asarray(baseline['weights']), baseline['hybrid_threshold'])
    cutoff = float(np.quantile([abs(r['logit'] - norm[-1]) for r in source['val']], .30))
    for name, limit in (('top3_all', None), ('top3_uncertain', cutoff)):
        arms = {p: shortlist(source[p], expanded[p], screened['neighbour_candidates'][p], norm, limit) for p in source}
        audit[name] = {**metric_rows(name, arms, args.out, source['test']), 'shortlist': {p: {
            'extra_qwen_calls': sum(r['extra_candidate_reviews'] for r in group),
            'reviewed_frames': sum(r['extra_candidate_reviews'] > 0 for r in group),
            'changed_box': sum(r['candidate_changed'] for r in group),
            'correct_boxes_before_threshold': sum(r['label'] and r['iou'] >= .5 for r in group)} for p, group in arms.items()}}
    val = source['val']
    a, b = choose_dates(val)
    fit_audit = {}
    for fi, (train, cal) in enumerate(((a, b), (b, a)), start=1):
        # Scaling and classifier fitted on one set of observation dates, threshold on the other.
        hold = [val[i] for i in cal]
        adaptive = fit_head(full['val'][train].astype(np.float32), [int(val[i]['label'] and val[i]['iou'] >= .5) for i in train])
        values = {p: (((full[p] - adaptive['mean']) / adaptive['scale']) @ adaptive['weight'] + adaptive['bias']).tolist()
                  for p in source}
        method = f'learned_fusion_date_fold_{fi}'
        arms = {p: score_rows(source[p], v) for p, v in values.items()}
        fit_audit[method] = {'fit_dates': sorted({val[i]['date'] for i in train}), 'cal_dates': sorted({v['date'] for v in hold}),
                             **metric_rows(method, arms, args.out, source['test'], validation=[arms['val'][i] for i in cal]),
                             'hybrid_same_calibration_dates': metric_rows(f'hybrid_date_fold_{fi}', source, args.out,
                                                                          source['test'], validation=hold)}
    write_json(args.out / 'summary.json', {'diagnostic_arms': audit, 'date_split_learned_fusion': fit_audit,
               'counts': {p: dict(Counter('positive' if r['label'] else 'negative' for r in group)) for p, group in source.items()},
               'test_dates_previously_used_for_diagnostics': True})
    print('Completed system bottleneck screening.', flush=True)


if __name__ == '__main__':
    main()
