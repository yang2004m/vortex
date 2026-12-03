"""Evaluate frozen Qwen B review, score fusion and conditional dynamic rescue."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames, select_threshold
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import _setup_lora
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from qwen_b_fresh_lora import RANK, restore, scores
from strict_date_recheck import paired_stats, split_audit


BUDGETS = (.03, .04, .05)
# Local review, DINO confidence and whole-image Qwen confidence, in that order.
WEIGHTS = ((1., 0., 0.), (.85, .15, 0.), (.70, .30, 0.), (.55, .45, 0.),
           (.80, .10, .10), (.70, .20, .10), (.60, .30, .10), (.50, .35, .15),
           (.60, .20, .20), (.45, .40, .15))
CALL_CAPS = (.15, .30, .50)
DYNAMIC_PENALTIES = (0., .15, .30)


def index(path):
    rows = read_jsonl(path)
    result = {row['id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate frame: {path}')
    return result


def join_inputs(part, frames, args, checkpoint):
    fixed = index(args.pool / f'{part}-top5.jsonl')
    cached = index(checkpoint / 'validation-scores.jsonl' if part == 'val' else
                   args.old_b / 'test-0.05-B_fresh_LoRA.jsonl')
    context = index(args.complement / f'whole-qwen-{part}.jsonl')
    ran_fixed = index(args.complement / f'dino-{part}/fixed.jsonl')
    dynamic = index(args.complement / f'dino-{part}/dynamic.jsonl')
    expected = {r['id'] for r in frames}
    if any(source.keys() != expected for source in (fixed, cached, context, ran_fixed)):
        raise ValueError(f'Baseline inputs do not cover the same {part} frames')
    if dynamic.keys() != {key for key in expected if context[key]['routed']}:
        raise ValueError(f'Dynamic calls disagree with the cached cue routing: {part}')
    result = []
    for row in frames:
        key = row['id']
        a, b, c = fixed[key], cached[key], context[key]
        if any(item['label'] != row['label'] or item['date'] != row['date']
               for item in (a, b, c, ran_fixed[key], dynamic.get(key, a))):
            raise ValueError(f'Inconsistent date or label: {key}')
        if a['candidate']['box'] != ran_fixed[key]['candidate']['box'] or abs(a['iou'] - ran_fixed[key]['iou']) > 1e-8:
            raise ValueError(f'Mismatched fixed candidate geometry: {key}')
        extra = dynamic.get(key)
        result.append({'id': key, 'date': row['date'], 'label': row['label'], 'whole_logit': c['logit'],
                       'fixed': {**a['candidate'], 'iou': a['iou'], 'local_logit': b['logit']},
                       'dynamic_called_in_cache': extra is not None, 'prompt': extra['prompt'] if extra else None,
                       'dynamic': {**extra['candidate'], 'iou': extra['iou']} if extra and extra['candidate'] else None})
    return result


def score_dynamic(args, frames, rows, checkpoint):
    targets = []
    for part, group in rows.items():
        for row in group:
            extra = row['dynamic']
            if extra is None:
                continue
            if extra['box'] == row['fixed']['box']:
                extra['local_logit'] = row['fixed']['local_logit']
            else:
                targets.append((part, row, extra))
    path = args.out / 'dynamic-review.jsonl'
    if path.is_file():
        cached = {(v['part'], v['id'], tuple(v['box'])): v['logit'] for v in read_jsonl(path)}
        if cached.keys() != {(part, row['id'], tuple(box['box'])) for part, row, box in targets}:
            raise ValueError('Existing dynamic review cache has different frames or boxes')
    else:
        cfg = configuration(args.config)
        print(f'Qwen BF16 local review on {len(targets)} distinct dynamic crops, batch={args.batch}', flush=True)
        cached = {}
        with loaded(lambda: Instruct(cfg)) as wrapper:
            model, _ = _setup_lora(wrapper.model, RANK, embedding=False)
            head = torch.nn.Linear(model.config.text_config.hidden_size, 1, device=model.device)
            restore(checkpoint, model, head)
            model.eval()
            head.eval()
            for start in range(0, len(targets), args.batch):
                batch = targets[start:start + args.batch]
                request = [{'frame': row['id'], 'box': box['box']} for _, row, box in batch]
                with torch.inference_mode():
                    logits = scores(model, wrapper.processor, cfg, head, frames, request).cpu().tolist()
                for (part, row, box), logit in zip(batch, logits, strict=True):
                    cached[part, row['id'], tuple(box['box'])] = logit
                if start % (args.batch * 16) == 0 or start + args.batch >= len(targets):
                    print(f'Qwen dynamic candidate review {min(start + args.batch, len(targets))}/{len(targets)}', flush=True)
        write_jsonl(path, [{'part': part, 'id': key, 'box': box, 'logit': value}
                           for (part, key, box), value in cached.items()])
    for part, row, box in targets:
        box['local_logit'] = cached[part, row['id'], tuple(box['box'])]


def components(row, candidate):
    return candidate['local_logit'], candidate['score'], row['whole_logit']


def features(rows, center, scale, weights):
    fixed = (np.asarray([components(row, row['fixed']) for row in rows]) - center) / scale
    extra = (np.asarray([components(row, row['dynamic'] or row['fixed']) for row in rows]) - center) / scale
    return fixed, fixed @ weights, extra @ weights


def prediction_rows(rows, fixed, dynamic=None, calls=None, penalty=0.):
    result = []
    for i, row in enumerate(rows):
        call = bool(calls[i]) if calls is not None else False
        extra = row['dynamic'] if call else None
        use_extra = bool(extra and dynamic[i] - penalty > fixed[i])
        chosen = extra if use_extra else row['fixed']
        result.append({**row, 'candidate': chosen, 'iou': chosen['iou'], 'called_dynamic': call,
                       'source': 'dynamic' if use_extra else 'fixed',
                       'logit': float(dynamic[i] - penalty if use_extra else fixed[i])})
    return result


def decide(predictions, threshold):
    return [{**row, 'boxes': [row['candidate']['box']] if row['logit'] >= threshold else [],
             'output_iou': row['iou'] if row['logit'] >= threshold else 0.} for row in predictions]


def measures(rows, reference):
    normal = {'frames': len(rows), 'positives': sum(r['label'] for r in rows),
              'negatives': sum(not r['label'] for r in rows),
              'hits': {str(cut): sum(r['output_iou'] >= cut for r in rows if r['label']) for cut in (.50, .75)},
              'false_boxes': sum(bool(r['boxes']) for r in rows if not r['label']),
              'wrong_boxes_on_positives': sum(bool(r['boxes']) and r['output_iou'] < .5 for r in rows if r['label']),
              'dynamic_calls': sum(r['called_dynamic'] for r in rows),
              'dynamic_selected': sum(r['source'] == 'dynamic' for r in rows),
              'fixed_correct_but_rejected': sum(r['fixed']['iou'] >= .5 and not r['boxes'] for r in rows if r['label'])}
    normal['new_correct_vs_old_b'] = dict(Counter(
        'fixed_already_correct' if r['fixed']['iou'] >= .5 else 'dynamic_found_true_box'
        for old, r in zip(reference, rows, strict=True) if r['label'] and old['output_iou'] < .5 <= r['output_iou']))
    normal['lost_correct_vs_old_b'] = sum(old['label'] and r['output_iou'] < .5 <= old['output_iou']
                                         for old, r in zip(reference, rows, strict=True))
    return normal


def calibrate(rows, threshold_budget):
    threshold = select_threshold(rows, threshold_budget)
    positive_hits = sum(row['label'] and row['iou'] >= .5 and row['logit'] >= threshold for row in rows)
    false = sum(not row['label'] and row['logit'] >= threshold for row in rows)
    return (positive_hits, -false), threshold


def uncertainty(fixed_features, fixed_scores, threshold):
    disagreement = np.abs(fixed_features[:, 0] - fixed_features[:, 1])
    return np.abs(fixed_scores - threshold) / (1. + disagreement)


def simulate(rows, legacy_threshold, out):
    fixed_raw = np.asarray([components(r, r['fixed']) for r in rows['val']])
    center, scale = fixed_raw.mean(axis=0), fixed_raw.std(axis=0).clip(1e-8)
    legacy = {part: decide(prediction_rows(group, np.asarray([r['fixed']['local_logit'] for r in group])),
                           legacy_threshold) for part, group in rows.items()}
    report = {'normalization': {'mean': center.tolist(), 'std': scale.tolist()}, 'old_b': {}, 'budgets': {}}
    for part, preds in legacy.items():
        report['old_b'][part] = measures(preds, preds)
        write_jsonl(out / f'{part}-old_b.jsonl', preds)
    if report['old_b']['test']['hits']['0.5'] != 185 or report['old_b']['test']['false_boxes'] != 13:
        raise ValueError('Old B did not reproduce 185 test hits and 13 false boxes')
    for budget in BUDGETS:
        best = None
        for weights in WEIGHTS:
            vf, vs, ve = features(rows['val'], center, scale, weights)
            key, threshold = calibrate(prediction_rows(rows['val'], vs), budget)
            if best is None or key > best[0]:
                best = key, threshold, weights, vf, vs, ve
        _, fthreshold, weights, vf, vs, ve = best
        distance = uncertainty(vf, vs, fthreshold)
        eligible = np.asarray([r['dynamic_called_in_cache'] for r in rows['val']])
        ordering = np.sort(distance[eligible])
        best = None
        for cap in CALL_CAPS:
            k = min(len(ordering), int(cap * len(vs)))
            if not k:
                continue
            cutoff = float(ordering[k - 1])
            calls = eligible & (distance <= cutoff)
            for penalty in DYNAMIC_PENALTIES:
                key, threshold = calibrate(prediction_rows(rows['val'], vs, ve, calls, penalty), budget)
                key = (*key, -int(calls.sum()), -penalty)
                if best is None or key > best[0]:
                    best = key, threshold, cutoff, penalty, cap
        _, hthreshold, cutoff, penalty, cap = best
        info = {'weights': list(weights), 'fixed_threshold': fthreshold, 'hybrid_threshold': hthreshold,
                'call_cutoff': cutoff, 'validation_call_cap_target': cap, 'dynamic_penalty': penalty}
        for part, group in rows.items():
            f, s, e = features(group, center, scale, weights)
            allowed = np.asarray([r['dynamic_called_in_cache'] for r in group])
            calls = allowed & (uncertainty(f, s, fthreshold) <= cutoff)
            fused = decide(prediction_rows(group, s), fthreshold)
            hybrid = decide(prediction_rows(group, s, e, calls, penalty), hthreshold)
            info[part] = {'fixed_fusion': measures(fused, legacy[part]),
                          'hybrid': measures(hybrid, legacy[part])}
            if part == 'test':
                info['paired_hybrid_vs_fixed'] = paired_stats(fused, hybrid)
                info['paired_hybrid_vs_old_b'] = paired_stats(legacy[part], hybrid)
            write_jsonl(out / f'{part}-{budget}-fixed-fusion.jsonl', fused)
            write_jsonl(out / f'{part}-{budget}-hybrid.jsonl', hybrid)
        report['budgets'][str(budget)] = info
        print('Validation budget', budget, 'test fixed fusion', info['test']['fixed_fusion'],
              'test hybrid', info['test']['hybrid'], flush=True)
    write_json(out / 'summary.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'pool', 'old_b', 'complement', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    groups = {part: [r for r in frames.values() if r['split'] == part] for part in ('train', 'val', 'test')}
    audit = split_audit(groups)
    selected = read_json(args.old_b / 'selected-epoch.json')
    checkpoint = args.old_b / f"epoch-{selected['epoch']:02d}"
    legacy_threshold = selected['metrics']['0.05']['threshold']
    rows = {part: join_inputs(part, groups[part], args, checkpoint) for part in ('val', 'test')}
    write_json(args.out / 'setup.json', {'partitions': audit, 'checkpoint': str(checkpoint),
               'legacy_threshold': legacy_threshold, 'budgets': BUDGETS, 'weights': WEIGHTS,
               'call_caps': CALL_CAPS, 'dynamic_penalties': DYNAMIC_PENALTIES,
               'dino_proposals': str(args.complement), 'batch': args.batch, 'bf16': True})
    score_dynamic(args, frames, rows, checkpoint)
    simulate(rows, legacy_threshold, args.out)
    print('Hybrid frozen replay complete.', flush=True)


if __name__ == '__main__':
    main()
