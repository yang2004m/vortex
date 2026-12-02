"""Train whole-image Qwen heads and evaluate additive DINO prompts on isolated dates."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import torch

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import fit_head, read_frames, frame_score, select_threshold
from aurora_qwen.prompts import Request
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, configuration
from fusion_experiment import Policy, metrics, read_jsonl, replay, write_json, write_jsonl
from grounding_alignment import target_text
from grounding_prompt_controls import CUES, STEM, annotation_text, infer
from strict_date_recheck import batch_features, paired_stats, split_audit


SEED = 42
BUDGET = .05
BASE = 'fixed'
CUE_PROMPTS = {f'cue_{i}': STEM + cue + '.' for i, cue in enumerate(CUES)}
PROMPTS = {BASE: FIXED, **CUE_PROMPTS}
QUESTION = ('这是一张完整的全天空极光图。判断是否存在局部回卷的涡旋亮弧，关注卷头、返回亮段、'
            '被包围的暗区和相邻亮弧之间的关系。区分普通折返、亮弧交叉和并行亮带。')


def candidate_runs(cfg, rows, frames, choices, folder):
    folder.mkdir(parents=True, exist_ok=True)
    paths = {name: folder / f'{name}.jsonl' for name in choices}
    if not all(path.is_file() for path in paths.values()):
        prompts = {name: [PROMPTS[key] if key else None for key in keys] for name, keys in choices.items()
                   if any(keys)}
        outputs, _ = infer(cfg, [{**row, 'gate': True} for row in rows], frames, prompts)
        for name, path in paths.items():
            write_jsonl(path, outputs.get(name, []))
    result = {name: {row['id']: row for row in read_jsonl(path)} for name, path in paths.items()}
    for name, keys in choices.items():
        expected = {row['id']: PROMPTS[key] for row, key in zip(rows, keys, strict=True) if key}
        if expected != {key: row['prompt'] for key, row in result[name].items()}:
            raise ValueError(f'Misaligned prompt results for {name}')
    return result


def train_captures(rows):
    shuffled = rows.copy()
    random.Random(SEED).shuffle(shuffled)
    selected = {}
    for row in shuffled:
        selected.setdefault((row['capture'], row['label']), row)
    return list(selected.values())


def screen_cues(cfg, frames, rows, visible, out):
    screen = [row for row in rows if row['label']]
    dates = sorted({row['date'] for row in screen})
    random.Random(SEED).shuffle(dates)
    check_dates = set(dates[:len(dates) // 3])
    choices = {key: [key] * len(screen) for key in PROMPTS}
    raw = candidate_runs(cfg, screen, frames, choices, out / 'training-cue-screen')
    by_part = {'fit': [r['id'] for r in screen if r['date'] not in check_dates],
               'check': [r['id'] for r in screen if r['date'] in check_dates]}
    def gain(ids, key):
        return sum(raw[BASE][frame]['iou'] < .50 <= raw[key][frame]['iou'] for frame in ids)
    uniform = max(CUE_PROMPTS, key=lambda key: gain(by_part['fit'], key))
    evidence = {}
    for part, ids in by_part.items():
        evidence[part] = {'images': len(ids), 'baseline_hits': sum(raw[BASE][x]['iou'] >= .50 for x in ids),
                          'each_uniform_additional_hits': {key: gain(ids, key) for key in CUE_PROMPTS},
                          'visible_cue_oracle_additional_hits': sum(raw[BASE][x]['iou'] < .50 and any(
                              raw[key][x]['iou'] >= .50 for key in visible.get(x, ())) for x in ids)}
    # Detection utility observed on training frames is kept apart from cue visibility targets.
    utility = {}
    for key in CUE_PROMPTS:
        ids = [frame for frame in by_part['fit'] if key in visible.get(frame, ())]
        missed = [frame for frame in ids if raw[BASE][frame]['iou'] < .50]
        utility[key] = (gain(missed, key) + 1) / (len(missed) + 2)
    write_json(out / 'training-cue-screen.json', {'uniform': uniform, 'utility': utility, 'results': evidence,
               'check_dates': sorted(check_dates), 'oracle_uses_boxes_for_diagnosis_only': True})
    print('Training cue screen:', evidence, flush=True)
    return uniform, utility


def extract(cfg, adapter, parts, out, batch):
    result = {}
    with loaded(lambda: Instruct(cfg, adapter)) as model, torch.inference_mode():
        for name, rows in parts.items():
            path = out / f'whole-features-{name}.npz'
            ids = [row['id'] for row in rows]
            if path.is_file():
                with np.load(path, allow_pickle=False) as old:
                    if old['ids'].tolist() != ids:
                        raise ValueError(f'Whole-image feature IDs changed: {name}')
                    result[name] = old['features']
                continue
            blocks = []
            for start in range(0, len(rows), batch):
                reqs = [Request([open_rgb(r['path'])], ['full'], QUESTION, [], 1) for r in rows[start:start + batch]]
                blocks.append(batch_features(model, reqs))
                if start % (batch * 16) == 0 or start + batch >= len(rows):
                    print(f'Qwen full image {name}: {min(start + batch, len(rows))}/{len(rows)}', flush=True)
            result[name] = np.concatenate(blocks)
            np.savez(path, ids=np.asarray(ids), features=result[name])
    return result


def fit_heads(train, vectors, visibility, out):
    frame = fit_head(vectors, [row['label'] for row in train])
    indices = [i for i, row in enumerate(train) if row['id'] in visibility]
    heads = {}
    support = {}
    for key in CUE_PROMPTS:
        labels = [int(key in visibility[train[i]['id']]) for i in indices]
        if min(sum(labels), len(labels) - sum(labels)) < 10:
            raise ValueError(f'Insufficient visibility training support: {key}')
        support[key] = {'positives': sum(labels), 'frames': len(labels)}
        heads[key] = fit_head(vectors[indices], labels)
    named = {'frame': frame, **heads}
    np.savez(out / 'whole-image-heads.npz', **{f'{name}-{key}': data for name, head in named.items()
                                              for key, data in head.items()})
    write_json(out / 'head-training.json', {'frames': len(train), 'frame_positives': sum(r['label'] for r in train),
               'cue_support': support, 'classifier_supervision': 'whole_image_label',
               'cue_supervision': 'annotated_region_description', 'backbone_frozen': True})
    print('Qwen whole-image classifier and region cue heads fitted:', support, flush=True)
    return frame, heads


def predict_rows(rows, vectors, frame, cues, utility):
    records = []
    for row, vector in zip(rows, vectors, strict=True):
        values = {key: frame_score(vector, head) for key, head in cues.items()}
        probabilities = {key: 1 / (1 + np.exp(-np.clip(score, -40, 40))) for key, score in values.items()}
        enabled = [key for key, prob in probabilities.items() if prob >= .5]
        chosen = max(enabled, key=lambda key: probabilities[key] * utility[key], default=None)
        records.append({**{key: row[key] for key in ('id', 'date', 'label')},
                        'logit': frame_score(vector, frame), 'cue_logits': values, 'routed': chosen})
    return records


def shuffled_cues(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row['routed']:
            groups[row['date']].append(i)
    dates = sorted(groups)
    random.Random(SEED).shuffle(dates)
    order = [i for date in dates for i in groups[date]]
    if not order:
        return [None] * len(rows)
    step = max(map(len, groups.values()))
    if 2 * step > len(order):
        raise ValueError('Active cue frames cannot be shuffled across dates')
    output = [None] * len(rows)
    for target, donor in zip(order, order[step:] + order[:step], strict=True):
        assert rows[target]['date'] != rows[donor]['date']
        output[target] = rows[donor]['routed']
    return output


def with_candidates(rows, runs, mode, priority):
    output = []
    for row in rows:
        base = runs[BASE][row['id']]
        extra = runs.get(mode, {}).get(row['id']) if mode != BASE else None
        # The fixed candidate stays in the pool. Branch selection uses scores only.
        selected = base
        source = BASE
        if extra and extra['candidate'] and (not base['candidate'] or
                extra['candidate']['score'] + priority > base['candidate']['score']):
            selected = extra
            source = mode
        output.append({**row, 'candidate': selected['candidate'], 'iou': selected['iou'], 'source': source,
                       'selected_prompt': selected['prompt'], 'fixed_candidate': base['candidate'],
                       'fixed_iou': base['iou'], 'supplement': extra})
    return output


def fusion_rows(rows, weight, center, scale):
    return [{**row, 'qwen_logit': row['logit'], 'logit': weight * (row['logit'] - center[0]) / scale[0]
             + (1 - weight) * ((row['candidate']['score'] if row['candidate'] else 0.) - center[1]) / scale[1]}
            for row in rows]


def classification_metrics(labels, scores):
    target = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=float)
    difference = values[target, None] - values[~target]
    auc = np.mean((difference > 0) + .5 * (difference == 0))
    order = np.argsort(-values, kind='stable')
    boundaries = np.r_[np.flatnonzero(np.diff(values[order])), len(order) - 1]
    hits = np.cumsum(target[order])[boundaries]
    ap = np.sum(np.diff(np.r_[0, hits]) * hits / (boundaries + 1)) / target.sum()
    return {'auroc': float(auc), 'average_precision': float(ap)}


def evaluate(mode, rows, runs, output, reference):
    best = None
    selected_policy = None
    for priority in ((0.,) if mode in ('fixed', 'fixed_qwen') else (-.04, -.02, 0., .02, .04)):
        val = with_candidates(rows['val'], runs['val'], mode, priority)
        data = np.asarray([(row['logit'], row['candidate']['score'] if row['candidate'] else 0.) for row in val])
        center, scale = data.mean(axis=0).tolist(), data.std(axis=0).clip(1e-8).tolist()
        for weight in ((0.,) if mode == 'fixed' else (0., .25, .50, .75)):
            pred = fusion_rows(val, weight, center, scale)
            threshold = select_threshold(pred, BUDGET)
            measure = metrics(list(replay(pred, Policy(None, threshold))))
            key = (measure['hits']['0.50'], -measure['false_boxes'], measure['hits']['0.75'], -abs(priority), -weight)
            if best is None or key > best:
                best = key
                selected_policy = {'priority': priority, 'weight': weight, 'center': center,
                                   'scale': scale, 'threshold': threshold}
    result = {'policy': selected_policy}
    prediction = {}
    for part in ('val', 'test'):
        p = selected_policy
        candidates = with_candidates(rows[part], runs[part], mode, p['priority'])
        scored = fusion_rows(candidates, p['weight'], p['center'], p['scale'])
        issued = [{**row, **decision} for row, decision in zip(
            scored, replay(scored, Policy(None, p['threshold'])), strict=True)]
        write_jsonl(output / f'{part}-{mode}.jsonl', issued)
        prediction[part] = issued
        measure = metrics(issued)
        extra_calls = len(runs[part].get(mode, {})) if mode != BASE else 0
        measure['dino_view_inputs'] = 5 * (len(issued) + extra_calls)
        measure['wrong_boxes_on_positive'] = sum(bool(r['label'] and r['boxes'] and r['output_iou'] < .5) for r in issued)
        measure['extra_calls'] = extra_calls
        measure['added_true_candidate_coverage'] = sum(bool(r['label'] and r['fixed_iou'] < .50 and
             r['supplement'] and r['supplement']['iou'] >= .50) for r in issued)
        measure['supplement_selected'] = sum(r['source'] != BASE for r in issued)
        result[part] = measure
    if reference:
        result['paired_test_vs_fixed'] = paired_stats(reference, prediction['test'])
    return result, prediction['test']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'dino', 'adapter', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    groups = {part: [row for row in frames.values() if row['split'] == part] for part in ('train', 'val', 'test')}
    audit = split_audit(groups)
    groups['train'] = train_captures(groups['train'])
    train_ids = {row['id'] for row in groups['train'] if row['label']}
    captions = {row['frame_id']: annotation_text(row) for row in read_jsonl(args.manifest)
                if row['frame_id'] in train_ids}
    visible = {key: tuple(f'cue_{i}' for i, cue in enumerate(CUES) if cue in target_text(text))
               for key, text in captions.items() if text}
    cfg = configuration(args.config)
    cfg = replace(cfg, paths={**cfg.paths, 'dino': args.dino})
    write_json(args.out / 'setup.json', {'split': audit, 'manifest': str(args.manifest), 'config': str(args.config),
               'adapter': str(args.adapter), 'dino': str(args.dino), 'models': cfg.models, 'prompts': PROMPTS,
               'budget': BUDGET, 'instruct_image_count': 1, 'dino_views_per_call': 5, 'micro_batch': args.batch})
    print('DINO training-date screen; Qwen frozen BF16 whole-image features and separate heads.', flush=True)
    uniform, utility = screen_cues(cfg, frames, groups['train'], visible, args.out)
    vectors = extract(cfg, args.adapter, groups, args.out, args.batch)
    frame, cues = fit_heads(groups['train'], vectors['train'], visible, args.out)
    rows = {part: predict_rows(groups[part], vectors[part], frame, cues, utility) for part in ('val', 'test')}
    runs = {}
    frame_threshold = select_threshold([{**row, 'candidate': {}, 'iou': float(row['label'])}
                                        for row in rows['val']], BUDGET)
    report = {'classifier': {'threshold': frame_threshold}, 'systems': {}}
    for part, records in rows.items():
        write_jsonl(args.out / f'whole-qwen-{part}.jsonl', records)
        scores, labels = [r['logit'] for r in records], [r['label'] for r in records]
        report['classifier'][part] = {**classification_metrics(labels, scores),
                                      'vortex_frames': sum(labels), 'nonvortex_frames': len(labels) - sum(labels),
                                      'true_positive': sum(y and s >= frame_threshold for y, s in zip(labels, scores)),
                                      'false_positive': sum(not y and s >= frame_threshold for y, s in zip(labels, scores)),
                                      'routed': dict(Counter(r['routed'] or 'abstain' for r in records))}
        choices = {'fixed': [BASE] * len(records), 'dynamic': [row['routed'] for row in records],
                   'uniform': [uniform if row['routed'] else None for row in records],
                   'shuffled': shuffled_cues(records)}
        print(f'DINO supplement replay: {part}, {len(records)} frames', flush=True)
        runs[part] = candidate_runs(cfg, records, frames, choices, args.out / f'dino-{part}')
    ref = None
    for mode in ('fixed', 'fixed_qwen', 'uniform', 'dynamic', 'shuffled'):
        result, test = evaluate(mode, rows, runs, args.out, ref)
        if ref is None:
            ref = test
        report['systems'][mode] = result
        print(mode, result['test']['hits'], 'false boxes', result['test']['false_boxes'], flush=True)
    test_dynamic = read_jsonl(args.out / 'test-dynamic.jsonl')
    report['paired_dynamic'] = {name: paired_stats(read_jsonl(args.out / f'test-{name}.jsonl'), test_dynamic)
                                for name in ('fixed_qwen', 'uniform', 'shuffled')}
    write_json(args.out / 'summary.json', report)
    print('Completed fixed-plus-dynamic complement experiment.', flush=True)


if __name__ == '__main__':
    main()
