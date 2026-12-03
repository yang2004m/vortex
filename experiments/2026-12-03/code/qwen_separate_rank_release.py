"""Fit separate within-frame ranking and cross-frame release under low false-box budgets."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import fit_head, read_frames
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import logits
from hybrid_b_prompt_rescue import decide, measures
from qwen_candidate_review import request
from qwen_region_input_ablation import record_key
from strict_date_recheck import batch_features, paired_stats, split_audit
from system_bottleneck_ablation import metric_rows


SEED = 42
TOP_K = 3


def training_frames(rows, frames):
    rows = rows.copy()
    random.Random(SEED).shuffle(rows)
    selected = {}
    for row in rows:
        frame = frames[row['id']]
        if frame['split'] != 'train' or row['label'] != frame['label']:
            raise ValueError(f'Inconsistent training frame {row["id"]}')
        selected.setdefault((frame['capture'], frame['label']), row)
    return list(selected.values())


def form_pool(raw, previous=None):
    if previous is not None and raw['id'] != previous['id']:
        raise ValueError('Candidate frame order changed')
    pool = [dict(c, rank=i) for i, c in enumerate(raw['candidates'][:TOP_K], 1)]
    if not pool:
        raise ValueError(f'Missing detector candidates: {raw["id"]}')
    if previous:
        fixed = dict(previous['candidate'], original=True)
        pool = [fixed, *[r for r in pool if r['box'] != fixed['box']]]
    return {**raw, 'pool': pool, 'previous': previous}


def attach_features(cfg, checkpoint, frames, parts, cache, out, batch):
    wanted = {p: [{'frame': row['id'], 'box': candidate['box']} for row in group for candidate in row['pool']]
              for p, group in parts.items()}
    project = {}
    missing = {}
    for part, items in wanted.items():
        with np.load(cache / f'features-{part}.npz', allow_pickle=False) as stored:
            lookup = {key: n for n, key in enumerate(stored['ids'].tolist())}
            vectors = stored['vectors']
            keys = [record_key(item) for item in items]
            indices = [lookup.get(k, -1) for k in keys]
            project[part] = {'all': vectors[np.maximum(indices, 0)], 'indices': np.asarray(indices), 'keys': keys}
            missing[part] = [item for item, i in zip(items, indices, strict=True) if i < 0]
    with loaded(lambda: Instruct(cfg, checkpoint / 'adapter')) as model, torch.inference_mode():
        for part, items in missing.items():
            dest = out / f'new-vectors-{part}.npz'
            keys = [record_key(item) for item in items]
            if not items:
                continue
            if dest.is_file():
                with np.load(dest, allow_pickle=False) as old:
                    if old['ids'].tolist() != keys:
                        raise ValueError(f'Mismatched {part} feature cache')
                    values = old['vectors']
            else:
                blocks = []
                for start in range(0, len(items), batch):
                    req = [request(frames, row, None) for row in items[start:start+batch]]
                    blocks.append(batch_features(model, req))
                    if start % (batch * 32) == 0 or start + batch >= len(items):
                        print(f'{part} new Qwen candidate evidence {min(start + batch, len(items))}/{len(items)}', flush=True)
                values = np.concatenate(blocks)
                np.savez(dest, ids=np.asarray(keys), vectors=values)
            project[part]['all'][project[part]['indices'] < 0] = values
    state = torch.load(checkpoint / 'head.pt', map_location='cpu', weights_only=True)
    for part, rows in parts.items():
        embedded = iter(project[part]['all'])
        scores = iter(logits(project[part]['all'], state))
        for row in rows:
            for candidate in row['pool']:
                candidate['vector'] = next(embedded)
                score = next(scores)
                candidate['local_logit'] = candidate['local_logit'] if candidate.get('original') else score
    return {p: len(x) for p, x in missing.items()}


def info(row, candidate, sizes):
    w, h = sizes[row['id']]
    x1, y1, x2, y2 = candidate['box']
    return [candidate['local_logit'], candidate['score'], np.log(max((x2-x1)*(y2-y1)/(w*h), 1e-7)),
            float(np.hypot((x1+x2)/(2*w)-.5, (y1+y2)/(2*h)-.5)), float(candidate['view'] == 'full')]


def train_rank(rows, sizes):
    diffs = []
    for row in rows:
        if not row['label']:
            continue
        for i, a in enumerate(row['pool']):
            for b in row['pool'][i + 1:]:
                if abs(a['iou'] - b['iou']) >= .15:
                    sign = 1 if a['iou'] > b['iou'] else -1
                    diffs.append(sign * (np.asarray(info(row, a, sizes)) - info(row, b, sizes)))
    matrix = np.asarray(diffs, dtype=np.float32)
    return fit_head(np.concatenate((matrix, -matrix)), [1] * len(matrix) + [0] * len(matrix)), len(matrix)


def shortlist(row, sizes, previous, ranker=None):
    data = np.asarray([info(row, candidate, sizes) for candidate in row['pool']])
    old_cfg, old_center, old_scale = previous
    z = (data[:, :2] - old_center[:2]) / old_scale[:2]
    whole = row['previous']['whole_logit'] if row['previous'] else old_center[2]
    old = z @ old_cfg['weights'][:2] + old_cfg['weights'][2] * (whole-old_center[2])/old_scale[2]
    if row['previous']:
        old[0] = row['previous']['logit']
        old[1:] -= .15
    if ranker:
        rank = (data - ranker['mean']) / ranker['scale'] @ ranker['weight']
    else:
        rank = old
    order = np.argsort(-rank, kind='stable')
    n = int(order[0]); best = row['pool'][n]
    margin = float(rank[n] - rank[order[1]]) if len(order) > 1 else 0.
    return {'id': row['id'], 'date': row['date'], 'label': row['label'],
            'candidate': best, 'margin': margin, 'old_score': float(old[n]),
            'numeric': np.r_[data[n], max(v['score'] for v in row['pool']),
                             max(v['local_logit'] for v in row['pool']), margin]}


def design(rows, projection=None):
    numeric = np.asarray([r['numeric'] for r in rows], dtype=np.float32)
    vectors = np.asarray([r['candidate']['vector'] for r in rows], dtype=np.float32)
    if projection is None:
        mean = vectors.mean(axis=0)
        centered = vectors - mean
        sketch = centered @ np.random.default_rng(SEED).standard_normal((vectors.shape[1], 28), dtype=np.float32)
        q = np.linalg.qr(sketch, mode='reduced')[0]
        basis = np.linalg.svd(q.T @ centered, full_matrices=False)[2][:20].T
        projection = mean, basis
    mean, basis = projection
    return np.column_stack((numeric, (vectors - mean) @ basis)), projection


def hard_pairs(rows, labels):
    scores = np.asarray([r['candidate']['local_logit'] for r in rows])
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    true = sorted(pos, key=lambda i:scores[i])[:max(1, len(pos)//3)]
    bg = sorted((i for i in neg if not rows[i]['label']), key=lambda i:-scores[i])
    bg = bg[:max(1, len(bg)//4)]
    wrong = sorted((i for i in neg if rows[i]['label']), key=lambda i:-scores[i])
    wrong = wrong[:max(1, len(wrong)//2)]
    rng = random.Random(SEED)
    pairs = []
    for i in true:
        for pool in (bg, wrong):
            eligible = [j for j in pool if rows[i]['date'] != rows[j]['date']]
            pairs.extend((i, j) for j in rng.sample(eligible, min(4, len(eligible))))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2), {'hard_positive': len(true),
               'hard_background': len(bg), 'hard_wrong_location': len(wrong)}


def train_gate(rows, pair_weight, visual=True):
    if visual:
        values, projection = design(rows)
    else:
        values = np.asarray([r['numeric'] for r in rows], dtype=np.float32)
        projection = None
    labels = np.asarray([r['candidate']['iou'] >= .5 and r['label'] for r in rows], dtype=bool)
    geometry_pairs, support = hard_pairs(rows, labels)
    mean, std = values.mean(0), values.std(0).clip(1e-4)
    x = torch.from_numpy((values-mean)/std)
    target = torch.from_numpy(labels.astype(np.float32))
    head = torch.nn.Linear(x.shape[1], 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn='strong_wolfe')
    pair = torch.from_numpy(geometry_pairs)
    def closure():
        optimizer.zero_grad()
        score = head(x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(score, target) + .012 * head.weight.square().sum()
        if pair_weight and len(pair):
            loss = loss + pair_weight * F.softplus(.5 - (score[pair[:,0]] - score[pair[:,1]])).mean()
        loss.backward()
        return loss
    optimizer.step(closure)
    weight = head.weight.detach().numpy()[0].copy()
    bias = float(head.bias.detach().item())
    return (projection, mean, std, weight, bias), {**support, 'pairs': len(pair), 'train_selected': len(rows),
             'train_selected_true': int(labels.sum()), 'ranking_loss_weight': pair_weight, 'visual_pca': visual}


def score_gate(model, rows):
    projection, mean, std, weight, bias = model
    matrix = np.asarray([r['numeric'] for r in rows], dtype=np.float32) if projection is None else design(rows, projection)[0]
    return ((matrix-mean)/std @ weight + bias).tolist()


def anchored_scores(old, learned):
    a, b = np.asarray(old['val']), np.asarray(learned['val'])
    ac, bc = float(a.mean()), float(b.mean())
    ass, bs = max(float(a.std()), 1e-8), max(float(b.std()), 1e-8)
    return {p: (.8 * (np.asarray(old[p])-ac)/ass + .2 * (np.asarray(learned[p])-bc)/bs).tolist() for p in old}


def predictions(selected, source, values):
    return [{**ref, 'candidate': {k:v for k,v in r['candidate'].items() if k != 'vector'},
             'iou': r['candidate']['iou'], 'logit': value, 'ranking_margin': r['margin'],
             'source': ref['source'] if r['candidate'].get('original') else 'fixed'}
            for r, ref, value in zip(selected, source, values, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'train_top5', 'pool', 'old_b', 'hybrid', 'features', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    audit = split_audit({part:[r for r in frames.values() if r['split'] == part] for part in ('train','val','test')})
    sizes = {r['frame_id']: r['size_wh'] for r in read_jsonl(args.manifest) if r['frame_id'] in frames}
    source = {p: read_jsonl(args.hybrid / f'{p}-0.05-hybrid.jsonl') for p in ('val','test')}
    training = training_frames(read_jsonl(args.train_top5), frames)
    parts = {'train': [form_pool(row) for row in training],
             **{p:[form_pool(raw, before) for raw,before in zip(read_jsonl(args.pool / f'{p}-top5.jsonl'), rows, strict=True)]
                for p,rows in source.items()}}
    picked = read_json(args.old_b / 'selected-epoch.json')['epoch']
    checkpoint = args.old_b / f'epoch-{picked:02d}'
    count = {p:sum(len(row['pool']) for row in group) for p,group in parts.items()}
    print('Selected frames', {p:len(group) for p,group in parts.items()}, 'candidate counts', count, flush=True)
    config = configuration(args.config)
    missing = attach_features(config, checkpoint, frames, parts, args.features, args.out, args.batch)
    baseline_cfg = read_json(args.hybrid / 'summary.json')
    previous = (baseline_cfg['budgets']['0.05'], np.asarray(baseline_cfg['normalization']['mean']),
                np.asarray(baseline_cfg['normalization']['std']))
    model, same_frame_pairs = train_rank(parts['train'], sizes)
    training_dates = sorted({row['date'] for row in parts['train']})
    random.Random(SEED).shuffle(training_dates)
    folds = {date:i%3 for i,date in enumerate(training_dates)}
    oof = {}
    for n in range(3):
        fit = [row for row in parts['train'] if folds[row['date']] != n]
        fold_model, _ = train_rank(fit, sizes)
        for row in parts['train']:
            if folds[row['date']] == n:
                oof[row['id']] = shortlist(row, sizes, previous, fold_model)
    ranked = {'old': {part:[shortlist(row, sizes, previous) for row in values] for part,values in parts.items()},
              'learned': {'train':[oof[row['id']] for row in parts['train']],
                          **{part:[shortlist(row,sizes,previous,model) for row in values] for part,values in parts.items() if part!='train'}}}
    summaries = {'baseline_hybrid': metric_rows('baseline_hybrid', source, args.out, source['test'])}
    gate_support = {}
    prethreshold = {}
    for variant, picked in ranked.items():
        old_scores = {p: [r['old_score'] for r in picked[p]] for p in source}
        primary = {p: predictions(picked[p], source[p], old_scores[p]) for p in source}
        name = f'{variant}_rank_original_gate'
        summaries[name] = metric_rows(name, primary, args.out, source['test'])
        prethreshold[variant] = {p:{str(t):sum(r['label'] and r['candidate']['iou']>=t for r in picked[p]) for t in (.50,.75)} for p in source}
        for loss, pair_weight, visual in (('bce', 0., True), ('hard_cross_frame', .35, True),
                                          ('light_pair', .10, True), ('numeric_bce', 0., False)):
            name = f'{variant}_rank_{loss}_gate'
            fit, stats = train_gate(picked['train'], pair_weight, visual)
            gate_support[name] = stats
            print(name, stats, flush=True)
            values = {p: score_gate(fit, picked[p]) for p in source}
            preds = {p:predictions(picked[p], source[p], values[p]) for p in source}
            summaries[name] = metric_rows(name, preds, args.out, source['test'])
            projection, center, scale, weight, bias = fit
            params = {} if projection is None else dict(zip(('pca_mean', 'pca_basis'), projection, strict=True))
            np.savez(args.out / f'{name}.npz', **params, center=center, scale=scale, weight=weight, bias=bias)
            if loss == 'light_pair':
                anchor = anchored_scores(old_scores, values)
                anchored = {p:predictions(picked[p], source[p], anchor[p]) for p in source}
                method = f'{variant}_rank_anchored_light_pair_gate'
                summaries[method] = metric_rows(method, anchored, args.out, source['test'])
    np.savez(args.out / 'rank-model.npz', **model)
    selected_modes = [name for name in summaries if name.startswith('learned_rank_') and not name.endswith('original_gate')]
    selection = {str(b): max(selected_modes, key=lambda m:(summaries[m][str(b)]['val']['hits']['0.5'],
                 -summaries[m][str(b)]['val']['false_boxes'])) for b in (.03,.04,.05)}
    write_json(args.out / 'summary.json', {'systems': summaries, 'prethreshold': prethreshold, 'rank_training_pairs': same_frame_pairs,
               'gate_training': gate_support, 'chosen_learned_modes_on_validation': selection, 'candidate_counts': count,
               'extra_feature_counts': missing, 'split':audit, 'train_frame_count':len(training),
               'train_labels':dict(Counter(str(r['label']) for r in training)), 'proposal_top_k':TOP_K,
               'train_frame_order_sha256':sha256('\n'.join(r['id'] for r in training).encode()).hexdigest(),
               'frozen_qwen_checkpoint': str(checkpoint), 'test_dates_previously_used_for_diagnostics': True})
    print('Completed separate ranking and release training.', flush=True)


if __name__ == '__main__':
    main()
