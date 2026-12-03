"""Train candidate-review heads for hard positives and localization negatives."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import iou
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hybrid_b_prompt_rescue import calibrate, decide, features, join_inputs, measures, prediction_rows, uncertainty
from qwen_candidate_review import request
from strict_date_recheck import batch_features, split_audit


EPOCHS = 5
SEED = 42
MODES = ('top1_control', 'augmented_bce', 'hard_weighted', 'hard_weighted_pair')
BUDGETS = (.03, .04, .05)


def training_records(path, frames):
    records = []
    for row in read_jsonl(path):
        key = row['id']
        frame = frames[key]
        if frame['split'] != 'train' or row['label'] != frame['label']:
            raise ValueError(f'Ineligible training frame {key}')
        candidates = row['candidates']
        if not candidates:
            continue
        def add(box, overlap, role, rank=None):
            records.append({'frame': key, 'box': box, 'iou': overlap, 'role': role, 'rank': rank,
                            'label': frame['label'], 'target': int(frame['label'] and overlap >= .5)})
        top = candidates[0]
        add(top['box'], top['iou'], 'top1', 1)
        if not frame['label']:
            continue
        wrong = max(((rank, item) for rank, item in enumerate(candidates[1:], 2) if item['iou'] < .5),
                    key=lambda hit: (hit[1]['iou'] >= .20, hit[1]['score']), default=None)
        if wrong:
            rank, item = wrong
            add(item['box'], item['iou'], 'same_frame_wrong', rank)
        # A true crop for frames where the highest detector proposal misses or partly covers the region.
        if top['iou'] < .75:
            positive = next(((rank, item) for rank, item in enumerate(candidates[1:], 2) if item['iou'] >= .5), None)
            if positive:
                rank, item = positive
                add(item['box'], item['iou'], 'alternate_detector_true', rank)
            else:
                gt = max(frame['boxes'], key=lambda box: iou(box, top['box']))
                add(gt, 1., 'gt_true')
    return records


def held_records(rows):
    selected = []
    for row in rows:
        for source in ('fixed', 'dynamic'):
            box = row[source]
            if box is not None:
                selected.append({'frame': row['id'], 'box': box['box'], 'source': source})
    return selected


def extract(cfg, adapter, frames, inputs, folder, batch):
    vectors = {}
    with loaded(lambda: Instruct(cfg, adapter)) as model, torch.inference_mode():
        for part, records in inputs.items():
            cached = folder / f'features-{part}.npz'
            ids = [f"{r['frame']}|{','.join(map(str, r['box']))}" for r in records]
            if cached.is_file():
                with np.load(cached, allow_pickle=False) as saved:
                    if saved['ids'].tolist() != ids:
                        raise ValueError(f'Mismatched feature cache {part}')
                    vectors[part] = saved['vectors']
                continue
            blocks = []
            for start in range(0, len(records), batch):
                items = records[start:start + batch]
                blocks.append(batch_features(model, [request(frames, row, None) for row in items]))
                if start % (batch * 32) == 0 or start + batch >= len(records):
                    print(f'Qwen BF16 candidate features {part} {min(start + batch, len(records))}/{len(records)}', flush=True)
            vectors[part] = np.concatenate(blocks)
            np.savez(cached, ids=np.asarray(ids), vectors=vectors[part])
    return vectors


def sample_spec(records, prior, threshold):
    positives, negatives = defaultdict(list), defaultdict(list)
    weights = np.ones(len(records), dtype=np.float32)
    counts = Counter()
    for i, (row, logit) in enumerate(zip(records, prior, strict=True)):
        if row['target']:
            positives[row['frame']].append(i)
            if row['role'] != 'gt_true' and logit < threshold:
                weights[i] = 2.
                counts['hard_detector_positive'] += 1
        else:
            if row['label']:
                negatives[row['frame']].append(i)
            if row['label'] and (row['iou'] >= .20 or logit >= threshold):
                weights[i] = 2.
                counts['hard_localization_negative'] += 1
            if not row['label'] and logit >= threshold:
                weights[i] = 2.
                counts['hard_background_negative'] += 1
    pairs = [(min(items, key=lambda i: prior[i]), max(negatives[key], key=lambda i: prior[i]))
             for key, items in positives.items() if negatives[key]]
    return weights, np.asarray(pairs, dtype=np.int64), counts


def train_head(mode, records, vectors, state, weights, pairs):
    torch.manual_seed(SEED)
    values = torch.as_tensor(vectors, device='cuda')
    target = values.new_tensor([r['target'] for r in records])
    indices = np.asarray([i for i, r in enumerate(records)
                          if mode != 'top1_control' or (r['rank'] == 1 and (not r['label'] or
                                                       r['iou'] <= .20 or r['iou'] >= .50))])
    indices = torch.as_tensor(indices, device='cuda')
    weight = torch.as_tensor(weights if mode.startswith('hard') else np.ones_like(weights), device='cuda')
    pairs = torch.as_tensor(pairs, device='cuda')
    head = torch.nn.Linear(values.shape[1], 1, device='cuda')
    head.load_state_dict(state)
    optim = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=.01)
    events = []
    for epoch in range(1, EPOCHS + 1):
        order = indices[torch.randperm(len(indices), device='cuda')]
        pair_order = torch.randperm(len(pairs), device='cuda')
        losses = []
        for j, batch in enumerate(order.split(128)):
            logits = head(values[batch]).squeeze(-1)
            pointwise = F.binary_cross_entropy_with_logits(logits, target[batch], reduction='none')
            loss = (weight[batch] * pointwise).sum() / weight[batch].sum()
            if mode == 'hard_weighted_pair' and len(pairs):
                sampled = pairs[pair_order[(j * 32 + torch.arange(32, device='cuda')) % len(pairs)]]
                paired = head(values[sampled]).squeeze(-1)
                loss = loss + .25 * F.softplus(1. - (paired[:, 0] - paired[:, 1])).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(float(loss.detach()))
        new_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        event = {'mode': mode, 'epoch': epoch, 'mean_loss': float(np.mean(losses)), 'items': len(indices)}
        events.append((new_state, event))
        print('Head training', event, flush=True)
    return events


def logits(vectors, state):
    return (vectors @ state['weight'].numpy().ravel() + float(state['bias'].item())).tolist()


def assign(rows, inputs, values):
    by_id = {row['id']: {**row, 'fixed': dict(row['fixed']), 'dynamic': dict(row['dynamic']) if row['dynamic'] else None}
             for row in rows}
    for item, value in zip(inputs, values, strict=True):
        by_id[item['frame']][item['source']]['local_logit'] = value
    return list(by_id.values())


def evaluate_state(state, rows, inputs, vectors, frozen_policy, part):
    scored = assign(rows[part], inputs[part], logits(vectors[part], state))
    return evaluate(scored, frozen_policy)


def evaluate(rows, frozen_policy):
    center = np.asarray(frozen_policy['normalization']['mean'])
    scale = np.asarray(frozen_policy['normalization']['std'])
    result = {}
    for budget in BUDGETS:
        rule = frozen_policy['budgets'][str(budget)]
        # Routing uses the original B review so the intervention changes only the new local score.
        old = [{**r, 'fixed': {**r['fixed'], 'local_logit': r['old_local_logit']}} for r in rows]
        old_f, old_s, _ = features(old, center, scale, rule['weights'])
        route = np.asarray([r['dynamic_called_in_cache'] for r in rows]) & (
            uncertainty(old_f, old_s, rule['fixed_threshold']) <= rule['call_cutoff'])
        f, s, e = features(rows, center, scale, rule['weights'])
        result[str(budget)] = {'fixed_local': prediction_rows(rows, f[:, 0]),
                               'hybrid': prediction_rows(rows, s, e, route, rule['dynamic_penalty'])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'pool', 'old_b', 'complement', 'train_top5', 'hybrid', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    parts = {part: [r for r in frames.values() if r['split'] == part] for part in ('train', 'val', 'test')}
    audit = split_audit(parts)
    selected = read_json(args.old_b / 'selected-epoch.json')
    checkpoint = args.old_b / f"epoch-{selected['epoch']:02d}"
    rows = {part: join_inputs(part, parts[part], args, checkpoint) for part in ('val', 'test')}
    for part, items in rows.items():
        for row in items:
            row['old_local_logit'] = row['fixed']['local_logit']
    inputs = {'train': training_records(args.train_top5, frames),
              **{part: held_records(group) for part, group in rows.items()}}
    print('Candidate records', {part: len(v) for part, v in inputs.items()}, flush=True)
    roles = Counter(f"{r['role']}:{r['target']}" for r in inputs['train'])
    write_json(args.out / 'setup.json', {'split': audit, 'counts': {p: len(v) for p, v in inputs.items()},
               'training_roles': dict(roles), 'checkpoint': str(checkpoint), 'epochs': EPOCHS,
               'batch': args.batch, 'bf16': True, 'backbone_frozen': True, 'seed': SEED})
    state = torch.load(checkpoint / 'head.pt', map_location='cpu', weights_only=True)
    vectors = extract(configuration(args.config), checkpoint / 'adapter', frames, inputs, args.out, args.batch)
    prior = logits(vectors['train'], state)
    weights, pairs, hard_counts = sample_spec(inputs['train'], prior, selected['metrics']['0.05']['threshold'])
    print('Hard examples', hard_counts, 'same-frame training pairs', len(pairs), flush=True)
    write_json(args.out / 'hard-sample-counts.json', {'counts': dict(hard_counts), 'same_frame_pairs': len(pairs)})
    frozen_policy = read_json(args.hybrid / 'summary.json')
    logs, models, results = [], {}, {}
    for mode in MODES:
        models[mode] = train_head(mode, inputs['train'], vectors['train'], state, weights, pairs)
    selections = {}
    for budget in BUDGETS:
        tag = str(budget)
        per_policy = {}
        for mode, epochs in models.items():
            per_policy[mode] = {}
            for candidate_state, event in epochs:
                validation = evaluate_state(candidate_state, rows, inputs, vectors, frozen_policy, 'val')[tag]
                for policy, pred in validation.items():
                    criterion, threshold = calibrate(pred, budget)
                    logs.append({**event, 'policy': policy, 'budget': budget, 'val_hits': criterion[0],
                                 'val_false_boxes': -criterion[1], 'threshold': threshold})
                    previous = per_policy[mode].get(policy)
                    if previous is None or criterion > previous[0]:
                        per_policy[mode][policy] = criterion, threshold, candidate_state, event['epoch']
        selections[tag] = per_policy
    write_jsonl(args.out / 'training-validation.jsonl', logs)
    selection_metadata = {tag: {mode: {policy: {'validation_hits': result[0][0], 'validation_false': -result[0][1],
                    'threshold': result[1], 'epoch': result[3]} for policy, result in policies.items()}
                    for mode, policies in variants.items()} for tag, variants in selections.items()}
    write_json(args.out / 'validation-selection.json', selection_metadata)
    for tag, variants in selections.items():
        results[tag] = {}
        for mode, policies in variants.items():
            results[tag][mode] = {}
            for policy, (_, threshold, candidate_state, epoch) in policies.items():
                test = evaluate_state(candidate_state, rows, inputs, vectors, frozen_policy, 'test')[tag][policy]
                final = decide(test, threshold)
                reference = read_jsonl(args.hybrid / 'test-old_b.jsonl')
                metric = measures(final, reference)
                results[tag][mode][policy] = metric
                write_jsonl(args.out / f'test-{tag}-{mode}-{policy}.jsonl', final)
                torch.save(candidate_state, args.out / f'head-{tag}-{mode}-{policy}.pt')
                print(tag, mode, policy, 'E', epoch, 'test hits', metric['hits'], 'false boxes', metric['false_boxes'], flush=True)
    write_json(args.out / 'summary.json', {'test': results, 'selection': selection_metadata,
               'previous_hybrid': {k: v['test']['hybrid'] for k, v in frozen_policy['budgets'].items()}})
    print('Hard candidate head experiment complete.', flush=True)


if __name__ == '__main__':
    main()
