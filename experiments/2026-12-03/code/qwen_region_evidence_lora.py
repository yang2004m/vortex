"""Compare binary and region-evidence LoRA on identical candidate inputs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import iou
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import _setup_lora
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import training_records
from hybrid_b_prompt_rescue import calibrate, decide, measures
import qwen_b_fresh_lora as local
from qwen_region_input_ablation import diagnostic_curves, score_rows, visual_request
from strict_date_recheck import paired_stats, split_audit


BUDGETS = (.03, .04, .05)
EVIDENCE = {
    'returning_arm': (r'绕回|回卷|返卷|返回段|回折段|回勾|扣回|兜回|弯回来|折回来|回勾状', r'回卷|回勾|返回段|弯回来|折回来'),
    'connected_arm': (r'接回|重新接上|连续.{0,3}回卷|连成.{0,4}回卷|与.{1,12}相连', r'相连|会合|接上|汇合|收束'),
    'enclosed_dark_area': (r'暗[心核腔兜].{0,10}(被|落在).{0,10}(围|兜|包)|把.{0,10}暗[心核区].{0,8}(围|兜|包)|包围.{0,8}暗', r'围住|包围|围拢|合拢|闭合'),
}
NEGATE = r'没有|从未|并未|并无|未能|未见|不曾|始终没|始终未|不见'
UNCERTAIN = r'看不出|无法确认|很难确认|分不清|不清楚|看不清|难判断'


def text_evidence(description):
    values = []
    for positive, negative in EVIDENCE.values():
        yes = any(not re.search(f'{NEGATE}|{UNCERTAIN}', description[max(0, m.start() - 9):m.end()])
                  for m in re.finditer(positive, description))
        no = bool(re.search(f'(?:{NEGATE})[^，。；]{{0,14}}(?:{negative})|(?:{negative})(?:不住|不上|不拢)',
                            description))
        values.append(float(yes) if yes != no else -1.)
    return values


def annotation_targets(row, annotation):
    supports = [r for r in annotation['regions'] if r['status'] == 'supports_vortex']
    distractors = [r for r in annotation.get('candidate_reviews', []) if r['status'] == 'other_shape']
    best = max(supports + distractors, key=lambda x: iou(row['box'], x['box']), default=None)
    overlap = iou(row['box'], best['box']) if best else 0.
    if best is None or overlap < .35:
        return [-1., -1., -1., -1.]
    description = best.get('caption_zh') or best.get('evidence') or ''
    morphology = float(best['status'] == 'supports_vortex')
    return [morphology, *text_evidence(description)]


def training_set(path, manifest, frames, cap):
    raw = training_records(path, frames)
    annotations = {r['frame_id']: r for r in read_jsonl(manifest) if r.get('split') == 'train'}
    groups = defaultdict(list)
    for row in raw:
        groups[row['frame']].append(row)
    paired, background = [], []
    for frame, rows in groups.items():
        if not frames[frame]['label']:
            background.append(rows[0])
            continue
        good = [r for r in rows if r['target'] and r['role'] != 'gt_true']
        bad = [r for r in rows if not r['target']]
        if good and bad:
            pos = min(good, key=lambda r: (r['iou'] < .50, r['iou']))
            neg = max(bad, key=lambda r: (r['iou'] >= .20, r['iou']))
            paired.append((pos, neg))
    rng = random.Random(42)
    rng.shuffle(paired)
    rng.shuffle(background)
    if len(paired) * 3 < cap or len(background) * 3 < cap:
        raise ValueError('Insufficient matched training candidates')
    def spread_captures(items, first):
        seen, primary, repeated = set(), [], []
        for item in items:
            capture = frames[first(item)['frame']]['capture']
            (repeated if capture in seen else primary).append(item)
            seen.add(capture)
        return primary + repeated
    paired = spread_captures(paired, lambda pair: pair[0])
    background = spread_captures(background, lambda row: row)
    result = [row for (pos, neg), bg in zip(paired[:cap // 3], background[:cap // 3], strict=True)
              for row in (pos, neg, bg)]
    supervised = []
    for row in result:
        morphology, *evidence = annotation_targets(row, annotations[row['frame']])
        supervised.append({**row, 'aux': [morphology, row['iou'] if row['label'] else 0., *evidence]})
    names = ('morphology', 'iou', *EVIDENCE)
    audit = {name: dict(Counter(str(r['aux'][i]) for r in supervised)) if name != 'iou' else {'known': len(supervised)}
             for i, name in enumerate(names)}
    return supervised, audit


def initialize(cfg, checkpoint, mode):
    wrapper = Instruct(cfg)
    model, _ = _setup_lora(wrapper.model, local.RANK, embedding=False)
    width = model.config.text_config.hidden_size
    original_head = torch.nn.Linear(width, 1, device=model.device)
    local.restore(checkpoint, model, original_head)
    if mode == 'binary':
        return wrapper, model, original_head
    head = torch.nn.Linear(width, 2 if mode == 'quality' else 3 + len(EVIDENCE), device=model.device)
    with torch.no_grad():
        head.weight[0].copy_(original_head.weight[0])
        head.bias[0].copy_(original_head.bias[0])
    return wrapper, model, head


def compute_loss(scores, rows, mode):
    target = scores.new_tensor([r['target'] for r in rows])
    if mode == 'binary':
        return F.binary_cross_entropy_with_logits(scores, target)
    base = F.binary_cross_entropy_with_logits(scores[:, 0], target)
    if mode == 'quality':
        overlap = scores.new_tensor([row['iou'] for row in rows])
        return base + .25 * F.binary_cross_entropy_with_logits(scores[:, 1], overlap)
    aux = scores.new_tensor([r['aux'] for r in rows])
    known = (aux >= 0).float()
    losses = F.binary_cross_entropy_with_logits(scores[:, 1:], aux.clamp_min(0), reduction='none')
    parts = (losses * known).sum(0) / known.sum(0).clamp_min(1)
    # Every training triplet uses the order correct proposal, same-frame wrong proposal, background.
    order = scores[:, 0].view(-1, 3)
    pair = F.softplus(1. - (order[:, 0] - order[:, 1])).mean()
    return base + .25 * (parts[0] + parts[1]) + .15 * parts[2:].mean() + .15 * pair


def one_epoch(mode, model, head, run_scores, source, args, opt, folder, epoch):
    model.train()
    head.train()
    groups = list(range(0, len(source), 3))
    random.Random(42 + epoch).shuffle(groups)
    indices = [i for start in groups for i in range(start, start + 3)]
    losses = []
    stride = args.batch * 2
    opt.zero_grad(set_to_none=True)
    for offset in range(0, len(indices), stride):
        chunks = [indices[start:min(start + args.batch, offset + stride)]
                  for start in range(offset, min(offset + stride, len(indices)), args.batch)]
        count = sum(map(len, chunks))
        for chunk in chunks:
            if not chunk:
                continue
            rows = [source[i] for i in chunk]
            loss = compute_loss(run_scores(rows), rows, mode)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite region LoRA training loss')
            (loss * (len(rows) / count)).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1., error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if offset % (stride * 10) == 0 or offset + stride >= len(indices):
            print(f'{mode} epoch {epoch} {min(offset + stride, len(indices))}/{len(indices)} '
                  f'loss {np.mean(losses[-20:]):.4f} vram {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB', flush=True)
    model.save_pretrained(folder / 'adapter', safe_serialization=True)
    torch.save(head.state_dict(), folder / 'head.pt')
    return float(np.mean(losses))


def infer(model, head, run_scores, rows, batch):
    model.eval()
    head.eval()
    inputs = [{'frame': r['id'], 'box': r['candidate']['box']} for r in rows]
    with torch.inference_mode():
        return np.concatenate([run_scores(inputs[i:i + batch]).cpu().numpy() for i in range(0, len(inputs), batch)])


def score_options(values):
    if values.ndim == 1:
        return {'binary': values}
    if values.shape[1] == 2:
        main, quality = (1 / (1 + np.exp(-np.clip(values, -20, 20)))).T
        return {'main': values[:, 0], 'joint': .75 * main + .25 * quality}
    probabilities = 1 / (1 + np.exp(-np.clip(values[:, :3], -20, 20)))
    _, shape, localization = probabilities.T
    return {'main': values[:, 0], 'explicit': .75 * probabilities[:, 0] + .25 * shape * localization}


def calibrations(rows, raw):
    plans = {}
    for policy, values in score_options(raw).items():
        scored = score_rows(rows, values.astype(float).tolist())
        plans[policy] = {}
        for budget in BUDGETS:
            key, cutoff = calibrate(scored, budget)
            plans[policy][str(budget)] = {'threshold': cutoff, 'hits': key[0], 'false_boxes': -key[1]}
    return plans


def run_arm(mode, cfg, checkpoint, frames, groups, train, args, out):
    torch.manual_seed(42)
    wrapper, model, head = initialize(cfg, checkpoint, mode)
    opt = torch.optim.AdamW([{'params': [p for p in model.parameters() if p.requires_grad], 'lr': 1e-5},
                             {'params': list(head.parameters()), 'lr': 1e-4}], weight_decay=.01)

    def run_scores(rows):
        return local.scores(model, wrapper.processor, cfg, head, frames, rows)

    reports = {}
    for epoch in range(1, args.epochs + 1):
        folder = out / f'epoch-{epoch:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        loss = one_epoch(mode, model, head, run_scores, train, args, opt, folder, epoch)
        val_scores = infer(model, head, run_scores, groups['val'], args.batch)
        calibration = calibrations(groups['val'], val_scores)
        reports[str(epoch)] = {'loss': loss, 'validation': calibration}
        write_json(folder / 'validation.json', reports[str(epoch)])
        print(mode, 'epoch', epoch, 'validation', calibration, flush=True)
    best = max((result['validation'][policy]['0.05']['hits'], -result['validation'][policy]['0.05']['false_boxes'],
                -int(epoch), policy) for epoch, result in reports.items() for policy in result['validation'])
    epoch, policy = -best[2], best[3]
    test = groups['test']
    cache = {}

    def evaluate_checkpoint(selected_epoch, selected_policy, folder):
        if selected_epoch not in cache:
            local.restore(out / f'epoch-{selected_epoch:02d}', model, head)
            cache[selected_epoch] = infer(model, head, run_scores, test, args.batch)
        raw_values = cache[selected_epoch]
        test_scores = score_options(raw_values)[selected_policy]
        raw = score_rows(test, test_scores.astype(float).tolist())
        if mode == 'quality':
            for row, values in zip(raw, raw_values, strict=True):
                row['binary_logit'], row['quality_logit'] = (float(value) for value in values)
        folder.mkdir(parents=True, exist_ok=True)
        locked = reports[str(selected_epoch)]['validation'][selected_policy]
        test_all = {}
        for budget, calibration in locked.items():
            rows = decide(raw, calibration['threshold'])
            write_jsonl(folder / f'test-{budget}.jsonl', rows)
            test_all[budget] = {'measures': measures(rows, test), 'paired_vs_hybrid': paired_stats(test, rows)}
        return {'selected': {'epoch': selected_epoch, 'policy': selected_policy}, 'test': test_all,
                'test_same_fp_diagnostic': diagnostic_curves(raw)}

    result = {'epochs': reports, **evaluate_checkpoint(epoch, policy, out)}
    if mode == 'quality':
        result['separate_validation_locked_scores'] = {}
        for name in ('main', 'joint'):
            alt = max((report['validation'][name]['0.05']['hits'], -report['validation'][name]['0.05']['false_boxes'],
                       -int(number)) for number, report in reports.items())
            result['separate_validation_locked_scores'][name] = evaluate_checkpoint(-alt[2], name, out / name)
    wrapper.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'train_top5', 'old_b', 'hybrid', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--train-size', type=int, default=1200)
    parser.add_argument('--arms', nargs='+', choices=('binary', 'evidence', 'quality'), default=('binary', 'evidence'))
    args = parser.parse_args()
    if args.batch % 3 or args.train_size % 3:
        parser.error('Batch and training size must be multiples of three to keep matched triplets together')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    split = split_audit({part: [r for r in frames.values() if r['split'] == part] for part in ('train', 'val', 'test')})
    train, audit = training_set(args.train_top5, args.manifest, frames, args.train_size)
    inputs = {p: read_jsonl(args.hybrid / f'{p}-0.05-hybrid.jsonl') for p in ('val', 'test')}
    for part, rows in inputs.items():
        if [r['id'] for r in rows] != [r['id'] for r in frames.values() if r['split'] == part]:
            raise ValueError(f'Held candidate frames changed: {part}')
    picked = read_json(args.old_b / 'selected-epoch.json')
    checkpoint = args.old_b / f"epoch-{picked['epoch']:02d}"
    cfg = configuration(args.config)
    local.request = lambda frames, item, refs: visual_request(frames, item, 'original', cfg.models['image_side'])
    write_json(args.out / 'setup.json', {'split': split, 'train_items': len(train), 'auxiliary_target_counts': audit,
               'epochs': args.epochs, 'micro_batch': args.batch, 'bf16': True, 'initial_checkpoint': str(checkpoint),
               'known_evidence_source': 'rule-filtered human region captions', 'unknown_target': -1,
               'visual_input': 'unmarked whole frame plus original candidate crop', 'arms': args.arms,
               'training_records_sha256': sha256(json.dumps(train, sort_keys=True).encode()).hexdigest(),
               'quality_loss_weight': .25})
    print('Training examples', len(train), 'auxiliary known and unknown targets', audit, flush=True)
    results = {}
    for mode in args.arms:
        folder = args.out / mode
        folder.mkdir(exist_ok=True)
        results[mode] = run_arm(mode, cfg, checkpoint, frames, inputs, train, args, folder)
        item = results[mode]['test']['0.05']['measures']
        print('Region LoRA', mode, results[mode]['selected'], item['hits'], item['false_boxes'], flush=True)
        write_json(args.out / 'summary.json', results)
        torch.cuda.empty_cache()
    print('Completed region evidence LoRA experiment.', flush=True)


if __name__ == '__main__':
    main()
