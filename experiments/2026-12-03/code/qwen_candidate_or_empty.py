"""Fit candidate-vs-empty decision models on the same frozen Top-3 evidence."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aurora_qwen.five_view_experiment import read_frames, select_threshold
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import logits
from qwen_region_input_ablation import diagnostic_curves, record_key
from qwen_separate_rank_release import training_frames
from strict_date_recheck import paired_stats, split_audit


K = 3
SEEDS = (42, 43, 44)
BUDGETS = (.03, .04, .05)
MODES = ('B_shared_bce', 'C_set_scalar_empty', 'C_set_context_empty')


def evidence_bank(base, extra, part):
    banks = {}
    for path in (base / f'features-{part}.npz', extra / f'new-vectors-{part}.npz'):
        with np.load(path, allow_pickle=False) as f:
            ids, vectors = f['ids'].tolist(), f['vectors']
        banks.update({key: vector for key, vector in zip(ids, vectors, strict=True)})
    return banks


def part_store(rows, views, size, state):
    n = len(rows)
    vectors = np.zeros((n, K, state['weight'].shape[1]), dtype=np.float32)
    raw = np.zeros((n, K, 6), dtype=np.float32)
    valid = np.zeros((n, K), dtype=bool)
    target = np.zeros((n, K), dtype=bool)
    for i, row in enumerate(rows):
        options = row['candidates'][:K]
        if not options:
            raise ValueError(f'No proposals available for {row["id"]}')
        w, h = size[row['id']]
        for j, box in enumerate(options):
            key = record_key({'frame': row['id'], 'box': box['box']})
            if key not in views:
                raise KeyError(f'Frozen evidence missing for {key}')
            x1, y1, x2, y2 = box['box']
            vectors[i, j] = views[key]
            raw[i, j, 1:] = (box['score'], np.log(max((x2-x1)*(y2-y1)/(w*h), 1e-7)),
                               (x1+x2)/(2*w)-.5, (y1+y2)/(2*h)-.5, float(box['view'] == 'full'))
            valid[i, j] = True
            target[i, j] = bool(row['label'] and box['iou'] >= .50)
    raw[:, :, 0] = np.asarray(logits(vectors.reshape(-1, vectors.shape[-1]), state)).reshape(n, K)
    return {'rows': rows, 'vectors': vectors, 'raw': raw, 'valid': valid, 'target': target}


def process(parts):
    train = parts['train']
    vectors = train['vectors'][train['valid']]
    mean = vectors.mean(0)
    v = vectors - mean
    matrix = v @ np.random.default_rng(42).standard_normal((v.shape[1], 32), dtype=np.float32)
    q = np.linalg.qr(matrix, mode='reduced')[0]
    pca = np.linalg.svd(q.T @ v, full_matrices=False)[2][:24].T

    def augment(part):
        return np.concatenate((part['raw'], (part['vectors'] - mean) @ pca), axis=-1)

    development = augment(train)[train['valid']]
    center, scale = development.mean(0), development.std(0).clip(1e-4)
    for part in parts.values():
        part['x'] = torch.from_numpy((augment(part)-center)/scale)
        part['keep'] = torch.from_numpy(part['valid'])
        part['hit'] = torch.from_numpy(part['target'])
    return {'feature_mean': mean, 'pca': pca, 'center': center, 'scale': scale}


class Choice(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(dim, 24), nn.Tanh())
        self.candidate = nn.Linear(24, 1)
        nn.init.zeros_(self.candidate.weight)
        nn.init.zeros_(self.candidate.bias)
        if mode == 'C_set_scalar_empty':
            self.empty_bias = nn.Parameter(torch.tensor(0.))
        elif mode == 'C_set_context_empty':
            self.empty = nn.Sequential(nn.Linear(48 + 3, 16), nn.Tanh(), nn.Linear(16, 1))
            self.interaction = nn.Sequential(nn.Linear(24 * 3, 16), nn.Tanh(), nn.Linear(16, 1))
            for layer in (self.empty[-1], self.interaction[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x, valid):
        h = self.encoder(x)
        score = x[:, :, 0] + self.candidate(h).squeeze(-1)
        empty = score.new_zeros(len(score))
        if self.mode == 'C_set_context_empty':
            valid_h = valid.unsqueeze(-1)
            avg = (h * valid_h).sum(1)/valid_h.sum(1).clamp_min(1)
            mx = h.masked_fill(~valid_h, -1e6).amax(1)
            summary = torch.cat((avg, mx), dim=-1)
            content = torch.cat((h, summary[:, None, :].expand(-1, h.shape[1], -1)), dim=-1)
            score = score + self.interaction(content).squeeze(-1)
            base = x[:, :, 0].masked_fill(~valid, -1e6).amax(1)
            dino = x[:, :, 1].masked_fill(~valid, -1e6).amax(1)
            empty = self.empty(torch.cat((summary, base[:,None], dino[:,None], valid.sum(1,keepdim=True)/K), dim=-1)).squeeze(-1)
        elif self.mode == 'C_set_scalar_empty':
            empty = empty + self.empty_bias
        return score.masked_fill(~valid, -1e6), empty


def objective(mode, candidates, empty, valid, truth):
    if mode == 'B_shared_bce':
        return F.binary_cross_entropy_with_logits(candidates[valid], truth[valid].float())
    action = torch.cat((candidates, empty[:,None]), dim=1)
    accepted = torch.cat((truth, ~truth.any(1, keepdim=True)), dim=1)
    return (torch.logsumexp(action, dim=1)-torch.logsumexp(action.masked_fill(~accepted, -1e6), dim=1)).mean()


def output_rows(part, winner, score):
    out = []
    for frame, index, value in zip(part['rows'], winner, score, strict=True):
        candidates = frame['candidates'][:K]
        out.append({'id':frame['id'], 'date':frame['date'], 'label':frame['label'], 'logit':float(value),
                    'candidate':candidates[int(index)], 'iou':candidates[int(index)]['iou'],
                    'candidate_rank':int(index)+1, 'pool_iou':max(c['iou'] for c in candidates)})
    return out


@torch.inference_mode()
def predict(model, part):
    model.eval()
    score, empty = model(part['x'], part['keep'])
    ranked, index = score.max(1)
    return output_rows(part, index.tolist(), (ranked-empty).tolist())


def decision(rows, threshold):
    return [{**row, 'output_iou': row['iou'] if row['logit'] >= threshold else 0.,
             'boxes': [row['candidate']['box']] if row['logit'] >= threshold else []} for row in rows]


def measures(rows):
    positive = [r for r in rows if r['label']]
    negative = [r for r in rows if not r['label']]
    stats = {'frames': len(rows), 'positive':len(positive), 'negative':len(negative),
             'wrong_on_positive':sum(bool(r['boxes']) and r['output_iou'] < .5 for r in positive),
             'negative_false_boxes':sum(bool(r['boxes']) for r in negative)}
    for cut in (.50,.75):
        stats[str(cut)] = {'hits':sum(r['output_iou'] >= cut for r in positive),
                           'selected_correct':sum(r['iou'] >= cut for r in positive),
                           'proposal_misses':sum(r['pool_iou'] < cut for r in positive),
                           'rank_misses_when_available':sum(r['pool_iou']>=cut and r['iou']<cut for r in positive),
                           'correct_candidates_rejected':sum(r['iou']>=cut and not r['boxes'] for r in positive)}
    return stats


def train(mode, seed, parts, out, epochs):
    torch.manual_seed(seed)
    train = parts['train']
    model = Choice(train['x'].shape[-1], mode)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.025)
    best = None
    logs = []
    for epoch in range(1, epochs+1):
        model.train()
        train_loss = []
        for sample in torch.randperm(len(train['rows']), generator=rng).split(48):
            order = torch.rand((len(sample), K), generator=rng).argsort(dim=1)
            features = train['x'][sample].gather(1, order[:,:,None].expand(-1,-1,train['x'].shape[-1]))
            mask = train['keep'][sample].gather(1,order)
            truth = train['hit'][sample].gather(1,order)
            candidates, empty = model(features, mask)
            loss = objective(mode, candidates, empty, mask, truth)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite decision loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_loss.append(float(loss.detach()))
        val = predict(model, parts['val'])
        threshold = select_threshold(val, .05)
        m = measures(decision(val, threshold))
        score = m['0.5']['hits'], -m['negative_false_boxes'], -epoch
        event = {'epoch':epoch, 'loss':float(np.mean(train_loss)), 'val_hits':score[0], 'val_false':-score[1]}
        logs.append(event)
        if best is None or score > best[0]:
            best = score, {name: val.detach().clone() for name, val in model.state_dict().items()}
    model.load_state_dict(best[1])
    print(mode, seed, 'validation-selected', logs[-best[0][2]-1], flush=True)
    torch.save(model.state_dict(), out / f'{mode}-{seed}.pt')
    write_jsonl(out / f'{mode}-{seed}-learning.jsonl', logs)
    return model, logs[-best[0][2]-1]['epoch']


@torch.inference_mode()
def permutation_check(model, part):
    model.eval()
    original, empty = model(part['x'], part['keep'])
    test, reversed_empty = model(part['x'].flip(1), part['keep'].flip(1))
    difference = max(float((test.flip(1)-original).abs().max()), float((empty-reversed_empty).abs().max()))
    if difference > 1e-4:
        raise ValueError(f'Candidate scores depend on proposal ordering: {difference}')
    return difference


def evaluate(name, predictions, directory, reference=None):
    report = {'posthoc_max_hits_at_test_13_and_18': diagnostic_curves(predictions['test'])}
    for budget in BUDGETS:
        threshold = select_threshold(predictions['val'], budget)
        rounds = {part:decision(rows, threshold) for part,rows in predictions.items()}
        item = {'threshold':threshold, **{part:measures(rows) for part,rows in rounds.items()}}
        if reference is not None and budget == .05:
            item['paired_vs_frozen_qwen'] = paired_stats(reference, rounds['test'])
        report[str(budget)] = item
        write_jsonl(directory / f'{name}-{budget}-test.jsonl', rounds['test'])
    item = report['0.05']['test']
    print(name, item['0.5'], 'false non-vortex boxes', item['negative_false_boxes'], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','train_top5','pool','old_b','feature_base','feature_extra','out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    split = split_audit({p:[r for r in frames.values() if r['split']==p] for p in ('train','val','test')})
    sizes = {r['frame_id']:r['size_wh'] for r in read_jsonl(args.manifest) if r['frame_id'] in frames}
    by_part = {'train':training_frames(read_jsonl(args.train_top5), frames),
               **{p:read_jsonl(args.pool/f'{p}-top5.jsonl') for p in ('val','test')}}
    for p in ('val','test'):
        if [r['id'] for r in by_part[p]] != [r['id'] for r in frames.values() if r['split']==p]:
            raise ValueError(f'Fixed shortlist does not match {p} partition')
    selected = read_json(args.old_b/'selected-epoch.json')['epoch']
    state = torch.load(args.old_b/f'epoch-{selected:02d}'/'head.pt',map_location='cpu',weights_only=True)
    parts = {p:part_store(rows,evidence_bank(args.feature_base,args.feature_extra,p),sizes,state) for p,rows in by_part.items()}
    report = {'split':split,'samples':{p:{'frames':len(data['rows']),'proposals':int(data['valid'].sum()),
                   'valid_target_frames':int(data['target'].any(1).sum())} for p,data in parts.items()},
              'training':{'max_candidates':K,'seeds':SEEDS,'epochs':args.epochs,'old_epoch':selected,
                          'learned_representation':'train-only PCA-24 plus old local logit and detector geometry',
                          'image_models_frozen':True},'systems':{}}
    write_json(args.out/'setup.json', {k:v for k,v in report.items() if k != 'systems'})
    np.savez(args.out/'feature_scaling.npz', **process(parts))
    ref = None
    for i,name in ((1,'A_fixed_dino'),(0,'B_frozen_local_top3')):
        scores = {}
        for p,part in parts.items():
            if p=='train':
                continue
            values = np.where(part['valid'], part['raw'][:,:,i], -np.inf)
            scores[p] = output_rows(part, values.argmax(1), values.max(1))
        report['systems'][name] = evaluate(name,scores,args.out)
        if i==0:
            ref = decision(scores['test'],select_threshold(scores['val'],.05))
    for mode in MODES:
        report['systems'][mode] = {}
        for seed in SEEDS:
            model, epoch = train(mode, seed, parts, args.out, args.epochs)
            order_check = permutation_check(model, parts['test'])
            scored = {p:predict(model,parts[p]) for p in ('val','test')}
            report['systems'][mode][str(seed)] = {'selected_epoch':epoch,'max_reversal_score_delta':order_check,
                                                   **evaluate(f'{mode}-{seed}',scored,args.out,ref)}
    write_json(args.out/'summary.json', report)
    print('Completed frozen candidate-or-empty experiment.',flush=True)


if __name__ == '__main__':
    main()
