"""Audit auxiliary region scores from the validation-selected evidence LoRA."""

import argparse
from pathlib import Path

import numpy as np
import torch

from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
import qwen_b_fresh_lora as local
from qwen_region_evidence_lora import EVIDENCE, annotation_targets, infer, initialize
from qwen_region_input_ablation import visual_request


def auc(values, targets):
    scores = np.asarray(values)
    labels = np.asarray(targets, dtype=bool)
    if not labels.any() or labels.all():
        return None
    delta = scores[labels, None] - scores[~labels]
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


def report_binary(rows, score, target):
    known = [r for r in rows if r[target] >= 0]
    return {'known': len(known), 'positive': sum(r[target] == 1 for r in known),
            'negative': sum(r[target] == 0 for r in known),
            'auc': auc([r[score] for r in known], [r[target] for r in known])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'old_b', 'hybrid', 'lora', 'config', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    annotations = {r['frame_id']: r for r in read_jsonl(args.manifest) if r.get('split') in ('val', 'test')}
    old = read_json(args.old_b / 'selected-epoch.json')['epoch']
    trained = read_json(args.lora / 'summary.json')['evidence']['selected']['epoch']
    cfg = configuration(args.config)
    local.request = lambda frames, item, refs: visual_request(frames, item, 'original', cfg.models['image_side'])
    wrapper, model, head = initialize(cfg, args.old_b / f'epoch-{old:02d}', 'evidence')
    local.restore(args.lora / 'evidence' / f'epoch-{trained:02d}', model, head)
    def scores(items):
        return local.scores(model, wrapper.processor, cfg, head, frames, items)
    result = {'epoch': trained, 'head_scores': {}}
    for part in ('val', 'test'):
        rows = read_jsonl(args.hybrid / f'{part}-0.05-hybrid.jsonl')
        values = infer(model, head, scores, rows, 6)
        audited = []
        for row, vector in zip(rows, values, strict=True):
            targets = annotation_targets({'box': row['candidate']['box']}, annotations[row['id']])
            audited.append({'id': row['id'], 'label': row['label'], 'iou': row['iou'], 'main': float(vector[0]),
                'previous_local': row['candidate']['local_logit'], 'quality': float(vector[2]),
                **{name: float(score) for name, score in zip(('morphology', *EVIDENCE), [vector[1], *vector[3:]], strict=True)},
                **{f'{name}_target': value for name, value in zip(('morphology', *EVIDENCE), targets, strict=True)}})
        write_jsonl(args.out / f'{part}-auxiliary-scores.jsonl', audited)
        positive = [r for r in audited if r['label']]
        result['head_scores'][part] = {'vortex_only_iou50_auc': {key: auc([r[key] for r in positive],
                  [r['iou'] >= .5 for r in positive]) for key in ('main', 'quality', 'previous_local')},
                 'weak_region_label_metrics': {key: report_binary(audited, key, f'{key}_target') for key in ('morphology', *EVIDENCE)}}
        print(part, result['head_scores'][part], flush=True)
    wrapper.close()
    write_json(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
