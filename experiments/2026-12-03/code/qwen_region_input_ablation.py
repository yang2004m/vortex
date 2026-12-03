"""Compare Qwen region inputs with fixed detector proposals and matched training."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import groupby
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch

from aurora_qwen.adapters import Instruct, image_with_limit, loaded, render_request
from aurora_qwen.five_view_experiment import fit_head, read_frames
from aurora_qwen.prompts import Request
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import logits, training_records
from hybrid_b_prompt_rescue import calibrate, decide, measures
from qwen_candidate_review import FIXED_REQUEST, crop, full_image, request
from strict_date_recheck import batch_features, paired_stats


MODES = ('original', 'dense_crop', 'marked_full')
BUDGETS = (.03, .04, .05)
TRAIN_PER_CLASS = 800


def visual_request(frames, item, mode, side):
    if mode == 'original':
        return request(frames, item, None)
    image = full_image(frames[item['frame']]['path'])
    roi = crop(image, item['box'])
    full = image_with_limit(image, side)
    if mode == 'dense_crop':
        # Increase visual sampling of the same RGB crop while leaving the overview unchanged.
        factor = min(384. / (roi.width * roi.height) ** .5, 640. / max(roi.size))
        size = tuple(max(1, round(value * factor)) for value in roi.size)
        roi = roi.resize(size, Image.Resampling.LANCZOS)
    else:
        full = full.copy()
        x1, y1, x2, y2 = item['box']
        sx, sy = full.width / image.width, full.height / image.height
        box = (max(0, round(x1 * sx) - 2), max(0, round(y1 * sy) - 2),
               min(full.width - 1, round(x2 * sx) + 2), min(full.height - 1, round(y2 * sy) + 2))
        ImageDraw.Draw(full).rectangle(box, outline=(255, 53, 226), width=2)
    return Request([full, roi], ['full', 'candidate'], FIXED_REQUEST, [], 2)


def record_key(row):
    return f"{row['frame']}|{','.join(map(str, row['box']))}"


def training_subset(rows):
    rng = random.Random(42)
    groups = {}
    for label in (0, 1):
        group = [row for row in rows if row['target'] == label]
        rng.shuffle(group)
        groups[label] = group[:TRAIN_PER_CLASS]
    return [*groups[0], *groups[1]]


def from_cache(folder, records):
    values = {}
    for part, items in records.items():
        with np.load(folder / f'features-{part}.npz', allow_pickle=False) as bank:
            lookup = {key: i for i, key in enumerate(bank['ids'].tolist())}
            values[part] = bank['vectors'][[lookup[record_key(row)] for row in items]]
    return values


def extract(model, original_cfg, mode, frames, records, out, batch):
    side = original_cfg.models['image_side']
    model.cfg = replace(original_cfg, models={**original_cfg.models, 'image_side': 640}) if mode == 'dense_crop' else original_cfg
    vectors = {}
    for part, items in records.items():
        path = out / f'vectors-{mode}-{part}.npz'
        ids = [record_key(row) for row in items]
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved['ids'].tolist() != ids:
                    raise ValueError(f'Cached crop requests changed for {mode} {part}')
                vectors[part] = saved['vectors']
            continue
        blocks = []
        for start in range(0, len(items), batch):
            requests = [visual_request(frames, row, mode, side) for row in items[start:start + batch]]
            blocks.append(batch_features(model, requests))
            if start % (batch * 32) == 0 or start + batch >= len(items):
                print(f'{mode} {part}: {min(start + batch, len(items))}/{len(items)}', flush=True)
        vectors[part] = np.concatenate(blocks)
        np.savez(path, ids=np.asarray(ids), vectors=vectors[part])
    return vectors


def tokens_by_image(wrapper, cfg, frames, rows):
    output = {}
    for mode in MODES:
        model_cfg = replace(cfg, models={**cfg.models, 'image_side': 640}) if mode == 'dense_crop' else cfg
        counts = []
        for row in rows:
            visual = visual_request(frames, row, mode, cfg.models['image_side'])
            encoded, _ = render_request(wrapper.processor, visual, model_cfg)
            merge = wrapper.processor.image_processor.merge_size
            counts.append((encoded['image_grid_thw'].prod(-1) // (merge * merge)).tolist())
        output[mode] = {'examples': len(counts), 'median_overview_and_crop_tokens': np.median(counts, axis=0).tolist()}
    return output


def score_rows(rows, values):
    return [{**row, 'logit': score} for row, score in zip(rows, values, strict=True)]


def diagnostic_curves(rows):
    ordered = sorted(rows, key=lambda row: -row['logit'])
    hits = false = 0
    best = {str(n): 0 for n in (13, 18)}
    for _, group in groupby(ordered, key=lambda row: row['logit']):
        for row in group:
            hits += bool(row['label'] and row['iou'] >= .5)
            false += not row['label']
        for n in best:
            if false <= int(n):
                best[n] = hits
    return best


def test_arm(mode, heads, source, out):
    result = {}
    for name, values in heads.items():
        pick = {part: score_rows(source[part], values[part]) for part in ('val', 'test')}
        result[name] = {'test_score_sweep_diagnostic': diagnostic_curves(pick['test'])}
        for budget in BUDGETS:
            _, threshold = calibrate(pick['val'], budget)
            final = {part: decide(pick[part], threshold) for part in ('val', 'test')}
            result[name][str(budget)] = {'threshold': threshold,
                 **{part: measures(items, source[part]) for part, items in final.items()},
                 'test_paired_vs_frozen_routing_reference': paired_stats(source['test'], final['test'])}
            write_jsonl(out / f'test-{mode}-{name}-{budget}.jsonl', final['test'])
        m = result[name]['0.05']['test']
        print(mode, name, '5% validation budget', m['hits'], 'false boxes', m['false_boxes'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'train_top5', 'old_b', 'hybrid', 'features', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    selected = read_json(args.old_b / 'selected-epoch.json')
    checkpoint = args.old_b / f"epoch-{selected['epoch']:02d}"
    state = torch.load(checkpoint / 'head.pt', map_location='cpu', weights_only=True)
    source = {part: read_jsonl(args.hybrid / f'{part}-0.05-hybrid.jsonl') for part in ('val', 'test')}
    for part, rows in source.items():
        if [row['id'] for row in rows] != [row['id'] for row in frames.values() if row['split'] == part]:
            raise ValueError(f'Frozen candidate and manifest mismatch: {part}')
    records = {'train': training_subset(training_records(args.train_top5, frames)),
               **{part: [{'frame': r['id'], 'box': r['candidate']['box']} for r in rows] for part, rows in source.items()}}
    cached = from_cache(args.features, records)
    labels = [row['target'] for row in records['train']]
    cfg = configuration(args.config)
    report = {'setup': {'train_classes': dict(Counter(labels)), 'test_and_val_candidate_origin': 'frozen hybrid selected box',
                        'checkpoint': str(checkpoint), 'batch': args.batch, 'bf16': True,
                        'whole_side_limit': cfg.models['image_side'], 'dense_crop_target_sqrt_pixels': 384,
                        'dense_crop_long_side_limit': 640, 'new_source_pixels_in_dense_crop': False}, 'modes': {}}
    with loaded(lambda: Instruct(cfg, checkpoint / 'adapter')) as wrapper, torch.inference_mode():
        report['token_check'] = tokens_by_image(wrapper, cfg, frames, records['val'][::64])
        write_json(args.out / 'setup.json', {'setup': report['setup'], 'token_check': report['token_check']})
        print('Visual tokens', report['token_check'], flush=True)
        inputs = {mode: extract(wrapper, cfg, mode, frames, records, args.out, args.batch) for mode in MODES[1:]}
    for mode in MODES:
        vectors = cached if mode == 'original' else inputs[mode]
        fitted = fit_head(vectors['train'], labels)
        np.savez(args.out / f'head-{mode}.npz', **fitted)
        arms = {'frozen_head': {part: logits(vectors[part], state) for part in ('val', 'test')},
                'refit_head': {part: (((vectors[part] - fitted['mean']) / fitted['scale']) @ fitted['weight']
                                      + fitted['bias']).tolist() for part in ('val', 'test')}}
        report['modes'][mode] = test_arm(mode, arms, source, args.out)
    write_json(args.out / 'summary.json', report)
    print('Completed region input ablation.', flush=True)


if __name__ == '__main__':
    main()
