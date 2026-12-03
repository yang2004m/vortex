"""Test whether a matching full-frame marker matters when the candidate crop is fixed."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import ImageDraw
import torch

from aurora_qwen.adapters import Instruct, image_with_limit, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import iou
from aurora_qwen.prompts import Request
from aurora_qwen.text_prompt_experiment import configuration
from fusion_experiment import read_json, read_jsonl, write_json, write_jsonl
from hard_candidate_review_20261203 import logits
from hybrid_b_prompt_rescue import calibrate, decide, measures
from qwen_candidate_review import FIXED_REQUEST, crop, full_image
from qwen_region_input_ablation import diagnostic_curves, from_cache, record_key, score_rows
from strict_date_recheck import batch_features, paired_stats


def displaced_mark(box, size):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    options = [(x, y, x + width, y + height)
               for x, y in product((x1, size[0] - x2), (y1, size[1] - y2))]
    if min(iou(box, other) for other in options) > .10:
        options = [(x, y, x + width, y + height)
                   for x, y in product((0, size[0] - width), (0, size[1] - height))]
    # Choose independently of the image label and annotations. Preserve the box size.
    return min(options, key=lambda other: (iou(box, other),
               -((other[0] - x1) ** 2 + (other[1] - y1) ** 2)))


def wrong_request(frames, row, side):
    image = full_image(frames[row['frame']]['path'])
    overview = image_with_limit(image, side).copy()
    marker = displaced_mark(row['box'], image.size)
    x1, y1, x2, y2 = marker
    sx, sy = overview.width / image.width, overview.height / image.height
    bounds = (max(0, round(x1 * sx) - 2), max(0, round(y1 * sy) - 2),
              min(overview.width - 1, round(x2 * sx) + 2), min(overview.height - 1, round(y2 * sy) + 2))
    ImageDraw.Draw(overview).rectangle(bounds, outline=(255, 53, 226), width=2)
    return Request([overview, crop(image, row['box'])], ['full', 'candidate'], FIXED_REQUEST, [], 2)


def cached_marked(folder, records):
    result = {}
    for part, rows in records.items():
        with np.load(folder / f'vectors-marked_full-{part}.npz', allow_pickle=False) as data:
            if data['ids'].tolist() != [record_key(row) for row in rows]:
                raise ValueError(f'Marked record mismatch: {part}')
            result[part] = data['vectors']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'old_b', 'hybrid', 'features', 'region_inputs', 'config', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    frames = read_frames(args.manifest)
    selected = read_json(args.old_b / 'selected-epoch.json')
    checkpoint = args.old_b / f"epoch-{selected['epoch']:02d}"
    state = torch.load(checkpoint / 'head.pt', map_location='cpu', weights_only=True)
    source = {p: read_jsonl(args.hybrid / f'{p}-0.05-hybrid.jsonl') for p in ('val', 'test')}
    records = {p: [{'frame': r['id'], 'box': r['candidate']['box']} for r in rows] for p, rows in source.items()}
    inputs = {'original': from_cache(args.features, records), 'marked': cached_marked(args.region_inputs, records)}
    new_values = {}
    cfg = configuration(args.config)
    with loaded(lambda: Instruct(cfg, checkpoint / 'adapter')) as wrapper, torch.inference_mode():
        for part, group in records.items():
            values = []
            for start in range(0, len(group), args.batch):
                values.append(batch_features(wrapper, [wrong_request(frames, row, cfg.models['image_side'])
                              for row in group[start:start + args.batch]]))
                if start % (args.batch * 16) == 0 or start + args.batch >= len(group):
                    print(f'Wrong-position marks {part}: {min(start + args.batch, len(group))}/{len(group)}', flush=True)
            new_values[part] = np.concatenate(values)
    inputs['displaced'] = new_values
    selected_scores = {}
    report = {'same_rgb_candidate_crop': True, 'annotation_independent_displacement': True, 'modes': {}}
    for mode, bank in inputs.items():
        scores_by_split = {p: score_rows(source[p], logits(bank[p], state)) for p in source}
        selected_scores[mode] = scores_by_split['test']
        result = {'same_fp_sweep': diagnostic_curves(scores_by_split['test'])}
        for budget in (.03, .04, .05):
            _, threshold = calibrate(scores_by_split['val'], budget)
            final = {p: decide(rows, threshold) for p, rows in scores_by_split.items()}
            result[str(budget)] = {p: measures(rows, source[p]) for p, rows in final.items()}
            result[str(budget)]['threshold'] = threshold
            if budget == .05:
                if mode == 'original':
                    reference = final['test']
                result[str(budget)]['paired_test_vs_original'] = paired_stats(reference, final['test'])
            write_jsonl(args.out / f'test-{mode}-{budget}.jsonl', final['test'])
        report['modes'][mode] = result
        print('Marker audit', mode, result['0.05']['test']['hits'], result['0.05']['test']['false_boxes'], flush=True)
    comparison = []
    for no, right, wrong in zip(*(selected_scores[key] for key in ('original', 'marked', 'displaced')), strict=True):
        assert no['id'] == right['id'] == wrong['id']
        shape = full_image(frames[no['id']]['path']).size
        marker = displaced_mark(no['candidate']['box'], shape)
        comparison.append({'id': no['id'], 'date': no['date'], 'label': no['label'], 'iou': no['iou'],
                           'original_logit': no['logit'], 'marked_logit': right['logit'], 'wrong_logit': wrong['logit'],
                           'wrong_marker_box': marker, 'wrong_marker_overlap': iou(no['candidate']['box'], marker)})
    write_jsonl(args.out / 'paired-marker-scores.jsonl', comparison)
    for key, group in {'correct_candidates': [r for r in comparison if r['iou'] >= .5],
                       'non_vortex': [r for r in comparison if not r['label']],
                       'wrong_on_vortex': [r for r in comparison if r['label'] and r['iou'] < .5]}.items():
        report[key] = {'frames': len(group), 'correct_mark_scores_above_wrong': sum(r['marked_logit'] > r['wrong_logit'] for r in group),
                       'median_correct_minus_wrong': float(np.median([r['marked_logit'] - r['wrong_logit'] for r in group]))}
    write_json(args.out / 'summary.json', report)
    print('Completed marker placebo comparison.', flush=True)


if __name__ == '__main__':
    main()
