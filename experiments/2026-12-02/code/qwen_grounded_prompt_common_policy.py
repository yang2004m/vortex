"""Compare prompt variants under common candidate selection and fusion parameters."""

import argparse
from itertools import groupby
from math import inf, nextafter
from pathlib import Path

from fusion_experiment import read_json, read_jsonl, write_json


MODES = ('fixed_qwen', 'uniform', 'dynamic', 'shuffled')


def shared_scores(rows, policy, priority):
    for row in rows:
        base = row['fixed_candidate']
        extra = row['supplement']
        added = extra['candidate'] if extra else None
        use_added = added and (not base or added['score'] + priority > base['score'])
        candidate = added if use_added else base
        if candidate is None:
            continue
        qwen = (row['qwen_logit'] - policy['center'][0]) / policy['scale'][0]
        dino = (candidate['score'] - policy['center'][1]) / policy['scale'][1]
        weight = policy['weight']
        yield weight * qwen + (1 - weight) * dino, row['label'], extra['iou'] if use_added else row['fixed_iou']


def curve(rows):
    ordered = sorted(rows, reverse=True)
    yield nextafter(ordered[0][0], inf), 0, 0
    hits = false = 0
    for score, tied in groupby(ordered, key=lambda row: row[0]):
        for _, label, iou in tied:
            hits += bool(label and iou >= .50)
            false += not label
        yield score, hits, false


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    root = parser.parse_args().results
    systems = read_json(root / 'summary.json')['systems']
    budget = read_json(root / 'setup.json')['budget']
    anchor = systems['fixed_qwen']['policy']
    priority = systems['dynamic']['policy']['priority']
    result = {'priority_source': 'dynamic validation selection', 'priority': priority,
              'qwen_weight_and_scaling_source': 'fixed Qwen validation policy',
              'qwen_weight': anchor['weight'], 'modes': {}}
    for mode in MODES:
        val = read_jsonl(root / f'val-{mode}.jsonl')
        allowed = int(sum(not row['label'] for row in val) * budget)
        threshold, hits, false = max((point for point in curve(shared_scores(val, anchor, priority))
                                      if point[2] <= allowed), key=lambda point: (point[1], -point[2], point[0]))
        test = read_jsonl(root / f'test-{mode}.jsonl')
        passed = [(label, iou) for score, label, iou in shared_scores(test, anchor, priority) if score >= threshold]
        result['modes'][mode] = {'val_hits': hits, 'val_false': false, 'threshold': threshold,
                                 'test_hits': sum(bool(label and iou >= .50) for label, iou in passed),
                                 'test_false': sum(not label for label, _ in passed)}
    write_json(root / 'common-policy-diagnostic.json', result)


if __name__ == '__main__':
    main()
