from pathlib import Path
import hashlib, json, math, os, time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def put(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + '.writing')
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    os.replace(temp, p)

def event(obj):
    obj = dict(obj, time=utc())
    with (ROOT / 'results/events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def events():
    p = ROOT / 'results/events.jsonl'
    if not p.exists():
        return []
    rows = []
    text = p.read_text(encoding='utf-8')
    lines = text.splitlines()
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A journal reader may encounter the writer's final partial line.
            if index != len(lines)-1 or text.endswith('\n'):
                raise
    return rows

def verify_binding(full=True):
    p = ROOT / 'binding.json'
    b = read(p)
    for e in b['files']:
        q = Path(e['path'])
        assert q.stat().st_size == e['bytes'], str(q)
        if full or e['role'] != 'model_asset':
            assert sha(q) == e['sha256'], str(q)
    return sha(p)

def parse_boxes(raw, width, height):
    try:
        data = json.loads(raw.strip(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return {'boxes': [], 'schema_ok': False, 'invalid_boxes': 0}
    if not isinstance(data, list):
        return {'boxes': [], 'schema_ok': False, 'invalid_boxes': 0}
    boxes, invalid = [], 0
    for b in data:
        valid = isinstance(b, list) and len(b) == 4
        valid = valid and all(type(v) in (int, float) and math.isfinite(v) for v in b)
        valid = valid and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000
        if valid:
            boxes.append([b[0] * width / 1000, b[1] * height / 1000,
                          b[2] * width / 1000, b[3] * height / 1000])
        else:
            invalid += 1
    return {'boxes': boxes, 'schema_ok': invalid == 0, 'invalid_boxes': invalid}

def decision(raw, cap=False, timeout=False):
    if cap or timeout:
        return {'decision': 'invalid', 'evidence': '', 'valid': False, 'reason': 'generation_limit'}
    try:
        q = json.loads(raw.strip(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return {'decision': 'invalid', 'evidence': '', 'valid': False, 'reason': 'json'}
    if (not isinstance(q, dict) or set(q) != {'decision', 'evidence'} or
        q['decision'] not in ('support', 'reject', 'uncertain') or
        not isinstance(q['evidence'], str) or not 1 <= len(q['evidence']) <= 400):
        return {'decision': 'invalid', 'evidence': '', 'valid': False, 'reason': 'schema'}
    return dict(q, valid=True, reason=None)

def keep(label, policy='reject_only'):
    if policy == 'reject_only':
        return label != 'reject'
    if policy == 'support_only_sensitivity':
        return label == 'support'
    raise ValueError(policy)

def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0.0

def match(pred, gt, threshold=.5):
    pairs = sorted([(iou(a, b), i, j) for i, a in enumerate(pred) for j, b in enumerate(gt)], key=lambda v: (-v[0], v[1], v[2]))
    pi, gi, hits = set(), set(), []
    for v, i, j in pairs:
        if v > threshold and i not in pi and j not in gi:
            pi.add(i); gi.add(j); hits.append({'prediction': i, 'gt': j, 'iou': v})
    return {'tp': len(hits), 'fp': len(pred)-len(hits), 'fn': len(gt)-len(hits),
            'matches': hits, 'unmatched_pred': [i for i in range(len(pred)) if i not in pi],
            'missed_gt': [j for j in range(len(gt)) if j not in gi]}

def aggregate(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn')]
    return {'images': len(rows), 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp/(tp+fp) if tp+fp else None,
            'recall': tp/(tp+fn) if tp+fn else None,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}

def crop_bounds(box, width, height, scale=1.5):
    assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
    dx, dy = (box[2]-box[0])*(scale-1)/2, (box[3]-box[1])*(scale-1)/2
    return [max(0, math.floor(box[0]-dx)), max(0, math.floor(box[1]-dy)),
            min(width, math.ceil(box[2]+dx)), min(height, math.ceil(box[3]+dy))]
