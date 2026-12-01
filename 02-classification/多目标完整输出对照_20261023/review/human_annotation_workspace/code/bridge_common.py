from __future__ import annotations
import hashlib,json,math,os,re,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('All new writes must remain inside this project')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    for attempt in range(40):
        try:
            os.replace(temp,path);break
        except PermissionError:
            if attempt==39:raise
            time.sleep(.05)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def load_protocol():
    return read_json(ROOT / 'protocol.json')

def verify_sources():
    path = ROOT / 'source_binding.json'
    binding = read_json(path)
    for row in binding['files']:
        p = Path(row['path'])
        if not p.is_file() or p.stat().st_size != row['bytes'] or sha256(p) != row['sha256']:
            raise RuntimeError('Source changed; refusing to continue: ' + str(p))
    return {**binding, 'binding_sha256': sha256(path)}

def validate_annotation(record, candidate, require_complete=False):
    if not isinstance(record, dict) or record.get('id') != candidate['id']:
        raise ValueError('Unknown annotation ID')
    if record.get('image_sha256') != candidate['sha256']:
        raise ValueError('Annotation image signature does not match candidate')
    status = record.get('status', 'unreviewed')
    if status not in ('unreviewed', 'draft', 'complete', 'uncertain'):
        raise ValueError('Invalid review status')
    if require_complete and status != 'complete':
        raise ValueError('Image is not completely human reviewed')
    full = record.get('full_image_review', False)
    human = record.get('human_confirmation', False)
    if not isinstance(full, bool) or not isinstance(human, bool):
        raise ValueError('Review confirmations must be booleans')
    reviewer = record.get('reviewed_by', '')
    if not isinstance(reviewer, str) or len(reviewer) > 100:
        raise ValueError('Invalid reviewer name')
    if status == 'complete' and (not reviewer.strip() or not full or not human):
        raise ValueError('Completion requires a named human and explicit whole-image confirmation')
    version = load_protocol()['annotation']['definition_version']
    if status == 'complete' and record.get('definition_version') != version:
        raise ValueError('Reviewed definition version is missing or inconsistent')
    def number(x, limit):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError('Coordinates must be finite numbers')
        if not 0 <= x <= limit:
            raise ValueError('Coordinates must be in original image bounds')
        return float(x)
    boxes = record.get('boxes', [])
    if not isinstance(boxes, list) or len(boxes) > 100:
        raise ValueError('Invalid boxes')
    clean_boxes = []
    for b in boxes:
        if not isinstance(b, list) or len(b) != 4:
            raise ValueError('A box must be original-image [x1,y1,x2,y2]')
        b = [number(b[i], candidate['width'] if i % 2 == 0 else candidate['height']) for i in range(4)]
        if b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError('Boxes must have strictly positive area')
        clean_boxes.append(b)
    curves = record.get('curves', [])
    if not isinstance(curves, list) or len(curves) > 100:
        raise ValueError('Invalid curve list')
    clean_curves = []
    for curve in curves:
        points = curve.get('points') if isinstance(curve, dict) else curve
        if not isinstance(points, list) or not 2 <= len(points) <= 2000:
            raise ValueError('A curve requires 2-2000 original-image points')
        clean = []
        for p in points:
            if not isinstance(p, list) or len(p) != 2:
                raise ValueError('Curve point must be [x,y]')
            clean.append([number(p[0], candidate['width']), number(p[1], candidate['height'])])
        clean_curves.append(clean)
    if status == 'complete' and clean_curves and not clean_boxes:
        raise ValueError('A completed curve-only record is not a verified negative; add its target box or keep it draft/uncertain')
    notes = record.get('notes', '')
    if not isinstance(notes, str) or len(notes) > 5000:
        raise ValueError('Invalid notes')
    revision = record.get('revision', 0)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError('Invalid revision')
    return {'id': candidate['id'], 'image_sha256': candidate['sha256'], 'status': status,
            'reviewed_by': reviewer.strip(), 'full_image_review': full,
            'human_confirmation': human, 'definition_version': record.get('definition_version', version),
            'boxes': clean_boxes, 'curves': clean_curves, 'notes': notes, 'revision': revision,
            'updated_utc': record.get('updated_utc')}
