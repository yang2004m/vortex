import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
WORK = RESEARCH.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(root, name):
    manifest = root / name
    data = json.loads(manifest.read_text(encoding='utf-8-sig'))
    errors = []
    for relative, item in data['files'].items():
        path = root / relative
        if not path.is_file():
            errors.append({'file': str(path), 'reason': 'missing'})
        elif digest(path) != item['sha256']:
            errors.append({'file': str(path), 'reason': 'sha256 mismatch'})
        elif path.stat().st_size != item['bytes']:
            errors.append({'file': str(path), 'reason': 'size mismatch'})
    return {
        'manifest': str(manifest), 'manifest_sha256': digest(manifest),
        'checked_files': len(data['files']), 'errors': errors,
        'status': 'PASS' if not errors else 'FAIL',
    }


checks = [
    verify_manifest(RESEARCH, '审查产物清单.json'),
    verify_manifest(RESEARCH / '立项论证_v2', '产物清单.json'),
    verify_manifest(WORK / '连接结构编辑机制对照_20261021', '复现清单.json'),
]
if any(item['status'] != 'PASS' for item in checks):
    raise RuntimeError(json.dumps(checks, ensure_ascii=False))

record = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'research_review_complete_no_training_go',
    'old_file_checks': checks,
    'new_training_updates': 0,
    'new_images_generated': 0,
    'new_data_downloads': 0,
    'new_real_f1': None,
    'new_algorithm_completed': False,
    'originality_established': False,
    'automation_modified': False,
    'independent_p2': False,
}
(HERE / '核验记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
items = {}
for path in sorted(HERE.iterdir()):
    if path.is_file() and path.name != '产物清单.json':
        items[path.name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
(HERE / '产物清单.json').write_text(json.dumps({'files': items, 'self_excluded': True}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': 'PASS', 'old_files_verified': sum(item['checked_files'] for item in checks), 'new_artifacts': len(items), 'training_updates': 0}, ensure_ascii=False))
