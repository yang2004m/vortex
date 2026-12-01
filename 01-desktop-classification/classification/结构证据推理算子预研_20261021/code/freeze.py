import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / 'binding.json'
if TARGET.exists():
    raise SystemExit('Binding already exists; do not overwrite')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


protocol = json.loads((ROOT / 'protocol.json').read_text(encoding='utf-8'))
old = []
for relative in protocol['preserve_manifests']:
    path = (ROOT / relative).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    for name, entry in manifest['files'].items():
        existing = path.parent / name
        if sha(existing) != entry['sha256'] or existing.stat().st_size != entry['bytes']:
            raise RuntimeError('Old signed artifact changed: ' + str(existing))
    old.append({'path': str(path), 'sha256': sha(path), 'files_verified': len(manifest['files'])})

paths = [ROOT / 'README.md', ROOT / 'protocol.json', *sorted((ROOT / 'code').glob('*.py'))]
items = {str(path.relative_to(ROOT)).replace('\\', '/'): {'sha256': sha(path), 'bytes': path.stat().st_size} for path in paths}
TARGET.write_text(json.dumps({'files': items, 'old_manifests': old}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'binding_sha256': sha(TARGET), 'frozen_files': len(items), 'old_files_verified': sum(x['files_verified'] for x in old)}))
