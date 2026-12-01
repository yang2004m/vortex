import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / 'binding.json').exists():
    raise SystemExit('Already frozen; do not overwrite')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


old_path = ROOT.parent / '复现清单.json'
old = json.loads(old_path.read_text(encoding='utf-8'))
for relative, entry in old['files'].items():
    path = old_path.parent / relative
    if sha(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
        raise RuntimeError('Prior signed artifact changed: ' + str(path))
paths = [ROOT / 'protocol.json', ROOT / '规则推导.md', *sorted((ROOT / 'code').glob('*.py'))]
files = {str(path.relative_to(ROOT)).replace('\\', '/'): {'sha256': sha(path), 'bytes': path.stat().st_size} for path in paths}
(ROOT / 'binding.json').write_text(json.dumps({'files': files, 'prior_manifest': str(old_path),
    'prior_manifest_sha256': sha(old_path), 'prior_files_verified': len(old['files'])}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': 'frozen', 'files': len(files), 'sha256': sha(ROOT / 'binding.json'), 'prior_files_verified': len(old['files'])}))
