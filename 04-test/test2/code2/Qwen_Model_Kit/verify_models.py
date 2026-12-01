"""Compare model files with their original copies and validate safetensors headers."""
import hashlib
import json
import struct
from pathlib import Path

root = Path(__file__).resolve().parent
records = []
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

for folder in (root / 'models').iterdir():
    for target in folder.rglob('*'):
        if not target.is_file():
            continue
        rel = target.relative_to(root / 'models')
        source = root.parent / rel
        assert source.stat().st_size == target.stat().st_size, str(rel)
        sha = digest(target)
        assert sha == digest(source), str(rel)
        if target.suffix == '.safetensors':
            with target.open('rb') as f:
                size = struct.unpack('<Q', f.read(8))[0]
                assert 0 < size < 100_000_000
                header = json.loads(f.read(size))
            end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
            assert 8 + size + end == target.stat().st_size, str(rel)
        records.append({'path': str(rel), 'bytes': target.stat().st_size, 'sha256': sha})
(root / 'model_manifest.json').write_text(json.dumps({'status': 'passed', 'files': records}, indent=2), encoding='utf-8')
print('Verified', len(records), 'model files with SHA-256 and safetensors headers')
