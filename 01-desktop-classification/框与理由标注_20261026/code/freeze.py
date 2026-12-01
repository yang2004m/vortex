"""Bind only source and immutable input copies, excluding user records and QA."""
import datetime
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    paths = sorted(p for folder in ['code', 'web', 'data'] for p in (ROOT / folder).rglob('*') if p.is_file())
    paths += [ROOT / '使用说明.md']
    files = [{'path': p.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
              'bytes': p.stat().st_size} for p in paths]
    binding = {'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'scope': 'Local annotation program and immutable copies; human revisions are append-only separate state.',
               'automatic_training': False, 'files': files}
    with (ROOT / 'source_binding.json').open('x', encoding='utf-8') as out:
        json.dump(binding, out, ensure_ascii=False, indent=2)
    print(json.dumps({'bound_files': len(files), 'source_binding_sha256': hashlib.sha256((ROOT / 'source_binding.json').read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
