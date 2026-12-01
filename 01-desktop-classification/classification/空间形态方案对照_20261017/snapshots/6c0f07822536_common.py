"""Paths, signed IO and unchanged legacy input utilities for this isolated pilot."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
OLD_CODE = PROJECT/'补充实验_任务1_2_4_5'/'code'
GEOMETRY_CODE = PROJECT/'几何引导PPCAM_20261017'/'code'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(2**20), b''):
            value.update(part)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def assert_inside(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if root == path or not path.is_relative_to(root):
        raise ValueError('Output escapes experiment directory: '+str(path))
    return path


def replace_closed(temporary, target):
    # Windows antivirus/indexing may transiently hold a just-closed file.
    # Original targets and failed temporary files are not deleted on failure.
    for attempt in range(8):
        try:
            os.replace(temporary, target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1 * (attempt+1))


def write_json(path, value):
    path = assert_inside(ROOT, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    replace_closed(temporary, path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('Refusing empty CSV')
    path = assert_inside(ROOT, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict,list,tuple)) else value for key,value in row.items()})
        stream.flush(); os.fsync(stream.fileno())
    replace_closed(temporary, path)


def freeze(path, value):
    value = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    if Path(path).exists():
        if read_json(path) != value:
            raise RuntimeError('Refusing to overwrite a different frozen identity: '+str(path))
    else:
        write_json(path, value)


def import_file(path, name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, str(path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def legacy_training():
    if str(OLD_CODE) not in sys.path:
        sys.path.append(str(OLD_CODE))
    return import_file(OLD_CODE/'training.py', '_morphology_legacy_training')


def configuration():
    return read_json(ROOT/'config.json')


def data_manifest():
    config = configuration()
    protocol = read_json(PROJECT/'补充实验_任务1_2_4_5'/'protocol.json')
    legacy = legacy_training()
    rows = legacy.scan_existing_split(protocol['classification_data_root'])
    counts = {split: sum(row['split']==split for row in rows) for split in ['train','val']}
    assert counts == {'train':4380,'val':1095}, counts
    digest = legacy.input_digest(rows)
    assert digest == config['expected_data_sha256'], 'Original data identity differs'
    return rows, digest


def tracked_paths():
    paths = list((ROOT/'code').glob('*.py')) + [ROOT/'config.json', ROOT/'实验说明.md',
        ROOT/'review'/'preregistration_resolution.md', ROOT/'review'/'design_audit.json',
        ROOT/'start_pipeline.ps1']
    paths += list((ROOT/'protocol').glob('*.json'))
    paths += list((OLD_CODE).glob('*.py'))
    paths += list((PROJECT/'VIT'/'models').glob('*.py'))
    paths += [GEOMETRY_CODE/'geometry_model.py', GEOMETRY_CODE/'geometry_features.py', GEOMETRY_CODE/'evaluate_geometry.py']
    paths += [PROJECT/'codex'/'experiments'/'pilot_39'/'code'/'localization_protocol.py',
              PROJECT/'补充实验_任务1_2_4_5'/'labels'/'strong_arc_negatives.csv',
              PROJECT/'补充实验_任务1_2_4_5'/'protocol.json', PROJECT/'data'/'Aurora'/'box.txt']
    teacher_manifest = ROOT/'assets'/'teacher_asset_manifest.json'
    if teacher_manifest.exists():
        paths.append(teacher_manifest)
    # Python model sources downloaded into the isolated asset tree are bound.
    paths += list((ROOT/'assets').rglob('*.py'))
    figure_helpers = Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
    paths += list(figure_helpers.glob('*.py'))
    return sorted(set(path.resolve() for path in paths), key=str)


def current_sources():
    return {str(path): sha(path) for path in tracked_paths()}


def verify_binding(check_data=False, check_assets=False):
    config = configuration()
    binding = read_json(ROOT/'results'/'binding.json')
    if current_sources() != binding['source_sha256']:
        raise RuntimeError('Frozen code/config/protocol changed; resume rejected')
    if sha(ROOT/'review'/'p1_acceptance.json') != binding['p1_sha256']:
        raise RuntimeError('P1 acceptance changed')
    if check_assets:
        for path, expected in binding['asset_sha256'].items():
            if sha(path) != expected:
                raise RuntimeError('Frozen model asset changed: '+path)
        if sha(config['source_checkpoint']) != config['source_checkpoint_sha256']:
            raise RuntimeError('Source checkpoint changed')
    rows = None
    if check_data:
        rows, digest = data_manifest()
        if digest != binding['data_sha256']:
            raise RuntimeError('Frozen data changed')
    return binding, rows
