from pathlib import Path
import datetime, hashlib, json, math, os, shutil, time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, obj, new=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if new:
        with path.open('x', encoding='utf-8') as out:
            json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        temporary = path.with_name(path.name + '.writing')
        temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temporary, path)


def event(kind, **values):
    obj = {'time':utc(), 'event':kind}
    obj.update(values)
    path = ROOT / 'results/events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as out:
        out.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + '\n')
        out.flush()
        os.fsync(out.fileno())
    return obj


def journal():
    path = ROOT / 'results/events.jsonl'
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b'\n')]


def verify_binding(full=True):
    binding = read(ROOT / 'binding.json')
    for item in binding['files']:
        path = Path(item['path'])
        if not path.is_absolute():
            path = ROOT / path
        assert path.stat().st_size == item['bytes'], str(path)
        if full or item['role'] != 'model_asset':
            assert sha(path) == item['sha256'], str(path)
    return sha(ROOT / 'binding.json')


def limits():
    p = read(ROOT / 'protocol.json')
    assert shutil.disk_usage(ROOT).free >= p['budget']['disk_free_floor_GiB'] * 2**30
    new_bytes = sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file())
    cancelled_root=Path(p['cancelled_ABC_history']['root'])
    new_bytes += sum(x.stat().st_size for x in cancelled_root.rglob('*') if x.is_file())
    assert new_bytes <= p['budget']['new_disk_GiB'] * 2**30, 'Artifact limit exceeded'
    anchor = ROOT / 'review/gpu_budget_anchor.json'
    if anchor.exists():
        assert time.time() - read(anchor)['started_unix'] < p['budget']['wall_seconds_max'], 'Total GPU/preflight/attempt wall limit'


def status():
    rows = journal()
    count = lambda name: sum(r['event'] == name for r in rows)
    completed = [r for r in rows if r['event'] == 'update_complete']
    return {'state': rows[-1]['event'] if rows else 'prepared_not_started',
            'last_event': rows[-1] if rows else None,
            'updates_started': count('update_start'), 'updates_completed': count('update_complete'),
            'arm_steps': {arm: max([r['step'] for r in completed if r['arm'] == arm] or [0])
                          for arm in read(ROOT/'protocol.json')['arms']},
            'synthetic_updates_started': count('synthetic_update_start'),
            'synthetic_updates_completed': count('synthetic_update_complete'),
            'AMP_skips': count('amp_skipped_update'),
            'real_AMP_attempts': sum(r['event']=='amp_attempt_start' and r['phase']=='real' for r in rows),
            'generations_started': count('generation_start'), 'generations_completed': count('generation_complete'),
            'loss_forwards': count('development_loss_complete'),
            'automatic_resume': False}
