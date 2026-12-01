from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)

def append(p, value):
    with Path(p).open('a', encoding='utf-8') as f:
        f.write(json.dumps({'utc':utc(), **value}, ensure_ascii=False, allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2), b''): h.update(block)
    return h.hexdigest()

def verify(binding):
    for p, expected in binding.items():
        if sha(ROOT / p) != expected: raise RuntimeError('Frozen input changed: '+str(p))

def binding():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and p.suffix in {'.py','.ps1','.json','.md'}
            and p.relative_to(ROOT).parts[0] not in {'runs','checks','__pycache__'}
            and p.name not in {'latest_run.json','latest_completed.json'}}

def budget(run=None, started=None):
    c = read(ROOT/'config.json')
    if shutil.disk_usage(ROOT).free < c['min_free_gib']*1024**3:
        raise RuntimeError('Less than declared free disk budget')
    if started is not None and time.time()-started > c['arm_hours']*3600:
        raise RuntimeError('Per-method wall time exceeded; no hidden restart')
    if run and (Path(run)/'launch_receipt.json').exists():
        launch = datetime.fromisoformat(read(Path(run)/'launch_receipt.json')['utc'])
        if (datetime.now(timezone.utc)-launch).total_seconds() > c['total_hours']*3600:
            raise RuntimeError('Total wall time exceeded')
    if not hasattr(budget,'last') or time.monotonic()-budget.last > 30:
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()) > c['project_gib']*1024**3:
            raise RuntimeError('Output storage budget exceeded')
        budget.last=time.monotonic()

def state_digest(model):
    import torch
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        t=v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
