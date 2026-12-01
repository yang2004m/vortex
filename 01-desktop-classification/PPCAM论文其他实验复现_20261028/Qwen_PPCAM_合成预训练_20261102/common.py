from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,time,shutil
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def append(p,v):
    with Path(p).open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':utc(),**v},ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def binding():return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.suffix in ['.py','.ps1','.md','.json'] and p.relative_to(ROOT).parts[0] not in ['runs','checks','data','review','cache'] and p.name not in ['latest_run.json']}
def verify_binding(b):
    for p,s in b.items():
        if sha(ROOT/p)!=s:raise RuntimeError('Source binding changed: '+p)
def budget(run,started=None,arm=None):
    c=read(ROOT/'config.json');run=Path(run)
    if shutil.disk_usage(ROOT).free<c['min_free_gib']*1024**3:raise RuntimeError('Free disk under20GiB')
    if started and time.time()-started>c['arm_hours']*3600:raise RuntimeError('Arm wall-time budget; no replay')
    if started and time.time()-read(run/'run_receipt.json')['started_unix']>c['total_hours']*3600:raise RuntimeError('Project wall-time budget')
    if not hasattr(budget,'last') or time.monotonic()-budget.last>30:
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())>c['project_gib']*1024**3:raise RuntimeError('Project storage budget16GiB')
        if arm and sum(p.stat().st_size for p in Path(arm).rglob('*') if p.is_file())>c['arm_gib']*1024**3:raise RuntimeError('Arm storage budget2GiB')
        budget.last=time.monotonic()
