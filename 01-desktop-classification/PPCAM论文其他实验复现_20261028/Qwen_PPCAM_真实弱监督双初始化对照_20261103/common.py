from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,os,time,shutil
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'Qwen_PPCAM_合成预训练_20261102'
PRIOR=OLD/'runs/20261102_211843_550978'
CROOT=ROOT.parent/'Qwen_PPCAM_C组空间监督_20261103'
CRUN=CROOT/'runs/20261103_130142_288652'
CROP_RUN=ROOT.parent/'Qwen_PPCAM_语义切块对照_20261103/runs/20261103_104342_442621'
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    with t.open('w',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def append(p,v):
    with Path(p).open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':utc(),**v},ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def binding():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.suffix in ['.py','.ps1','.md','.json'] and p.relative_to(ROOT).parts[0] not in ['runs','data','checks','review'] and p.name!='latest_run.json'}
def verify(b):
    for p,s in b.items():
        if sha(ROOT/p)!=s:raise RuntimeError('Changed frozen source '+p)
def budget(run=None,started=None,arm=None):
    c=read(ROOT/'config.json')
    if shutil.disk_usage(ROOT).free<c['min_free_gib']*1024**3:raise RuntimeError('Disk free budget')
    if started and time.time()-started>c['arm_hours']*3600:raise RuntimeError('Phase time budget')
    if run and (Path(run)/'launch_receipt.json').exists():
        stamp=datetime.fromisoformat(read(Path(run)/'launch_receipt.json')['utc'])
        if (datetime.now(timezone.utc)-stamp).total_seconds()>c['total_hours']*3600:raise RuntimeError('Total experiment time budget')
    if not hasattr(budget,'last') or time.monotonic()-budget.last>30:
        if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())>c['project_gib']*1024**3:raise RuntimeError('Project storage budget')
        budget.last=time.monotonic()
