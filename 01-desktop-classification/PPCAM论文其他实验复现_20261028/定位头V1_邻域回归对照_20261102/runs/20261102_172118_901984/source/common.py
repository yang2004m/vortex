from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, shutil, time

ROOT = Path(__file__).resolve().parent
SOURCE_EXPERIMENT = ROOT.parent / 'Qwen与MobileNet_人工框形态对照_20261102'
SOURCE_RUN = SOURCE_EXPERIMENT / 'runs/20261102_124204_662985'
REAL_SOURCE = SOURCE_RUN / 'real_small_validation_20261102_144533'

def utc():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps({'utc':utc(),**value},ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def binding():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and 'runs' not in p.relative_to(ROOT).parts and 'checks' not in p.relative_to(ROOT).parts
            and p.name!='latest_run.json' and p.suffix in ['.py','.ps1','.json','.md']}

class Budget:
    def __init__(self,run,c):
        self.run=Path(run);self.c=c;self.started=read(self.run/'run_receipt.json')['started_unix'];self.last=0
    def check(self,force=False):
        if time.time()-self.started>self.c['max_hours']*3600:raise RuntimeError('Total wall-time budget exceeded; no automatic resume')
        if shutil.disk_usage(self.run).free<self.c['min_disk_free_gib']*1024**3:raise RuntimeError('Free disk below guard')
        if force or time.monotonic()-self.last>15:
            if sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())>self.c['max_run_gib']*1024**3:raise RuntimeError('Output size guard exceeded')
            self.last=time.monotonic()

def verify_bound_inputs(run,deep=False):
    b=read(Path(run)/'input_binding.json')
    entries=b['all_files'] if deep else b['metadata']
    for name,digest in entries.items():
        if sha(Path(name))!=digest:raise RuntimeError(f'Input SHA mismatch: {name}')
    return True

def verify_own_source(run):
    expected=read(Path(run)/'run_receipt.json')['source_binding']
    for rel,digest in expected.items():
        if sha(ROOT/rel)!=digest:raise RuntimeError(f'Program changed during run: {rel}')
