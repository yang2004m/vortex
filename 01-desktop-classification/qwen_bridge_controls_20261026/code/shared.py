from pathlib import Path
import datetime,hashlib,json,math,os,shutil,time
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(path,obj,new=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if new:
        with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
    else:
        temporary=path.with_name(path.name+'.writing')
        temporary.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temporary,path)
def event(kind,**values):
    row={'time':utc(),'event':kind,**values};p=ROOT/'results/events.jsonl';p.parent.mkdir(exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    return row
def journal():
    p=ROOT/'results/events.jsonl'
    return [json.loads(x) for x in p.read_bytes().splitlines(keepends=True) if x.endswith(b'\n')] if p.exists() else []
def verify_binding(full=True):
    binding=read(ROOT/'binding.json')
    assert not set(x.name for x in (ROOT/'code').glob('*.py'))-set(binding['code_names'])
    for r in binding['files']:
        p=Path(r['path']);p=p if p.is_absolute() else ROOT/p
        assert p.stat().st_size==r['bytes'],str(p)
        if full or r['role']!='model_asset':assert sha(p)==r['sha256'],str(p)
    return sha(ROOT/'binding.json')
def limits():
    p=read(ROOT/'protocol.json')
    for location in [ROOT,Path(p['model_path'])]:assert shutil.disk_usage(location).free>=20*2**30,'Free disk below20GiB'
    size=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file())
    assert size<=p['budget']['new_disk_GiB']*2**30,'Artifact limit'
    anchor=ROOT/'review/gpu_budget_anchor.json'
    if anchor.exists():assert time.time()-read(anchor)['started_unix']<p['budget']['wall_seconds_max'],'Wall budget'
def status():
    rows=journal();count=lambda k:sum(r['event']==k for r in rows)
    return {'state':rows[-1]['event'] if rows else 'prepared_not_started','last_event':rows[-1] if rows else None,
       'updates_completed':count('update_complete'),'real_AMP_attempts':sum(r['event']=='amp_attempt_start' and r['phase']=='real' for r in rows),
       'AMP_skips':count('amp_skipped_update'),'generations':count('generation_complete'),
       'development_loss_forwards':count('development_loss_complete'),'synthetic_updates':count('synthetic_update_complete'),
       'automatic_resume':False}

_real_attempts=None
def reserve_real_attempt(phase):
    global _real_attempts
    if phase!='real':return
    if _real_attempts is None:_real_attempts=sum(r['event']=='amp_attempt_start' and r['phase']=='real' for r in journal())
    assert _real_attempts<read(ROOT/'protocol.json')['budget']['actual_update_starts_max']
    _real_attempts+=1
