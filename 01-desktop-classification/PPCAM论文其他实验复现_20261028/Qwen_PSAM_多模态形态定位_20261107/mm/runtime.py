import contextlib,os,platform,subprocess,sys
from pathlib import Path
from .common import ROOT,read,sha,write,utc

def verify_code():
    p=ROOT/'code_manifest.json';r=read(p)
    for name,h in r['files'].items():assert sha(ROOT/name)==h,f'Code/config binding changed: {name}. Rebuild as a new revision.'
    return sha(p)
def verify_assets(assets):
    r=read(ROOT/'asset_manifest.json')
    for name,v in r['files'].items():
        p=(ROOT if name.startswith('provenance/') else Path(assets))/name
        assert p.is_file() and p.stat().st_size==v['bytes'],f'Missing asset: {p}'
        assert sha(p)==v['sha256'],f'Asset hash mismatch: {p}'
    return sha(ROOT/'asset_manifest.json')

@contextlib.contextmanager
def exclusive_gpu():
    assert os.name=='posix','Formal suite is intended for Linux server; local CPU tests remain available.'
    import fcntl
    selected=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    def query(fields,kind='gpu'):
        r=subprocess.run(['nvidia-smi','-i',selected,f'--query-{kind}='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        if r.returncode:raise RuntimeError('GPU query failed: '+r.stderr)
        return r.stdout.strip()
    uuid=query('uuid');assert uuid.startswith('GPU-') and '\n' not in uuid
    handles=[]
    try:
        for p in [ROOT/'.suite.lock',Path('/tmp')/f'aurora-multimodal-{uuid}.lock']:
            f=p.open('a+')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();raise RuntimeError('An experiment owns the package/GPU lock. No second queue was started.')
            handles.append(f)
        compute=query('pid,process_name','compute-apps');blocked=[]
        for row in compute.splitlines():
            first=row.split(',')[0].strip()
            if first and (not first.isdigit() or int(first) not in {os.getpid(),os.getppid()}):blocked.append(row)
        if blocked:raise RuntimeError('Other/unresolved GPU compute tasks are active: '+repr(blocked)+'. No process was stopped.')
        yield dict(uuid=uuid,selected=selected)
    finally:
        for f in reversed(handles):fcntl.flock(f,fcntl.LOCK_UN);f.close()

def subprocess_logged(args,log,run=None):
    import signal
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True);old={};stop={'requested':False}
    def request(sig,frame):
        stop['requested']=True
        if run:write(Path(run)/'PAUSE_REQUEST.json',dict(utc=utc(),reason='Coordinator received explicit terminal signal'))
    if run:
        for sig in [signal.SIGINT,signal.SIGTERM]:old[sig]=signal.signal(sig,request)
    try:
        with log.open('a',encoding='utf-8') as f:
            proc=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
            if run:write(Path(run)/'active_submission.json',dict(pid=proc.pid,args=args,utc=utc()))
            for line in proc.stdout:f.write(line);f.flush();print(line,end='',flush=True)
            code=proc.wait()
        return code
    finally:
        for sig,handler in old.items():signal.signal(sig,handler)
