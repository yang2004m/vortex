"""Read-only snapshot/export of the four completed experiment trees. No model loading."""
from pathlib import Path
import argparse, datetime, gzip, hashlib, importlib.metadata, json, os, platform, stat, subprocess, sys, tarfile

BASE=Path('/root/autodl-tmp')
OUT=BASE/'cloud_backup_export_20261106'
TREES=['aurora_ablation_20261104','qwen_unfreeze_20261105','qwen_unfreeze_fast_20261105','qwen_unfreeze_fast_v2_20261105']
EXTRA=['qwen_unfreeze_82e9edf1483e7ef2.tar.gz','bootstrap_82e9edf1483e7ef2.py','qwen_fast_4c1a98b7e0febac1.tar.gz','bootstrap_fast_4c1a98b7e0febac1.py','qwen_fast_456fa87082f82c7f.tar.gz','bootstrap_fast_456fa87082f82c7f.py','fast_v2_audit_20261105_2230.tar.gz']
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def idle():
    s=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    assert not s,'GPU compute process exists; no snapshot taken.'
    r=BASE/TREES[-1]
    assert json.loads((r/'coordinator_exit.json').read_text())['exit_code']==0
    assert json.loads((r/'run/suite_receipt.json').read_text())['completed']==9

def prepare():
    idle();OUT.mkdir(exist_ok=True)
    assert not (OUT/'manifest.json').exists() and not (OUT/'environment_snapshot.json').exists(),'Existing snapshot retained'
    env=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),platform=platform.platform(),python=sys.version,
             distributions=sorted([(d.metadata.get('Name',''),d.version) for d in importlib.metadata.distributions()]),
             nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True),environment_symlinks_not_followed=True,
             restore_note='The training artifacts are cross-platform data; Linux environment directories/links are preserved as evidence, not directly executable Windows environments.')
    dump(OUT/'environment_snapshot.json',env)
    all_paths=[];directories=[]
    for name in TREES:
        root=BASE/name;assert root.is_dir() and root.resolve().parent==BASE.resolve()
        for parent,ds,fs in os.walk(root,followlinks=False):
            parent=Path(parent);directories.append(str(parent.relative_to(BASE)))
            for name2 in list(ds):
                p=parent/name2
                if p.is_symlink():all_paths.append(p);ds.remove(name2)
            all_paths.extend(parent/n for n in fs)
    all_paths.extend(BASE/n for n in EXTRA if (BASE/n).is_file())
    all_paths.extend([OUT/'environment_snapshot.json',Path(__file__)])
    rows=[];total=0
    for p in sorted(all_paths,key=lambda p:str(p.relative_to(BASE))):
        assert p.is_relative_to(BASE)
        a=p.lstat();name=str(p.relative_to(BASE))
        if stat.S_ISLNK(a.st_mode):rows.append(dict(path=name,kind='symlink',target=os.readlink(p),mode=stat.S_IMODE(a.st_mode),mtime_ns=a.st_mtime_ns));continue
        assert stat.S_ISREG(a.st_mode),(name,'unsupported file type')
        h=digest(p);b=p.stat();assert (a.st_size,a.st_mtime_ns)==(b.st_size,b.st_mtime_ns),'File changed during hashing: '+name
        rows.append(dict(path=name,kind='file',size=a.st_size,sha256=h,mode=stat.S_IMODE(a.st_mode),mtime_ns=a.st_mtime_ns));total+=a.st_size
        if len(rows)%2000==0:print('HASHED',len(rows),total,flush=True)
    m=dict(schema='aurora_complete_cloud_snapshot_v1',status='HASHED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           remote_base=str(BASE),trees=TREES,extra_deployment_files=EXTRA,entries=rows,directories=sorted(directories),
           regular_files=sum(r['kind']=='file' for r in rows),symlinks=sum(r['kind']=='symlink' for r in rows),total_regular_bytes=total,
           excluded=['/root/autodl-tmp/.autodl (provider/account configuration, outside experiment scope)','External targets of Linux symlinks (recorded, never followed)'],
           source_sha256=digest(Path(__file__)),gpu_idle_verified=True,new_encoder_forwards=0,new_task_forwards=0,new_optimizer_updates=0)
    dump(OUT/'manifest.json',m)
    print('MANIFEST',len(rows),total,digest(OUT/'manifest.json'),flush=True)

class OffsetWriter:
    def __init__(self,out,skip):self.out=out;self.skip=skip;self.total=0
    def write(self,b):
        original=len(b);self.total+=original
        if self.skip:
            n=min(self.skip,len(b));self.skip-=n;b=b[n:]
        if b:self.out.write(b)
        return original
    def flush(self):self.out.flush()

def stream(offset):
    idle();manifest=OUT/'manifest.json';m=json.loads(manifest.read_text());assert m['status']=='HASHED'
    w=OffsetWriter(sys.stdout.buffer,offset);total=0;last=0
    with gzip.GzipFile(fileobj=w,mode='wb',filename='',compresslevel=1,mtime=0) as z:
        with tarfile.open(fileobj=z,mode='w|',format=tarfile.PAX_FORMAT) as tf:
            raw=manifest.read_bytes();t=tarfile.TarInfo('SNAPSHOT_MANIFEST.json');t.size=len(raw);t.mtime=0;t.mode=0o644
            import io
            tf.addfile(t,io.BytesIO(raw))
            for r in m['entries']:
                p=BASE/r['path'];a=p.lstat();assert a.st_mtime_ns==r['mtime_ns'],'Changed mtime: '+r['path']
                t=tarfile.TarInfo(r['path']);t.mode=r['mode'];t.mtime=r['mtime_ns']//1000000000
                if r['kind']=='symlink':
                    assert p.is_symlink() and os.readlink(p)==r['target'];t.type=tarfile.SYMTYPE;t.linkname=r['target'];tf.addfile(t);continue
                assert p.is_file() and not p.is_symlink() and a.st_size==r['size'];t.size=r['size']
                with p.open('rb') as f:tf.addfile(t,f)
                b=p.stat();assert (a.st_size,a.st_mtime_ns)==(b.st_size,b.st_mtime_ns),'Changed during export: '+r['path']
                total+=r['size']
                if total-last>1024**3:print('EXPORTED_UNCOMPRESSED',total,flush=True,file=sys.stderr);last=total
    assert w.skip==0,'Offset exceeds complete archive size'
    receipt=dict(status='STREAM_COMPLETE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),manifest_sha256=digest(manifest),archive_bytes=w.total,
                 uncompressed_file_bytes=total,regular_files=m['regular_files'],symlinks=m['symlinks'],offset_used=offset,new_forwards=0,new_optimizer_updates=0)
    dump(OUT/'stream_receipt.json',receipt)
    print('EXPORT_COMPLETE',json.dumps(receipt),flush=True,file=sys.stderr)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','stream']);p.add_argument('--offset',type=int,default=0);a=p.parse_args()
    if a.action=='prepare':prepare()
    else:stream(a.offset)
