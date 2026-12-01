"""Explicit cleanup allowlist. No deletion; protect current105, raw data, annotations and runtimes."""
from pathlib import Path
import os,json,re,hashlib,datetime,zipfile,shutil
WORKSPACE=Path(__file__).resolve().parents[2]
PROJECT=Path(__file__).resolve().parents[1]
ROOT=Path(__file__).resolve().parent
BACKUP=Path('D:/Aurora_Cloud_Backup_20261106')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def within(p,root):
    try:p.relative_to(root);return True
    except ValueError:return False
def reparse(p):return bool(getattr(p.lstat(),'st_file_attributes',0)&0x400)

PROTECTED=[WORKSPACE/'000',WORKSPACE/'classification/data',WORKSPACE/'environment',ROOT]
for name in ['B方案_云端完整消融_20261104','Qwen视觉解冻对照_20261105','Qwen视觉解冻加速_20261105','新正类50图全模型审查_20261106_0936','负类204图全模型评估_20261106_0836','Event_全模型本地推理_20261106','云端完整取回_20261106','review']:
    PROTECTED.append(PROJECT/name)
SKIP={'.git','.venv','venv','.agents','.codex','.claude','.idea','.vscode','__pycache__','node_modules'}

def main():
    assert not (ROOT/'cleanup_plan.json').exists(),'Do not overwrite a prepared cleanup plan.'
    event=PROJECT/'Event_全模型本地推理_20261106';manifest=read(event/'manifest.json');retained=[]
    for i,m in enumerate(manifest['models']):
        p=Path(m['weight']).resolve();assert within(p,BACKUP/'mirror') and p.name=='final.pt';assert sha(p)==m['weight_sha256'],m['job']
        retained.append(dict(job=m['job'],configuration=m['id'],seed=m['seed'],path=str(p),bytes=p.stat().st_size,sha256=m['weight_sha256']))
        if (i+1)%25==0:print('Protected final SHA verified',i+1,flush=True)
    assert len(retained)==105 and len({r['path'] for r in retained})==105
    canonical={Path(r['path']) for r in retained}
    write(ROOT/'retained_105_models_before.json',retained)
    annotations=[]
    for base,ds,fs in os.walk(PROJECT,followlinks=False):
        ds[:]=[d for d in ds if d not in SKIP and not reparse(Path(base)/d)]
        if Path(base).parts[-2:] == ('state','current'):
            for f in fs:
                p=Path(base)/f
                if p.suffix=='.json':annotations.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    assert len([r for r in annotations if '/100图冻结解冻对照_' in r['path'].replace('\\','/')])>=100
    assert len([r for r in annotations if '/新正类50图全模型审查_' in r['path'].replace('\\','/')])>=50
    write(ROOT/'protected_annotation_sha256.json',annotations)
    raw=[]
    for folder in [WORKSPACE/'000',WORKSPACE/'classification/data']:
        for base,ds,fs in os.walk(folder,followlinks=False):
            ds[:]=[d for d in ds if not reparse(Path(base)/d)]
            for f in fs:
                p=Path(base)/f;s=p.stat();raw.append(dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
    write(ROOT/'protected_raw_data_inventory.json',raw)
    candidates=[];plans=[]
    def add(p,reason,volume):
        p=p.resolve();assert (within(p,WORKSPACE) if volume=='C' else within(p,BACKUP)) and p.is_file() and not reparse(p)
        assert p not in canonical
        s=p.stat();candidates.append(dict(path=str(p),bytes=s.st_size,mtime_utc_ticks=int(s.st_mtime*10_000_000)+621355968000000000,mtime_ns=s.st_mtime_ns,reason=reason,volume=volume))
    for base,ds,fs in os.walk(WORKSPACE,followlinks=False):
        b=Path(base);ds[:]=[d for d in ds if d not in SKIP and not reparse(b/d) and not any(within(b/d,k) for k in PROTECTED)]
        if any(within(b,k) for k in PROTECTED):continue
        for f in fs:
            p=b/f
            if reparse(p):continue
            # Data/annotations are not deletion candidates, even inside old experiment trees.
            if any(part.lower() in {'data','dataset','datasets','annotations','annotation','labels','state'} for part in p.relative_to(WORKSPACE).parts):continue
            if p.suffix.lower() in {'.pt','.pth','.ckpt','.safetensors'}:
                add(p,'obsolete experiment/model checkpoint outside protected current105 projects','C')
            elif p.suffix.lower() in {'.md','.txt'} and re.search('方案|计划|规划',p.name):
                dates=re.findall(r'(?<!\d)(20\d{6})(?!\d)',str(p))
                if any(d<='20261103' for d in dates) or within(p,WORKSPACE/'classification'):
                    add(p,'obsolete plan text; content preserved in obsolete_plan_texts.zip','C');plans.append(p)
    archive=PROJECT/'B方案_云端完整消融_20261104/aurora_b_cloud_20261104.tar'
    if archive.exists():add(archive,'redundant deployment archive; signed extracted current package retained','C')
    for base,ds,fs in os.walk(BACKUP/'mirror',followlinks=False):
        b=Path(base);ds[:]=[d for d in ds if d not in SKIP and not reparse(b/d)]
        for f in fs:
            p=b/f
            if p.suffix.lower()=='.pt' and p.resolve() not in canonical and p.name!='source_final.pt':
                assert p.name in {'latest.pt','adapt_final.pt','active_checkpoint.pt','partial.pt'},str(p)
                add(p,'non-final stage / optimizer / paused legacy checkpoint; canonical105 final.pt retained','D')
    backup_receipt=read(BACKUP/'backup_receipt.json');assert backup_receipt['status']=='PASS' and backup_receipt['every_regular_file_sha256_verified']
    for p in (BACKUP/'parts').glob('*.tar.zst'):add(p,'redundant transport archive; mirror previously fully SHA-verified, all105 final weights reverified now','D')
    assert len({r['path'] for r in candidates})==len(candidates)
    with zipfile.ZipFile(ROOT/'obsolete_plan_texts.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in plans:z.write(p,p.relative_to(WORKSPACE).as_posix())
    # Protect executed current code/official vision assets as well as final checkpoints.
    bindings={p:sha(p) for p in manifest['bindings']}
    for p,h in manifest['bindings'].items():assert bindings[p]==h
    write(ROOT/'protected_current_bindings.json',bindings)
    totals={v:dict(files=sum(r['volume']==v for r in candidates),bytes=sum(r['bytes'] for r in candidates if r['volume']==v)) for v in ['C','D']}
    plan=dict(status='PREPARED_NOT_DELETED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),allowed_roots=[str(WORKSPACE),str(BACKUP)],protected_roots=[str(p) for p in PROTECTED],
        retained_models=retained,candidates=candidates,totals=totals,protected_annotation_files=len(annotations),protected_raw_data_files=len(raw),
        free_bytes_before={v:shutil.disk_usage(v+':/').free for v in ['C','D']},deletion_authorization='User explicitly requested removal of obsolete project plans and models, keeping current105 and related data. No remote deletion. Current Event inference not stopped.',
        plan_text_archive_sha256=sha(ROOT/'obsolete_plan_texts.zip'))
    write(ROOT/'cleanup_plan.json',plan);print(json.dumps(totals),flush=True)
if __name__=='__main__':main()
