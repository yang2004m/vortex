import hashlib,json,tarfile,time
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'workspace';AUDIT=Path('/root/autodl-tmp/qwen/aurora_audit_20261118')
assert (R/'history_repaired.done').exists() and (R/'new_stage1.done').exists()
assert (R/'new_probes/probe4_results.json').exists()
activation=json.loads((R/'new_probes/probe1_embedding.json').read_text(encoding='utf-8'));assert activation['n_cases']==24
repair=json.loads((R/'repair_status.json').read_text());assert all(r['returncode']==0 for r in repair)
checks=(R/'logs/verify_final.log').read_text();assert 'AUDIT_DONE' in checks and 'Traceback' not in checks
for p in (R/'new_probes').rglob('*.json'):json.loads(p.read_text(encoding='utf-8'))
files={}
def add(p,arc):
    if p.is_file() and '__pycache__' not in p.parts:files[arc]=p
def tree(base,prefix):
    if base.exists():
        for p in base.rglob('*'):add(p,prefix+'/'+p.relative_to(base).as_posix())
tree(R/'new_probes','new_probes');tree(R/'logs','logs')
for p in R.iterdir():
    if p.is_file() and p.suffix in ['.py','.sh','.json','.txt','.log','.done']:add(p,'run_metadata/'+p.name)
for name in ['preds','reports','results','cache']:
    tree(W/'predict_boxes_all_schemes'/name,'historical/predict_boxes_all_schemes/'+name)
for project in W.glob('AuroraEvidence*'):
    tree(project/'server_reevaluation','historical/'+project.name+'/server_reevaluation')
for project in W.iterdir():
    if not project.is_dir():continue
    for p in project.rglob('*'):
        if p.suffix in ['.py','.yaml','.yml'] and '__pycache__' not in p.parts:add(p,'reproduction_sources/'+p.relative_to(W).as_posix())
# Prior completed server outputs are included too, so no generated vectors are left only on the server.
for p in AUDIT.iterdir():
    if p.is_file() and p.suffix in ['.json','.jsonl','.npz','.pt','.py','.sh','.log','.html','.md','.done']:add(p,'previous_audit/'+p.name)
for name in ['instruct_test.json','embedding_test.json','smoke_vectors.pt','smoke_test.py','requirements.lock.txt','README.md','instruct_test.log','embedding_test.log','pip_check.log']:
    add(R.parent/name,'deployment_validation/'+name)
rows=[]
for arc,p in sorted(files.items()):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    rows.append({'path':arc,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
manifest={'created_epoch':time.time(),'files':rows,'file_count':len(rows),'total_bytes':sum(r['bytes'] for r in rows),'scope':'All newly generated experiment results, logs, checkpoints, vectors, sources, and prior audit outputs; uploaded original input caches and original Qwen model downloads are not generated experiment outputs.','all_new_experiments_finished':True}
(R/'result_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
archive=R/'all_results.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
    for arc,p in sorted(files.items()):tar.add(p,arcname=arc,recursive=False)
    tar.add(R/'result_manifest.json',arcname='result_manifest.json')
h=hashlib.sha256()
with archive.open('rb') as f:
    while b:=f.read(8*1024**2):h.update(b)
summary={'archive_sha256':h.hexdigest(),'archive_bytes':archive.stat().st_size,'result_files':len(rows),'uncompressed_bytes':manifest['total_bytes']}
(R/'archive_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary),flush=True)
