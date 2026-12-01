import hashlib,json,tarfile
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'workspace';A=Path('/root/autodl-tmp/qwen/aurora_audit_20261118')
assert (R/'features_export.done').exists()
base=json.loads((R/'result_manifest.json').read_text(encoding='utf-8'));old={r['path']:r for r in base['files']};files={}
for arc in old:
    if arc.startswith('new_probes/'):p=R/arc
    elif arc.startswith('logs/'):p=R/arc
    elif arc.startswith('run_metadata/'):p=R/arc.split('/',1)[1]
    elif arc.startswith('historical/'):p=W/arc.split('/',1)[1]
    elif arc.startswith('reproduction_sources/'):p=W/arc.split('/',1)[1]
    elif arc.startswith('previous_audit/'):p=A/arc.split('/',1)[1]
    elif arc.startswith('deployment_validation/'):p=R.parent/arc.split('/',1)[1]
    else:raise ValueError(arc)
    assert p.is_file(),p;files[arc]=p
for p in (R/'new_probes').rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts:files['new_probes/'+p.relative_to(R/'new_probes').as_posix()]=p
for p in R.iterdir():
    if p.is_file() and p.suffix in ['.py','.sh','.json','.txt','.log','.done'] and p.name not in ['delta_collect.log','delta_archive_verification.json','delta_manifest.json','final_result_manifest.json']:
        files['run_metadata/'+p.name]=p
rows=[];changed=[]
for arc,p in sorted(files.items()):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    row={'path':arc,'bytes':p.stat().st_size,'sha256':h.hexdigest()};rows.append(row)
    if arc not in old or old[arc]['sha256']!=row['sha256']:changed.append(row)
manifest={'files':rows,'file_count':len(rows),'total_bytes':sum(r['bytes'] for r in rows),'base_archive':'all_results.tar.gz','delta_archive':'feature_additions.tar.gz'}
(R/'final_result_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(R/'delta_manifest.json').write_text(json.dumps({'files':changed},ensure_ascii=False,indent=2),encoding='utf-8')
p=R/'feature_additions.tar.gz'
with tarfile.open(p,'w:gz',compresslevel=3) as tar:
    for row in changed:tar.add(files[row['path']],arcname=row['path'])
    tar.add(R/'final_result_manifest.json',arcname='final_result_manifest.json');tar.add(R/'delta_manifest.json',arcname='delta_manifest.json')
h=hashlib.sha256()
with p.open('rb') as f:
    while b:=f.read(8*1024**2):h.update(b)
summary={'archive_sha256':h.hexdigest(),'archive_bytes':p.stat().st_size,'changed_files':len(changed),'total_final_files':len(rows)}
(R/'delta_archive_verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
