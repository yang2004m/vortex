"""CPU export of already saved predictions/heatmaps. No torch/model imports."""
from pathlib import Path
import json,hashlib,tarfile,datetime,shutil
BASE=Path('/root/autodl-tmp/aurora_ablation_20261104');PKG=BASE/'aurora_b_cloud';RUN=PKG/'runs/20261104_234002'
OUT=BASE/'same_dataset_comparison_20261105';OUT.mkdir(exist_ok=False)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
assert shutil.disk_usage(BASE).free>20*1024**3
plan=read(RUN/'plan.json');assert len(plan)==96
data=dict(configurations=32,models=96,seeds=[26,27,28],phase='fixed final; no best-weight selection',models_data=[],images=[])
ref=None;files=[];total=0
for j in plan:
    folder=RUN/j['job'];c=read(folder/'completion_receipt.json');e=read(RUN/'process_exits'/(j['job']+'.json'));assert c['status']=='PASS' and e['exit_code']==0
    p=folder/'final';rows=read(p/'predictions.json');keys=[(x['key'],x['image_sha256']) for x in rows]
    receipt=read(p/'inference_receipt.json');assert receipt['status']=='PASS' and receipt['images']==177
    if ref is None:
        ref=keys
        data['images']=[{k:v for k,v in x.items() if k not in ['predictions','classification_logit','heat']} for x in rows]
    assert keys==ref,j['job']
    records=[]
    for x in rows:
        f=p/x['heat'];assert f.exists();rel='heat/'+j['job']+'/'+f.name;records.append(dict(key=x['key'],predictions=x['predictions'],classification_logit=x['classification_logit'],heat=rel))
        files.append(dict(path=str(f),relative=rel,sha256=sha(f),bytes=f.stat().st_size))
    data['models_data'].append(dict(id=j['id'],job=j['job'],seed=j['seed'],title=j['title'],category=j['category'],config=j['config'],
        predictions_sha256=sha(p/'predictions.json'),inference_receipt=receipt,records=records))
    total+=len(rows)
assert len(ref)==177 and len({x[1] for x in ref})==177 and total==16992
for x in data['images']:assert sha(PKG/x['image'])==x['image_sha256']
data['image_rows']=177;data['prediction_rows']=16992;data['new_model_forwards']=0;data['new_optimizer_updates']=0
(OUT/'comparison_data.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
(OUT/'file_manifest.json').write_text(json.dumps(files,indent=2))
receipt=dict(status='EXPORTED_EXISTING_OUTPUTS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    configurations=32,models=96,image_rows=177,unique_image_sha=177,prediction_rows=total,heatmaps=len(files),new_optimizer_updates=0,new_model_forwards=0,
    common_image_order_and_sha_verified=True,original_sources_unchanged=True,all_formal_workers_exit0_verified=True,
    data_sha256=sha(OUT/'comparison_data.json'),file_manifest_sha256=sha(OUT/'file_manifest.json'),export_code_sha256=sha(Path(__file__)))
(OUT/'export_receipt.json').write_text(json.dumps(receipt,indent=2))
archive=OUT/'existing_predictions_and_heatmaps.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as t:
    for name in ['comparison_data.json','file_manifest.json','export_receipt.json']:t.add(OUT/name,arcname=name)
    for f in files:t.add(f['path'],arcname=f['relative'])
    for x in data['images']:t.add(PKG/x['image'],arcname=x['image'])
receipt.update(archive_bytes=archive.stat().st_size,archive_sha256=sha(archive))
(OUT/'archive_receipt.json').write_text(json.dumps(receipt,indent=2))
print('EXPORT_COUNTS',receipt['models'],receipt['image_rows'],receipt['prediction_rows'],receipt['archive_bytes'],flush=True)
print('ARCHIVE_SHA_A',receipt['archive_sha256'][:32]);print('ARCHIVE_SHA_B',receipt['archive_sha256'][32:])
