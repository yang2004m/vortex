from pathlib import Path
import json,hashlib,tarfile,csv,datetime,shutil
from PIL import Image
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent.parent;DATASET=PROJECT.parent.parent/'1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
assert shutil.disk_usage(ROOT).free>20*1024**3
archive=ROOT/'compact_target100.tar.gz';expected='5c49d7d486685a5d656c70458d31f8823649a81a480a159efbd243ecb51b9e1a';assert sha(archive)==expected
dest=ROOT/'compact_outputs';dest.mkdir(exist_ok=False)
with tarfile.open(archive) as t:
    for m in t.getmembers():assert (dest/m.name).resolve().is_relative_to(dest.resolve()) and (m.isfile() or m.isdir())
    t.extractall(dest)
data=json.loads((dest/'compact_data.json').read_text(encoding='utf-8'));receipt=json.loads((dest/'compact_receipt.json').read_text())
for name,h in receipt['files'].items():assert sha(dest/name)==h
import numpy as np
heat=np.load(dest/'compact_heatmaps.npz',allow_pickle=False)['objectness_uint8'];assert heat.shape==(96,100,14,14) and heat.dtype==np.uint8
files=sorted([p for p in DATASET.rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp','.tif','.tiff']],key=lambda p:str(p.relative_to(DATASET)).casefold())
bysha={x['image_sha256']:x for x in data['images']};scope=[];missing=[]
for p in files:
    h=sha(p)
    if h not in bysha:missing.append(str(p));continue
    row=bysha[h].copy();assert row['domain']=='target'
    with Image.open(p) as im:width,height=im.size
    assert (width,height)==(440,440)
    row.update(filename=str(p.relative_to(DATASET)),original_path=str(p),width=width,height=height);scope.append(row)
assert len(files)==100 and len(scope)==100 and not missing,dict(files=len(files),matched=len(scope),missing=missing)
assert len({r['key'] for r in scope})==100
keys={r['key'] for r in scope};data['images']=scope;data['dataset_path']=str(DATASET);data['image_rows']=100;data['prediction_rows']=9600
for mi,m in enumerate(data['models_data']):
    for ri,r in enumerate(m['records']):r['heat_grid_index']=[mi,ri]
    m['records']=[r for r in m['records'] if r['key'] in keys];assert len(m['records'])==100
    c=m['config'];m['classifier_trained']=(c['source_class_weight']>0 and c['source_epochs']>0) or (c['real_class_weight']>0 and c['real_epochs']>0 and c['stage']=='adapt')
data['scope_note']='All100 images from classification/1; SHA matched exactly. Fixed final outputs; seeds26/27/28 are repeats of32 configurations.'
save(ROOT/'review_data.json',data)
with (ROOT/'all_9600_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['filename','image_sha256','configuration','seed','classifier_trained','classification_logit','box_present','objectness_score','x1','y1','x2','y2'])
    lut={r['key']:r for r in scope}
    for m in data['models_data']:
        for r in m['records']:
            pr=r['predictions'];w.writerow([lut[r['key']]['filename'],lut[r['key']]['image_sha256'],m['id'],m['seed'],m['classifier_trained'],r['classification_logit'],bool(pr),pr[0]['score'] if pr else '',*(pr[0]['xyxy'] if pr else ['']*4)])
save(ROOT/'scope_receipt.json',dict(status='PASS',dataset=str(DATASET),images=100,matched_by_sha256=100,missing=[],configurations=32,models=96,predictions=9600,
    source_image_size=[440,440],source_heatmap_grids=9600,source_export_sha256=expected,review_data_sha256=sha(ROOT/'review_data.json'),new_inference_forwards=0,new_optimizer_updates=0,
    frame_name_training_overlap=sum(bool(r.get('frame_name_training_overlap')) for r in scope),default_seed=26,seed_selection='fixed, not selected by performance'))
print(json.dumps(dict(status='PASS',images=100,models=96,predictions=9600,dataset=str(DATASET)),ensure_ascii=False))
