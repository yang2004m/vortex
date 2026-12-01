import collections,hashlib,json,tarfile
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT.parent/'data/Aurora-tscam调整后'
files=sorted(p for p in SOURCE.rglob('*') if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp']);rows=[]
with tarfile.open(ROOT/'images.tar','w') as tar:
    for i,p in enumerate(files):
        rel=p.relative_to(SOURCE).as_posix()
        with Image.open(p) as im:im.verify()
        with Image.open(p) as im:size=list(im.size)
        sha=hashlib.sha256(p.read_bytes()).hexdigest();asset=f'images/{i:06d}{p.suffix.lower()}'
        rows.append({'index':i,'id':rel,'source_relative_path':rel,'source_absolute_path':str(p.resolve()),'asset':asset,'size_wh':size,'sha256':sha,'split':p.relative_to(SOURCE).parts[0],'directory_group':p.relative_to(SOURCE).parts[1]})
        tar.add(p,arcname=asset,recursive=False)
manifest={'source':str(SOURCE.resolve()),'images':rows,'count':len(rows),'group_counts':dict(collections.Counter(r['split']+'/'+r['directory_group'] for r in rows)),'unique_sha256':len(set(r['sha256'] for r in rows)),'directory_labels_used_by_model':False}
(ROOT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(ROOT/'task_contract.json').write_text(json.dumps({'models':['MSP A7','D8'],'shutdown_after_verified_local_backup':True,'save_features':['whole-image 2048d','all candidate-window 2048d'],'prediction_protocol':'Existing five-fold seed0 checkpoint average, top5 after IoU0.3 NMS','input_images':len(rows)},indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in manifest.items() if k!='images'},ensure_ascii=False),flush=True)
print('archive_bytes',(ROOT/'images.tar').stat().st_size,flush=True)
