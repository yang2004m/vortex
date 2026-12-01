from pathlib import Path
import collections, hashlib, json, shutil, tarfile
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
DATA=ROOT/'data/杨卓强审核'
ASSETS=OUT/'inputs';ASSETS.mkdir(exist_ok=True)
jobs=[];sources=[]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for split in ['train','val']:
    for p in sorted((DATA/'output_evidence_v2'/split).glob('*/*.json')):
        if p.name.endswith('_review.json'):continue
        d=json.loads(p.read_text(encoding='utf-8'))
        src=DATA/'image'/split/p.parent.name/d['image_file']
        key=f'{split}_{p.parent.name}_{p.stem}'
        dest=ASSETS/(key+src.suffix.lower());shutil.copyfile(src,dest)
        regs=d['model_regions']
        with Image.open(src) as im:
            assert list(im.size)==d['image_size_wh'],p
            image=im.convert('RGB');w,h=image.size
        common={'image_key':key,'split':split,'group':p.parent.name,'source_image':str(src.relative_to(ROOT)).replace('\\','/'),'source_json':str(p.relative_to(ROOT)).replace('\\','/'),'source_sha256':digest(src),'json_sha256':digest(p)}
        jobs.append(dict(common,id=key+'__full',kind='full',asset='inputs/'+dest.name,reference_description='\n'.join(r['description_zh'] for r in regs),reference_explanation='\n'.join(r.get('explanation_zh','') for r in regs),reference_scope='concatenated_region_descriptions',region_ids=[r['region_id'] for r in regs],size_wh=[w,h]))
        for i,r in enumerate(regs):
            bbox=r['bbox_xyxy_pixels'];x1,y1,x2,y2=bbox
            assert all(isinstance(x,int) for x in bbox) and 0<=x1<x2<=w and 0<=y1<y2<=h,(p,bbox)
            patch=ASSETS/f'{key}__{i+1:02d}_{r["region_id"]}.png'
            image.crop(tuple(bbox)).save(patch)
            jobs.append(dict(common,id=key+f'__patch_{i+1:02d}',kind='patch',asset='inputs/'+patch.name,reference_description=r['description_zh'],reference_explanation=r.get('explanation_zh',''),reference_scope='region_description',region_ids=[r['region_id']],bbox_xyxy_pixels=bbox,size_wh=[x2-x1,y2-y1]))
        sources.append(common)
assert len(jobs)==2320 and len(sources)==1060
(OUT/'manifest.json').write_text(json.dumps({'jobs':jobs,'sources':sources},ensure_ascii=False,indent=2),encoding='utf-8')
summary={'images':len(sources),'jobs':len(jobs),'by_kind':dict(collections.Counter(j['kind'] for j in jobs)),'by_split_kind':dict(collections.Counter(j['split']+'_'+j['kind'] for j in jobs)),'input_policy':'original image copied byte-for-byte; patches cropped from original using JSON xyxy, right/bottom exclusive; no box overlays; reference text not provided to Instruct','full_reference_policy':'Full-image references concatenate region descriptions; these are regional references, not complete full-image annotations.'}
(OUT/'data_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
with tarfile.open(OUT/'inputs.tar.gz','w:gz') as tar:
    tar.add(ASSETS,arcname='inputs');tar.add(OUT/'manifest.json',arcname='manifest.json');tar.add(OUT/'data_audit.json',arcname='data_audit.json')
print(json.dumps(summary,ensure_ascii=False));print('archive_MB',round((OUT/'inputs.tar.gz').stat().st_size/1024**2,2))
