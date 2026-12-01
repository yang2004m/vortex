"""CPU-only input freeze and upload bundle; existing weights are reused remotely."""
from pathlib import Path
import json,hashlib,tarfile,collections,datetime
from PIL import Image
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    assert not (ROOT/'input_manifest.json').exists(),'Input freeze already exists; no overwrite.'
    datasets=[('Event',PROJECT.parent/'000/Event',433),('YellowRiver',PROJECT.parent/'000/Yellow River Station All-sky imager aurora dataset',9201)]
    rows=[];profile={};members=[]
    for name,folder,count in datasets:
        files=sorted([p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ['.png','.jpg','.jpeg']],key=lambda p:p.relative_to(folder).as_posix().lower())
        assert len(files)==count
        shapes=collections.Counter()
        for i,p in enumerate(files):
            with Image.open(p) as im:im.load();w,h=im.size;mode=im.mode
            key=('event' if name=='Event' else 'yellow')+f'_{i:05d}';image=f'data/images/{name}/{key}{p.suffix.lower()}'
            r=dict(index=len(rows),dataset=name,key=key,filename=p.name,relative_source=p.relative_to(folder).as_posix(),original_path=str(p.resolve()),image=image,image_sha256=sha(p),width=w,height=h,mode=mode,label=None)
            rows.append(r);members.append((p,image));shapes[f'{w}x{h}/{mode}']+=1
            if (i+1)%2000==0:print(name,'images verified',i+1,flush=True)
        profile[name]=dict(images=count,shapes=dict(shapes),source=str(folder.resolve()))
    models=read(PROJECT/'Event_全模型本地推理_20261106/manifest.json')['models']
    for m in models:
        relative=Path(m['weight']).relative_to('D:/Aurora_Cloud_Backup_20261106/mirror').as_posix()
        m['local_weight']=m.pop('weight');m['weight']='/root/autodl-tmp/'+relative
    assert len(models)==105
    write(ROOT/'input_manifest.json',rows);write(ROOT/'model_manifest.json',models);write(ROOT/'data_profile.json',profile)
    policy=dict(input_size=[448,448],preprocessing='full-view RGB conversion and bicubic448; no crop, no brightness normalization, original bytes retained',
        output_coordinates='continuous native-image xyxy; normalized x multiplied by original width, y by original height',
        classification='independent sigmoid(logit), class1 iff logit>=0; classifier does not gate boxes; CLASS0 untrained flagged',
        decoder='valid circular grid, stable score descending, first nondegenerate clamped box, threshold0.3, at most one; empty retained',
        labels='unknown; preserve source folders as provenance, no localization/classification F1 without verified truth',
        historical_precision='signed official FP16 encoder, FP16 features, FP32 head',core_precision='signed official FP16 tensors widened to FP32, exact saved deltas, native BF16 autocast; FP32 head',
        encoder_micro_batch=2,historical_encoder_batch=4,head_batch=16,
        smoke_images='fixed first4 Event +first4 YellowRiver; every105 model',parity_reference_images=16,
        parity_tolerance=dict(logit_atol=.003,logit_rtol=.001,box_px_atol=.5,score_atol=.003),
        new_optimizer_updates=0,automatic_training=False,automatic_retry=False)
    write(ROOT/'frozen_policy.json',policy)
    with tarfile.open(ROOT/'images.tar','w') as t:
        for p,name in members:t.add(p,arcname=name,recursive=False)
    write(ROOT/'input_bundle_receipt.json',dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),images=len(rows),models=105,prediction_rows=len(rows)*105,profile=profile,
        images_tar_bytes=(ROOT/'images.tar').stat().st_size,images_tar_sha256=sha(ROOT/'images.tar'),manifest_sha256=sha(ROOT/'input_manifest.json'),model_manifest_sha256=sha(ROOT/'model_manifest.json'),policy_sha256=sha(ROOT/'frozen_policy.json'),new_gpu_forwards=0,new_optimizer_updates=0))
    print('INPUTS_READY',len(rows),'images',len(rows)*105,'predictions',flush=True)
if __name__=='__main__':main()
