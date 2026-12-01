"""Safe source crops: whole targets positive, separated areas negative, partial targets excluded."""
from pathlib import Path
import time,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,OLD,PRIOR,read,write,sha,utc,budget
YY,XX=np.mgrid[:440,:440]
FOV=(XX-219.5)**2+(YY-219.5)**2<216**2
def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def positive_window(box,rng):
    x1,y1,x2,y2=box;minimum=int(np.ceil(max(x2-x1,y2-y1)+24))
    if x1<12 or y1<12 or x2>428 or y2>428:return None
    choices=[]
    for side in [96,128,160,192,224,280,352,440]:
        if side<minimum:continue
        lowx=max(0,int(np.ceil(x2+12-side)));highx=min(440-side,int(np.floor(x1-12)))
        lowy=max(0,int(np.ceil(y2+12-side)));highy=min(440-side,int(np.floor(y1-12)))
        if lowx<=highx and lowy<=highy:choices.append((side,lowx,highx,lowy,highy))
    if not choices:return None
    side,lowx,highx,lowy,highy=choices[int(rng.integers(0,min(3,len(choices))))]
    x=int(rng.integers(lowx,highx+1));y=int(rng.integers(lowy,highy+1));return [x,y,x+side,y+side]
def negative_window(image,boxes,rng):
    fov=FOV;choices=[];partial=0
    expanded=[[b[0]-16,b[1]-16,b[2]+16,b[3]+16] for b in boxes]
    for k in range(80):
        side=int(rng.choice([96,128,160,192,224]));x=int(rng.integers(0,441-side));y=int(rng.integers(0,441-side));w=[x,y,x+side,y+side]
        if any(intersection(w,b)>0 for b in expanded):partial+=1;continue
        roi=image[y:y+side,x:x+side];valid=fov[y:y+side,x:x+side]
        if valid.mean()<.8:continue
        # Difficult bright bands are useful negatives; keep all sources and their split intact.
        sampled=roi[::4,::4];sample_valid=valid[::4,::4]
        choices.append((float(np.quantile(sampled[sample_valid],.9)),w))
    if not choices:raise RuntimeError('No verified separated negative crop in bounded80 candidates')
    choices.sort(reverse=True,key=lambda t:t[0]);return choices[int(rng.integers(0,min(4,len(choices))))][1],partial
def prepare():
    out=ROOT/'data/attempt_03';out.mkdir(exist_ok=False);(out/'images').mkdir();c=read(ROOT/'config.json')
    assert read(PRIOR/'supervisor_exit.json')['exit_code']==0 and read(PRIOR/'H/integrity_audit.json')['status']=='PASS'
    source=read(OLD/'data/reuse_01/synthetic.json')['rows'];rows=[];bindings={};partial=0;excluded_sources=[]
    for i,r in enumerate(source):
        if i%128==0:budget(out);print(f'CROP {i}/{len(source)}',flush=True)
        p=Path(r['image']);assert sha(p)==r['image_sha256'];bindings[str(p)]=r['image_sha256'];im=Image.open(p).convert('L');a=np.asarray(im)
        rng=np.random.default_rng(260003000+i*107);windows=[]
        if r['present']:
            w=positive_window(r['boxes'][0],rng)
            if w is None:excluded_sources.append({'id':r['id'],'reason':'whole target+12px context unavailable at image boundary','boxes':r['boxes'],'split':r['split']})
            else:windows.append((1,w))
        window,excluded=negative_window(a,r['boxes'],rng);partial+=excluded;windows.append((0,window))
        for lab,w in windows:
            if lab:
                assert intersection(w,r['boxes'][0])==intersection(r['boxes'][0],r['boxes'][0])
                assert all(w[0]<=b[0]-12 and w[1]<=b[1]-12 and w[2]>=b[2]+12 and w[3]>=b[3]+12 for b in r['boxes'])
            else:assert all(intersection(w,[b[0]-16,b[1]-16,b[2]+16,b[3]+16])==0 for b in r['boxes'])
            rid=r['id']+f'_crop{lab}';path=out/'images'/f'{rid}.png'
            im.crop(w).resize((440,440),Image.Resampling.BICUBIC).save(path,compress_level=3)
            rows.append({'id':rid,'image':str(path),'image_sha256':sha(path),'label':lab,'split':r['split'],
                'window_xyxy':w,'source_id':r['id'],'source_image':r['image'],'source_feature':r['feature'],
                'parent_group_id':r['parent_group_id'],'scene_id':r['scene_id'],'original_boxes':r['boxes'],
                'label_rule':'entire box+12pxcontext' if lab else 'no intersection with any box+16pxguard',
                'output_size':[440,440],'encoder_size':[448,448]})
    parents={s:{r['parent_group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert all(not parents[a]&parents[b] for a in parents for b in parents if a!=b)
    write(out/'manifest.json',{'rows':rows,'source_manifest_sha256':sha(OLD/'data/reuse_01/synthetic.json'),
        'counts':dict(collections.Counter(r['split'] for r in rows)),'class_counts':{s:dict(collections.Counter(r['label'] for r in rows if r['split']==s)) for s in parents},
        'parent_split':{s:sorted(v) for s,v in parents.items()},'partial_overlap_candidates_excluded':partial,
        'excluded_positive_sources':excluded_sources,
        'new_independent_shapes':0,'scope':'derived existing synthetic labels; no real boxes used for training','no_all_partial_as_negative':True})
    write(out/'input_binding.json',bindings)
    # Balanced preview from TRAIN only; development/test never used to adjust labels or crop rules.
    chosen=[r for lab in [1,0] for r in rows if r['split']=='train' and r['label']==lab][:0]
    pos=[r for r in rows if r['split']=='train' and r['label']==1][:8];neg=[r for r in rows if r['split']=='train' and r['label']==0][:8]
    selected=[z for pair in zip(pos,neg) for z in pair];sheet=Image.new('RGB',(880,4*250),(20,24,30));d=ImageDraw.Draw(sheet)
    for i,r in enumerate(selected):
        x=i%4*220;y=i//4*250;sheet.paste(Image.open(r['image']).convert('RGB').resize((220,220)),(x,y));d.text((x+5,y+223),f'{r["label"]}: {r["source_id"]}',fill='white')
    sheet.save(out/'preview16.png')
    write(out/'receipt.json',{'status':'CPU_CROPS_PASS_VISUAL_PENDING','utc':utc(),'images':len(rows),'new_gpu_forwards':0,'new_optimization':0,
        'source_originals_unchanged':True,'manifest_sha256':sha(out/'manifest.json'),'partial_candidates_excluded':partial})
    write(ROOT/'data/current.json',{'path':str(out),'manifest_sha256':sha(out/'manifest.json')})
    print(read(out/'receipt.json'),flush=True)
if __name__=='__main__':prepare()
