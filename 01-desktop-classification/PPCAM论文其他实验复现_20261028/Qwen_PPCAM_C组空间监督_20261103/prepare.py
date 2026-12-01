"""One-time CPU binding of existing source images, features and spatial targets."""
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np
from common import ROOT,OLD,PRIOR,CROP_RUN,read,write,sha,utc,budget
from spatial import Targets

def main():
    out=ROOT/'data';out.mkdir(exist_ok=False);budget(out)
    assert read(CROP_RUN/'supervisor_exit.json')['exit_code']==0 and read(CROP_RUN/'integrity_audit.json')['status']=='PASS'
    assert sha(PRIOR/'H/real_best.pt')==read(CROP_RUN/'baseline/initialization.json')['checkpoint_sha256']
    data=read(OLD/'data/reuse_01/synthetic.json');rows=data['rows'];target=Targets();bound={};counts=Counter();cellstats=[]
    for i,r in enumerate(rows):
        assert r['label']==int(r['present']);assert sha(r['image'])==r['image_sha256'];bound[r['image']]=r['image_sha256']
        for path in [r['feature'],r.get('mask')]:
            if path and path not in bound:bound[path]=sha(path)
        f=np.load(r['feature'],mmap_mode='r',allow_pickle=False);assert f.shape==(2560,14,14) and f.dtype==np.float16
        t=target([r],'cpu')[0];counts[(r['split'],r['label'])]+=1
        cellstats.append({'id':r['id'],'split':r['split'],'positive_cells':int((t==1).sum()),'negative_cells':int((t==0).sum()),'ignore_cells':int((t<0).sum())})
        if i%256==0:print(f'CPU BIND {i}/{len(rows)}',flush=True);budget(out)
    parents={s:{r['parent_group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert all(not parents[a]&parents[b] for a in parents for b in parents if a!=b)
    cfg=read(ROOT/'config.json');n=sum(r['split']=='train' for r in rows)
    assert n==1536 and cfg['epochs']*((n+cfg['batch_size']-1)//cfg['batch_size'])==cfg['max_updates']==2880
    write(out/'source.json',{'rows':rows,'source_manifest':str(OLD/'data/reuse_01/synthetic.json'),'source_manifest_sha256':sha(OLD/'data/reuse_01/synthetic.json'),
        'counts':{str(k):v for k,v in counts.items()},'parent_split':{k:sorted(v) for k,v in parents.items()},'new_independent_shapes':0})
    write(out/'input_binding.json',bound);write(out/'target_statistics.json',cellstats)
    # Existing real feature cache is read-only and used for final diagnostics only.
    real=read(OLD/'data/reuse_01/real.json');realrows=real['known_box_development']+[r for r in real['rows'] if r['split']=='test_unboxed'];rb={}
    for r in realrows:
        f=OLD/'cache/real'/f"{r['id']}_v0.npy";a=np.load(f,mmap_mode='r',allow_pickle=False);assert a.shape==(2560,14,14) and a.dtype==np.float16;rb[str(f)]=sha(f)
    write(out/'real_feature_binding.json',rb)
    write(ROOT/'checks/preparation.json',{'status':'CPU_PASS_VISUAL_PENDING','utc':utc(),'source_rows':len(rows),'training_rows':n,'epochs':cfg['epochs'],
        'planned_updates':cfg['max_updates'],'source_manifest_sha256':sha(out/'source.json'),'input_binding_sha256':sha(out/'input_binding.json'),
        'real_feature_binding_sha256':sha(out/'real_feature_binding.json'),'original_checkpoint_sha256':sha(PRIOR/'H/real_best.pt'),
        'real_manifest_sha256':sha(OLD/'data/reuse_01/real.json'),'new_encoder_forwards':0,'new_training_updates':0,
        'parent_split_disjoint':True,'nonempty_positive_target_verified':True,'target_statistics_sha256':sha(out/'target_statistics.json')})
    # Original / mask / 14x14 target: white positive, gray ignored, black negative.
    from PIL import ImageDraw
    pos=[r for r in rows if r['split']=='train' and r['label']==1];selected=[pos[k] for k in np.linspace(0,len(pos)-1,6,dtype=int)]
    sheet=Image.new('RGB',(990,6*355),'white');d=ImageDraw.Draw(sheet)
    for i,r in enumerate(selected):
        with Image.open(r['image']) as im:sheet.paste(im.convert('RGB').resize((330,330)),(0,i*355))
        with Image.open(r['mask']) as im:sheet.paste(im.convert('RGB').resize((330,330)),(330,i*355))
        t=target([r],'cpu')[0].numpy();a=np.where(t==1,255,np.where(t==0,0,110)).astype('uint8')
        sheet.paste(Image.fromarray(a).convert('RGB').resize((330,330),Image.Resampling.NEAREST),(660,i*355));d.text((5,i*355+333),r['id']+' | original / target mask / coarse labels',fill='black')
    sheet.save(out/'target_preview.png');print('CPU PREPARATION PASS; visual review pending',flush=True)

if __name__=='__main__':main()
