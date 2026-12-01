"""Posthoc CPU diagnostics only. No model imports, checkpoint reads or forwards."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from metrics import iou,map_boxes,matching
OUT=Path(__file__).resolve().parent
RUN=ROOT/'runs/20261103_130142_288652'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(ROOT/'data/source.json')['rows']
stats={};cache={}
for split in ['train','validation','test']:
    rr=[r for r in rows if r['split']==split]
    if not rr:continue
    vals=[];gridvals=[];hits=0;predn=0;gn=0;examples=[];ranked=[]
    for r in rr:
        if not r['label']:continue
        key=r['mask']
        if key not in cache:
            a=np.asarray(Image.open(key).convert('L'))>0
            yy,xx=np.where(a);bb=[float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1)]
            core=binary_erosion(a,iterations=2)
            t=np.zeros((14,14),np.float32)
            for y in range(14):
                for x in range(14):
                    c=core[int(np.floor(y*440/14)):int(np.ceil((y+1)*440/14)),int(np.floor(x*440/14)):int(np.ceil((x+1)*440/14))]
                    t[y,x]=float(c.mean()>=.05 and (x-6.5)**2+(y-6.5)**2<6.9**2)
            cache[key]=(bb,[b['xyxy'] for b in map_boxes(t,.5)])
        bb,pp=cache[key];gt=r['boxes'];mm=iou([bb],gt);vals.extend(mm.max(0).tolist());ranked.append((float(mm.max()),r,bb))
        mm=iou(pp,gt);gridvals.extend(mm.max(0).tolist() if pp else [0.]*len(gt))
        hits+=matching(pp,gt);predn+=len(pp);gn+=len(gt)
        if len(examples)<3:examples.append({'id':r['id'],'image':r['image'],'mask':r['mask'],'gt':gt,'mask_bbox':bb,'positive_grid_boxes':pp})
    def dist(v):return {'min':float(np.min(v)),'q25':float(np.quantile(v,.25)),'median':float(np.median(v)),'q75':float(np.quantile(v,.75)),'mean':float(np.mean(v)),'fraction_below_05':float(np.mean(np.asarray(v)<.5))}
    ranked.sort(key=lambda x:(x[0],x[1]['id']))
    chosen=[ranked[0],ranked[len(ranked)//2]]
    plate=Image.new('RGB',(880,480*len(chosen)),(240,240,240));dd=ImageDraw.Draw(plate)
    visual_examples=[]
    for ii,(overlap,r,bb) in enumerate(chosen):
        im=Image.open(r['image']).convert('RGB');d=ImageDraw.Draw(im)
        for box in r['boxes']:d.rectangle(box,outline='#56B4E9',width=3)
        d.rectangle(bb,outline='#E69F00',width=2)
        plate.paste(im,(0,ii*480));plate.paste(Image.open(r['mask']).convert('RGB'),(440,ii*480))
        dd.text((4,ii*480+444),f"{r['id']} IoU(mask_bbox,design_box)={overlap:.4f}",fill='black')
        dd.text((4,ii*480+460),'Blue=design box Orange=mask bbox; right=original design mask',fill='black')
        visual_examples.append({'id':r['id'],'image':r['image'],'mask':r['mask'],'design_boxes':r['boxes'],'mask_bbox':bb,'iou':overlap,'selection':'minimum and median mask-bbox IoU; diagnostic only'})
    plate.save(OUT/f'{split}_label_geometry.png')
    stats[split]={'images':len(rr),'positive_images':len(vals),'independent_design_parents':len(set(r['parent_group_id'] for r in rr)),
        'mask_bbox_vs_gt_iou':dist(vals),'positive_grid_decoder_vs_gt_iou':dist(gridvals),
        'positive_grid_decoder_matching':{'tp':hits,'fp':predn-hits,'fn':gn-hits,'f1':2*hits/(predn+gn)},'examples':examples,'visual_examples':visual_examples}
rawstats={}
for name in ['synthetic_test','real_known','real_unboxed']:
    b=np.load(RUN/'baseline'/f'{name}_raw.npz');c=np.load(RUN/'C_mask'/f'{name}_raw.npz')
    yy,xx=np.mgrid[:14,:14];valid=(xx-6.5)**2+(yy-6.5)**2<6.9**2
    active=b['P']>.5
    rawstats[name]={'P_bitwise_identical':bool(np.array_equal(b['P'],c['P']))}
    for arm,z in [('baseline',b),('C_mask',c)]:
        rawstats[name][arm]={'mean_S_in_fov':float(z['S'][:,valid].mean()),'mean_S_where_P_gt05':float(z['S'][active].mean()),
            'P_gt05_cells':int(active.sum()),'R_gt05_cells':int((z['R']>.5).sum()),'R_gt03_cells':int((z['R']>.3).sum())}
metrics={}
for arm in ['baseline','C_mask']:
    metrics[arm]={n:read(RUN/arm/f'{n}_metrics.json') for n in ['synthetic_test','synthetic_test_secondary','real_known','real_known_secondary','real_unboxed']}
    metrics[arm]['threshold_policy']=read(RUN/arm/'threshold_policy.json')
result={'scope':'CPU posthoc descriptive diagnostics. Positive-grid decoder sets ignored cells to zero; not an oracle performance upper bound. Not a new trained method.',
        'new_model_forwards':0,'new_updates':0,'geometry':stats,'saved_maps':rawstats,'metrics':metrics,
        'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/source.json',RUN/'integrity_audit.json',ROOT/'metrics.py',ROOT/'spatial.py',ROOT/'network.py']}}
(OUT/'evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'geometry':{s:{k:v for k,v in x.items() if k not in ['examples','visual_examples']} for s,x in stats.items()},'saved_maps':rawstats},indent=2))
