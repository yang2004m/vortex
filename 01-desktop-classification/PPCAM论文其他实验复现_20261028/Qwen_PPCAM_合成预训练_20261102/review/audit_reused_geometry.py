"""CPU dataset diagnosis, no fitted model, no new images or labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from common import ROOT,read,write,utc
from metrics import iou,map_boxes,matching
rows=read(ROOT/'data/reuse_01/synthetic.json')['rows'];unique={r['group_id']:r for r in rows if r['present']}
records=[];yy,xx=np.mgrid[:440,:440];fov=(xx-219.5)**2+(yy-219.5)**2<210**2
for gid,r in unique.items():
    a=np.asarray(Image.open(r['mask']))>0;ys,xs=np.where(a);b=[float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)]
    grid=np.zeros((14,14),dtype='float32')
    for y in range(14):
        for x in range(14):grid[y,x]=a[int(y*440/14):int(np.ceil((y+1)*440/14)),int(x*440/14):int(np.ceil((x+1)*440/14))].any()
    oracle={str(t):bool(matching([p['xyxy'] for p in map_boxes(grid,t)],r['boxes'])) for t in [.3,.5,.7]}
    records.append({'group_id':gid,'split':r['split'],'tight_mask_box_vs_design_iou':float(iou([b],r['boxes'])[0,0]),'coarse_mask_oracle_match':oracle})
brightness=[]
for r in rows:
    if not r['present']:continue
    im=np.asarray(Image.open(r['image']));b=r['boxes'][0];inside=(xx>=b[0])&(xx<b[2])&(yy>=b[1])&(yy<b[3])&fov
    outside=(~inside)&fov
    brightness.append({'id':r['id'],'brightness':r['brightness'],'target_q95':float(np.quantile(im[inside],.95)),
        'outside_q95':float(np.quantile(im[outside],.95)),'target_max':int(im[inside].max()),'outside_max':int(im[outside].max())})
write(ROOT/'review/reused_data_diagnostics.json',{'utc':utc(),'new_gpu_forwards':0,'new_optimization':0,
    'geometries':records,'tight_mask_iou_median':float(np.median([r['tight_mask_box_vs_design_iou'] for r in records])),
    'oracle_coarse_match_fraction':{str(t):float(np.mean([r['coarse_mask_oracle_match'][str(t)] for r in records])) for t in [.3,.5,.7]},
    'brightness_records':brightness,'target_q95_lower_than_outside_fraction':float(np.mean([r['target_q95']<r['outside_q95'] for r in brightness])),
    'target_max_lower_than_outside_fraction':float(np.mean([r['target_max']<r['outside_max'] for r in brightness])),
    'warning':'oracle is a dataset geometry diagnostic, not a trained-model localization result'})
print({k:v for k,v in read(ROOT/'review/reused_data_diagnostics.json').items() if k not in ['geometries','brightness_records']})
