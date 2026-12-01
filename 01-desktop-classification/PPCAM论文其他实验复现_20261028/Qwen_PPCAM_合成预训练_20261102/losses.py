import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from network import valid_grid
from model_v1 import loss_function as v1_loss,targets,dense_boxes_v1
_mask_cache={}
def mask_target(rows,device):
    a=[]
    for r in rows:
        p=r.get('mask')
        if p not in _mask_cache:
            if p:
                x=torch.from_numpy((np.asarray(Image.open(p))>0).astype('float32'))[None,None]
                x=F.adaptive_max_pool2d(x,(14,14))[0,0]
            else:x=torch.zeros(14,14)
            _mask_cache[p]=x
        a.append(_mask_cache[p])
    return torch.stack(a).to(device)[:,None]
def balanced_map(pred,target,valid):
    loss=F.binary_cross_entropy(pred.clamp(1e-6,1-1e-6),target,reduction='none').flatten(1)
    t=target.flatten(1);v=valid[None].float();pos=t*v;neg=(1-t)*v
    p=(loss*pos).sum(1)/pos.sum(1).clamp_min(1);n=(loss*neg).sum(1)/neg.sum(1).clamp_min(1)
    return torch.where(pos.sum(1)>0,.5*(p+n),n).mean()
def image_loss(out,labels):
    return F.binary_cross_entropy_with_logits(out['class_score'],labels.float())+.25*F.cross_entropy(out['semantic_logits'],labels.long())
def source_loss(out,rows,c,pair=False):
    dev=out['R'].device;t=mask_target(rows,dev);valid=valid_grid(dev)
    geom,part=v1_loss(out['objectness'],out['boxes'],rows,'v1',c)
    lp=balanced_map(out['P'],t,valid);lr=balanced_map(out['R'],t,valid)
    li=image_loss(out,torch.tensor([int(r['present']) for r in rows],device=dev))
    pair_map=out['P'].sum()*0;pair_box=out['boxes'].sum()*0
    if pair:
        half=len(rows)//2;assert all(rows[i]['boxes']==rows[i+half]['boxes'] for i in range(half))
        pair_map=(out['P'][:half].flatten(1)[:,valid]-out['P'][half:].flatten(1)[:,valid]).abs().mean()
        _,ix,_,weights,_=targets(rows[:half],14,14,dev,c['neighbor_radius'],c['neighbor_sigma'])
        if ix:
            b=dense_boxes_v1(out['boxes']);diff=torch.stack([(b[i,y,x]-b[i+half,y,x]).abs().mean() for i,y,x in ix])
            pair_box=(diff*weights).sum()/max(1,sum(bool(r['boxes']) for r in rows[:half]))
    total=geom+lp+lr+li+(c['pair_weight']*(pair_map+pair_box) if pair else 0)
    return total,{'geometry':float(geom.detach()),**part,'pattern_map':float(lp.detach()),'coupled_map':float(lr.detach()),
        'image_class':float(li.detach()),'pair_map':float(pair_map.detach()),'pair_box':float(pair_box.detach())}
