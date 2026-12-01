"""C arm: local semantic supervision, not crop/ROI-average classification."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,binary_dilation
import torch
from torch.nn import functional as F
from network import valid_grid
from common import ROOT,read

def target_from_mask(mask,config):
    """Positive core occupancy; negative only far from mask; everything else ignored."""
    a=np.asarray(mask,dtype=bool);assert a.shape==(440,440)
    core=binary_erosion(a,iterations=config['positive_erode_pixels']) if a.any() else a
    expanded=binary_dilation(a,iterations=config['negative_dilate_pixels']) if a.any() else a
    coverage=F.adaptive_avg_pool2d(torch.from_numpy(core.astype('float32'))[None,None],(14,14))[0,0]
    expanded_cells=F.adaptive_max_pool2d(torch.from_numpy(expanded.astype('float32'))[None,None],(14,14))[0,0]>0
    pos=coverage>=config['positive_cell_coverage'];neg=~expanded_cells;valid=valid_grid('cpu').reshape(14,14)
    pos&=valid;neg&=valid
    assert not (pos&neg).any()
    result=torch.full((14,14),-1.,dtype=torch.float32);result[neg]=0.;result[pos]=1.
    if a.any() and not pos.any():raise RuntimeError('Positive mask disappears at declared core/grid rules; no silent empty target')
    if not neg.any():raise RuntimeError('No confirmed background cells')
    return result

class Targets:
    def __init__(self,config=None):self.cache={};self.config=config or read(ROOT/'config.json')
    def __call__(self,rows,device):
        arrays=[]
        for r in rows:
            p=r.get('mask')
            if p not in self.cache:
                if p:
                    with Image.open(p) as im:a=np.asarray(im.convert('L'))>0
                else:a=np.zeros((440,440),dtype=bool)
                self.cache[p]=target_from_mask(a,self.config)
            t=self.cache[p];assert bool((t==1).any())==bool(r['label'])
            arrays.append(t)
        return torch.stack(arrays).to(device)

def balanced_spatial_loss(logits,target):
    """Mean of foreground/background means per image; negative images use background only."""
    assert logits.shape==target.shape and logits.ndim==3
    pos=target==1;neg=target==0
    raw=F.binary_cross_entropy_with_logits(logits,target.clamp_min(0),reduction='none')
    pc=pos.sum((1,2));nc=neg.sum((1,2));assert (nc>0).all()
    pl=(raw*pos).sum((1,2))/pc.clamp_min(1);nl=(raw*neg).sum((1,2))/nc
    per=torch.where(pc>0,.5*(pl+nl),nl)
    return per.mean(),per

def semantic_loss(out,target):return balanced_spatial_loss(out['semantic_map'][:,1]-out['semantic_map'][:,0],target)[0]

def freeze_semantic_only(model):
    model.requires_grad_(False);model.semantic.requires_grad_(True)
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={'semantic.weight','semantic.bias'}
