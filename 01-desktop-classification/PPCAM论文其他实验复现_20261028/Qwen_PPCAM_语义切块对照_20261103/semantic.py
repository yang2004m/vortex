"""Only the same Conv2d semantic head is optimized. Other PPCAM/geometry weights frozen."""
import numpy as np
import torch
from torch.nn import functional as F
def region_logits(maps,rows):
    y,x=torch.meshgrid((torch.arange(14,device=maps.device)+.5)*440/14,(torch.arange(14,device=maps.device)+.5)*440/14,indexing='ij')
    fov=(x-220)**2+(y-220)**2<(6.9*440/14)**2
    result=[]
    for m,r in zip(maps,rows):
        a,b,c,d=r['window_xyxy'];mask=(x>=a)&(x<c)&(y>=b)&(y<d)&fov
        if not mask.any():raise RuntimeError('No full-image grid support in crop ROI')
        result.append(m[:,mask].mean(-1))
    return torch.stack(result)
def loss(model,crop_features,full_features,rows,weights,aligned):
    labels=torch.tensor([r['label'] for r in rows],device=crop_features.device)
    out=model(crop_features,valid_override=torch.ones(196,dtype=torch.bool,device=crop_features.device))
    local=F.cross_entropy(out['semantic_logits'],labels,weight=weights)
    full=model(full_features)
    roi=F.cross_entropy(region_logits(full['semantic_map'],rows),labels,weight=weights)
    value=local+(.5*roi if aligned else 0*roi)
    return value,{'crop_ce':float(local.detach()),'aligned_roi_ce':float(roi.detach())}
def freeze_semantic_only(model):
    model.requires_grad_(False);model.semantic.requires_grad_(True)
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={'semantic.weight','semantic.bias'}
