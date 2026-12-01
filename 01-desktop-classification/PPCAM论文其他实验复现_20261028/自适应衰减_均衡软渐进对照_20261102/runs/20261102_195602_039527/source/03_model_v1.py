"""V1: same parameters and score loss, weighted 3x3 regression + cross-cell offsets."""
import math
import torch
from torch.nn import functional as F
from vendor.models import LocalizationHead, dense_boxes as baseline_boxes, generalized_iou, loss_function as baseline_loss

def dense_boxes_v1(raw):
    _,_,h,w=raw.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=raw.device),torch.arange(w,device=raw.device),indexing='ij')
    # Linear offsets in grid units. A neighbor can express a center outside its own cell.
    cx=(xx+.5+raw[:,0])/w
    cy=(yy+.5+raw[:,1])/h
    wh=raw[:,2:].sigmoid()  # Deliberately unchanged from baseline.
    # Do not clip in the loss: gradients must remain when an edge crosses the image.
    return torch.stack([cx-wh[:,0]/2,cy-wh[:,1]/2,cx+wh[:,0]/2,cy+wh[:,1]/2],dim=-1)

def targets(rows,h,w,device,radius=1,sigma=1.):
    heat=torch.zeros((len(rows),1,h,w),device=device)
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    indices=[];boxes=[];weights=[];offsets=[]
    for i,row in enumerate(rows):
        if len(row['boxes'])>1:raise ValueError('This controlled ablation supports one synthetic target per image only')
        if not row['boxes']:continue
        gt=torch.as_tensor(row['boxes'][0],device=device,dtype=torch.float32)/440
        if not ((gt>=0).all() and (gt<=1).all() and (gt[2:]>gt[:2]).all()):raise ValueError('Invalid continuous xyxy target')
        cx,cy=(gt[:2]+gt[2:])/2
        ix=min(w-1,int(cx.item()*w));iy=min(h-1,int(cy.item()*h))
        heat[i,0]=torch.exp(-((xx-ix)**2+(yy-iy)**2)/2)
        cells=[(y,x) for y in range(max(0,iy-radius),min(h,iy+radius+1)) for x in range(max(0,ix-radius),min(w,ix+radius+1))]
        ws=[math.exp(-((x-ix)**2+(y-iy)**2)/(2*sigma*sigma)) for y,x in cells]
        norm=sum(ws)
        for (y,x),weight in zip(cells,ws):
            indices.append((i,y,x));boxes.append(gt);weights.append(weight/norm)
            offsets.append(torch.stack([cx*w-(x+.5),cy*h-(y+.5)]))
    return heat,indices,boxes,torch.tensor(weights,device=device),offsets

def score_loss(logits,heat,positive_images):
    prob=logits.sigmoid().clamp(1e-5,1-1e-5);pos=heat.eq(1)
    return (-(1-prob).pow(2)*prob.log()*pos-prob.pow(2)*(1-prob).log()*(1-heat).pow(4)*(~pos)).sum()/max(1,positive_images)

def loss_function(logits,raw,rows,variant,c):
    if variant=='baseline':return baseline_loss(logits,raw,rows)
    if variant!='v1':raise ValueError(variant)
    h,w=logits.shape[-2:]
    heat,indices,gt,weights,_=targets(rows,h,w,logits.device,c['neighbor_radius'],c['neighbor_sigma'])
    npos=sum(bool(r['boxes']) for r in rows)
    obj=score_loss(logits,heat,npos);box_loss=raw.sum()*0
    if indices:
        boxes=dense_boxes_v1(raw)
        pred=torch.stack([boxes[i,y,x] for i,y,x in indices]);gt=torch.stack(gt)
        # Same L1/GIoU coefficients as baseline; each target contributes total weight one.
        per_box=5*F.smooth_l1_loss(pred,gt,reduction='none').mean(-1)+(1-generalized_iou(pred,gt))
        box_loss=(per_box*weights).sum()/max(1,npos)
    return obj+box_loss,{'objectness':float(obj.detach()),'box':float(box_loss.detach())}

@torch.no_grad()
def decode(logits,raw,variant):
    scores,idx=logits.sigmoid().flatten(1).max(1)
    boxes=(baseline_boxes(raw) if variant=='baseline' else dense_boxes_v1(raw)).reshape(len(raw),-1,4)
    result=[]
    for i in range(len(raw)):
        # Clipping is an output operation only for V1; training uses un-clipped coordinates.
        box=(boxes[i,idx[i]].clamp(0,1)*440).cpu().tolist()
        result.append({'score':float(scores[i]),'xyxy':[float(v) for v in box],'selected_grid_index':int(idx[i])})
    return result
