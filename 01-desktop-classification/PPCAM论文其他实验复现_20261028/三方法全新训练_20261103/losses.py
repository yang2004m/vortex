import torch
from torch.nn import functional as F
from network import valid_grid
from geometry import targets,dense_boxes_v1
from vendor.models import generalized_iou
from spatial import balanced_spatial_loss
def source_loss(o,rows,tc,c):
    dev=o['objectness'].device;v=valid_grid(dev).reshape(1,1,14,14);heat,ix,gt,w,_=targets(rows,14,14,dev,c['neighbor_radius'],c['neighbor_sigma'])
    logits=o['objectness'];p=logits.sigmoid();positive=heat.eq(1);n=sum(bool(r['boxes']) for r in rows)
    obj=(-(1-p).square()*F.logsigmoid(logits)*positive-p.square()*F.logsigmoid(-logits)*(1-heat).pow(4)*(~positive))
    obj=(obj*v).sum()/max(1,n);reg=o['boxes'].sum()*0
    if ix:
        b=dense_boxes_v1(o['boxes']);pred=torch.stack([b[i,y,x] for i,y,x in ix]);gt=torch.stack(gt)
        reg=((5*F.smooth_l1_loss(pred,gt,reduction='none').mean(-1)+1-generalized_iou(pred,gt))*w).sum()/max(1,n)
    labels=torch.tensor([r['label'] for r in rows],device=dev,dtype=torch.float32);cl=F.binary_cross_entropy_with_logits(o['class_score'],labels)
    pat=balanced_spatial_loss(o['P_logits'],tc(rows,dev))[0]
    total=obj+reg+c['source_class_weight']*cl+c['pattern_weight']*pat
    return total,{'objectness':float(obj.detach()),'box':float(reg.detach()),'image_class':float(cl.detach()),'pattern':float(pat.detach())}
def real_loss(o,rows,c):
    assert all('boxes' not in r for r in rows),'Real boxes cannot enter adaptation'
    y=torch.tensor([r['label'] for r in rows],device=o['objectness'].device,dtype=torch.float32)
    cl=F.binary_cross_entropy_with_logits(o['class_score'],y);mil=F.binary_cross_entropy_with_logits(o['presence_score'],y)
    return cl+c['real_presence_weight']*mil,{'real_image_class':float(cl.detach()),'real_presence':float(mil.detach())}
