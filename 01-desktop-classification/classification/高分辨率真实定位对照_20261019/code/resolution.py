"""Resolution adaptation; 224 path stays exactly the frozen reference.

wh tensors retain 224-reference pixel units at both input sizes. Actual-input
centres use stride4. At448, negative focal density is scaled by1/4 and local
peak radius doubles, keeping the original relative spatial definitions.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from common import ref,engine
from snapshots.losses import _gaussian_radius,_draw_gaussian,TargetCollisionError
from snapshots.model import _iou_one_many


class ResolutionDetector(engine.GeometryDetector):
    def forward(self,images):
        if images.ndim==4 and tuple(images.shape[1:])==(3,224,224):
            return super().forward(images)
        if images.ndim!=4 or tuple(images.shape[1:])!=(3,448,448) or len(images)<1:
            raise ValueError('Expected nonempty RGB[B,3,224,224] or [B,3,448,448]')
        if not images.is_floating_point() or not torch.isfinite(images).all() or images.detach().amin()<0 or images.detach().amax()>1:
            raise ValueError('Images must be finite floats in[0,1]')
        size=448
        with torch.no_grad(),torch.autocast(device_type=images.device.type,enabled=False):
            self.encoder.float().eval()
            normalized=(images.float()-self.imagenet_mean.float())/self.imagenet_std.float()
            tokens=self.encoder.forward_features(normalized)['x_norm_patchtokens']
            assert tokens.shape==(len(images),(size//14)**2,384)
            dense=tokens.transpose(1,2).reshape(len(images),384,size//14,size//14).contiguous()
        half=self.detail112(images);quarter=self.detail56(half);eighth=self.detail28(quarter)
        semantic=F.interpolate(self.dino_adapter(dense),size=eighth.shape[-2:],mode='bilinear',align_corners=False)
        decoded8=self.decode28(torch.cat((semantic,eighth),dim=1))
        decoded=self.decode56(torch.cat((F.interpolate(decoded8,size=quarter.shape[-2:],mode='bilinear',align_corners=False),quarter),dim=1))
        curve=self.curve_head(decoded)
        tangent=F.normalize(self.tangent_head(decoded),p=2,dim=1,eps=1e-6)
        p=curve.sigmoid()
        geometry=self.geometry_adapter(torch.cat((p,tangent*p),dim=1))
        detection=self.detection_fusion(torch.cat((decoded,geometry),dim=1))
        return dict(center_logits=self.center_head(detection),
                    wh=F.softplus(self.wh_head(detection))*4.,
                    offset=self.offset_head(detection).sigmoid(),curve_logits=curve,tangent=tangent,
                    reconstruction=self.reconstruction_head(decoded).sigmoid())


def detection_targets(boxes,size,device=None):
    if size==224:return ref.detection_targets(boxes,device=device)
    if size!=448 or len(boxes)<1:raise ValueError('Unsupported resolution/empty batch')
    n=len(boxes);g=size//4
    heat=torch.zeros(n,1,g,g,device=device,dtype=torch.float32)
    wh=torch.zeros(n,2,g,g,device=device,dtype=torch.float32)
    offset=torch.zeros_like(wh);valid=torch.zeros_like(heat);count=0
    for bi,items in enumerate(boxes):
        a=torch.as_tensor(items,dtype=torch.float32,device=device)
        if a.numel()==0:continue
        if a.ndim!=2 or a.shape[1]!=4 or not torch.isfinite(a).all() or (a<0).any() or (a>size).any() or not (a[:,2:]>a[:,:2]).all():
            raise ValueError('Invalid continuous input-coordinate boxes')
        occupied={}
        for gi,box in enumerate(a):
            widths=box[2:]-box[:2];center=(box[:2]+box[2:])/8.
            x,y=int(center[0].floor()),int(center[1].floor())
            if (x,y) in occupied:raise TargetCollisionError(f'Image{bi}: same-cell boxes{occupied[(x,y)]}/{gi} at{(x,y)}')
            occupied[(x,y)]=gi
            radius=_gaussian_radius(float(widths[1]/4),float(widths[0]/4))
            _draw_gaussian(heat[bi,0],x,y,radius)
            wh[bi,:,y,x]=widths*(224./size)
            offset[bi,:,y,x]=center-center.floor();valid[bi,0,y,x]=1.;count+=1
    return dict(center=heat,wh=wh,offset=offset,regression_valid=valid,object_count=count,collision_count=0)


def normalizers(batch,size):
    if size==224:return ref.loss_normalizers(batch,geometry_weight=0.)
    t=detection_targets(batch['boxes'],size)
    return dict(objects=float(t['object_count']),curve_foreground=0.,curve_background=0.,tangent_valid=0.)


def detection_loss(outputs,batch,size):
    if size==224:return ref.supervised_loss(outputs,batch,geometry_weight=0.)
    if size!=448:raise ValueError('Unsupported resolution')
    logits=outputs['center_logits'].float();n=len(logits);g=size//4
    for k,c in [('center_logits',1),('wh',2),('offset',2),('curve_logits',1),('tangent',2)]:
        if outputs[k].shape!=(n,c,g,g) or not torch.isfinite(outputs[k]).all():raise ValueError('Malformed/nonfinite '+k)
    t=detection_targets(batch['boxes'],size,device=logits.device)
    norm=batch.get('loss_normalizers',dict(objects=float(t['object_count'])))
    den=float(norm['objects'])
    if not math.isfinite(den) or den<t['object_count']:raise ValueError('Invalid full-batch object denominator')
    truth=t['center'];p=logits.sigmoid();positive=truth.eq(1.).float();negative=truth.lt(1.).float()
    pos=-F.logsigmoid(logits)*(1-p).square()*positive
    neg=-F.logsigmoid(-logits)*p.square()*(1-truth).pow(4)*negative
    density=(56./g)**2
    center_pos=pos.sum()/max(1.,den);center_neg=neg.sum()*density/max(1.,den)
    center=center_pos+center_neg
    wh=(F.l1_loss(outputs['wh'].float()/224.,t['wh']/224.,reduction='none')*t['regression_valid']).sum()/max(1.,den*2)
    offset=(F.smooth_l1_loss(outputs['offset'].float(),t['offset'],reduction='none')*t['regression_valid']).sum()/max(1.,den*2)
    # Preserve explicit zero geometry gradients in the real-only objective.
    curve=outputs['curve_logits'].float().sum()*0.;tangent=outputs['tangent'].float().sum()*0.
    loss=center+10.*wh+offset+0.*(curve+tangent)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite448 detection loss')
    return loss,dict(loss=float(loss.detach()),center=float(center.detach()),wh=float(wh.detach()),offset=float(offset.detach()),
        curve=0.,tangent=0.,object_count=t['object_count'],collision_count=0,curve_foreground_count=0,tangent_valid_count=0,
        center_positive=float(center_pos.detach()),center_negative=float(center_neg.detach()))


def backward_objective(model,optimizer,real,aux,device,size,real_microbatch=2,aux_microbatch=2):
    optimizer.zero_grad(set_to_none=True);model.train();den=normalizers(real,size);aggregate={}
    for start in range(0,len(real['image']),real_microbatch):
        piece={k:v[start:start+real_microbatch] for k,v in real.items()}
        piece['loss_normalizers']=den
        out=model(piece['image'].to(device));loss,measured=detection_loss(out,piece,size)
        loss.backward()
        for k,v in measured.items():aggregate[k]=aggregate.get(k,0.)+v
    aggregate['real_detection_loss']=aggregate['loss']
    aux_den=ref.geometry_normalizers(aux)
    for start in range(0,len(aux['image']),aux_microbatch):
        piece={k:v[start:start+aux_microbatch] for k,v in aux.items()}
        out=model(piece['image'].to(device));loss,measured=ref.geometry_loss(out,piece,aux_den)
        loss.backward();aggregate['loss']+=float(loss.detach())
        for k,v in measured.items():aggregate[k]=aggregate.get(k,0.)+v
    if any(p.grad is not None for p in model.encoder.parameters()):raise RuntimeError('Frozen encoder received gradient')
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):raise FloatingPointError('Nonfinite gradient')
    if not all(math.isfinite(float(v)) for v in aggregate.values()):raise FloatingPointError('Nonfinite metrics')
    return aggregate


def update(model,optimizer,real,aux,device,size=448,real_microbatch=2,aux_microbatch=2):
    if size==224:
        assert real_microbatch==2 and aux_microbatch==2
        return ref.update(model,optimizer,real,aux,device,weight=1.,aux_microbatch=2)
    metrics=backward_objective(model,optimizer,real,aux,device,size,real_microbatch,aux_microbatch)
    optimizer.step()
    return metrics


@torch.no_grad()
def decode(outputs,input_size,output_size=None,score_threshold=.3,nms_iou=.3,topk=10):
    if output_size is None:output_size=input_size
    if input_size==224:
        return engine.decode_detections(outputs,size=output_size,score_threshold=score_threshold,nms_iou=nms_iou,topk=topk)
    if input_size!=448 or not isinstance(output_size,int) or output_size<1:raise ValueError('Invalid decode sizes')
    if not 0<=score_threshold<=1 or not 0<=nms_iou<=1 or not isinstance(topk,int) or topk<1:raise ValueError('Invalid decode limits')
    logits,wh,offset=(outputs[k].detach().float() for k in ('center_logits','wh','offset'))
    n=len(logits);g=input_size//4
    if logits.shape!=(n,1,g,g) or wh.shape!=(n,2,g,g) or offset.shape!=wh.shape:raise ValueError('Invalid decode output shapes')
    if not all(torch.isfinite(x).all() for x in (logits,wh,offset)) or (wh<0).any() or (offset<0).any() or (offset>1).any():raise ValueError('Invalid decode values')
    probability=logits.sigmoid()
    # ±2cells at448 preserves the ±1cell relative radius of224.
    peaks=probability.eq(F.max_pool2d(probability,5,stride=1,padding=2))
    results=[]
    for bi in range(n):
        scores=probability[bi,0].flatten()
        active=(peaks[bi,0].flatten()&(scores>=score_threshold)).nonzero().flatten()
        ordered=active[torch.argsort(scores[active],descending=True,stable=True)[:topk]]
        yy,xx=torch.div(ordered,g,rounding_mode='floor'),ordered%g
        centers=(torch.stack((xx,yy),1).float()+offset[bi,:,yy,xx].T)*4.
        sizes=wh[bi,:,yy,xx].T*(input_size/224.)
        bb=torch.cat((centers-sizes/2,centers+sizes/2),1)*(output_size/input_size)
        bb=bb.clamp(0.,float(output_size));kept=[]
        for i in range(len(ordered)):
            if not (bb[i,2:]>bb[i,:2]).all():continue
            if kept and (_iou_one_many(bb[i],bb[kept])>nms_iou).any():continue
            kept.append(i)
        results.append([dict(x1=float(bb[i,0]),y1=float(bb[i,1]),x2=float(bb[i,2]),y2=float(bb[i,3]),score=float(scores[ordered[i]])) for i in kept])
    return results


def gt_region_scores(probability,boxes,width,height):
    p=np.asarray(probability,float);g=p.shape[0]
    if p.shape not in ((56,56),(112,112)) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid probability map')
    x=(np.arange(g)+.5)*width/g;y=(np.arange(g)+.5)*height/g;out=[]
    for x1,y1,x2,y2 in boxes:
        mask=((x>=x1)&(x<x2))[None,:]&((y>=y1)&(y<y2))[:,None]
        vals=p[mask];fallback=not bool(vals.size)
        if fallback:
            ix=min(g-1,int((x1+x2)/2*g/width));iy=min(g-1,int((y1+y2)/2*g/height));vals=p[iy:iy+1,ix:ix+1].ravel()
        out.append(dict(max_score=float(vals.max()),mean_score=float(vals.mean()),sampled_cells=int(vals.size),subcell_center_fallback=fallback))
    return out
