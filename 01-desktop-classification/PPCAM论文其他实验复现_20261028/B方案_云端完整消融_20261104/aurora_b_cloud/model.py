import math,torch
from torch import nn
from reference.network_original import Model as OriginalModel,PPBlock,valid_grid

class AblatedPPBlock(PPBlock):
    def __init__(self,d,heads,spatial=True,channel=True):
        super().__init__(d,heads);self.spatial=spatial;self.channel=channel
        if not spatial:
            for mod in [self.norm,self.qkv,self.proj]:mod.requires_grad_(False)
        if not channel:
            for mod in [self.cnorm,self.cqkv,self.cproj]:mod.requires_grad_(False)
    def forward(self,t,valid):
        if self.spatial and self.channel:return super().forward(t,valid)
        b,n,d=t.shape;h=self.heads;dh=self.dh;allvalid=torch.cat([torch.ones(1,device=t.device,dtype=torch.bool),valid])
        if self.spatial:
            q,k,v=self.qkv(self.norm(t)).reshape(b,n,3,h,dh).permute(2,0,3,1,4)
            a=((q@k.transpose(-2,-1))/math.sqrt(dh)).masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
            t=t+self.proj((a@v).transpose(1,2).reshape(b,n,d))
        patch=t[:,1:]
        if self.channel:
            cq,ck,cv=self.cqkv(self.cnorm(patch)).reshape(b,n-1,3,h,dh).permute(2,0,3,1,4)
            mask=valid[None,None,:,None].to(cq.dtype)
            ch=(((cq*mask).transpose(-2,-1)@(ck*mask))/valid.sum().sqrt()).softmax(-1)
            patch=patch+self.cproj((cv@ch.transpose(-2,-1)).transpose(1,2).reshape(b,n-1,d))
        t=torch.cat([t[:,:1],patch],1);t=t+self.ff(self.fnorm(t))
        if self.spatial:
            if not self.channel:ch=torch.eye(dh,device=t.device,dtype=t.dtype)[None,None]
            a=(((q@ch)@(k@ch).transpose(-2,-1))/math.sqrt(dh)).masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
            a=a[:,:,0,1:].mean(1)
        else:a=torch.ones((b,n-1),device=t.device)/valid.sum()
        return t,a

class MLPBlock(nn.Module):
    def __init__(self,d):
        super().__init__();self.norm=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,6*d),nn.GELU(),nn.Linear(6*d,d))
    def forward(self,t,valid):return t+self.ff(self.norm(t)),torch.ones((len(t),196),device=t.device)/valid.sum()

class Model(OriginalModel):
    def __init__(self,c,seed=26):
        self.cfg=dict(c);arch=c['arch'];cfg={**c,'init_seed':seed+1}
        super().__init__('direct' if arch=='direct' else 'residual_psam',cfg)
        if arch=='mlp':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+1101);self.blocks=nn.ModuleList([MLPBlock(c['rank']) for _ in range(c['blocks'])])
        elif arch!='direct' and (not c['spatial'] or not c['channel']):
            original=list(self.blocks)
            fresh=nn.ModuleList([AblatedPPBlock(c['rank'],c['heads'],c['spatial'],c['channel']) for _ in original])
            for a,b in zip(original,fresh):b.load_state_dict(a.state_dict(),strict=True)
            self.blocks=fresh
        if not c['local']:self.local.requires_grad_(False)
        if c['mask_weight']==0:
            self.pattern.requires_grad_(False);self.eta_logit.requires_grad_(False)
        if not c['attention_prior'] or arch in ['direct','mlp'] or not c['spatial']:self.eta_logit.requires_grad_(False)
        if c['source_class_weight']==0 and c['real_class_weight']==0:self.classifier.requires_grad_(False)
        if c['box_weight']==0:self.box.requires_grad_(False)
    def forward(self,f):
        c=self.cfg;valid=valid_grid(f.device);delta=torch.zeros_like(f)
        if self.arm=='residual_psam':
            z=self.down(self.input_norm(f.permute(0,2,3,1)).permute(0,3,1,2))
            t=z.flatten(2).transpose(1,2)+self.position;t=torch.cat([self.cls.expand(len(f),-1,-1),t],1);aa=[]
            for block in self.blocks:t,a=block(t,valid);aa.append(a)
            delta=self.gamma*self.up(t[:,1:].transpose(1,2).reshape_as(z));a=torch.stack(aa).mean(0)
        else:a=torch.ones((len(f),196),device=f.device)/valid.sum()
        g=(f if c['full_bypass'] else torch.zeros_like(f))+delta;h=self.local(g) if c['local'] else g
        obj=self.objectness(h);box=self.box(h);p=self.pattern(h).flatten(1)
        if c['attention_prior']:p=p+self.eta_logit.sigmoid()*torch.log((a*valid.sum()).clamp_min(1e-8))
        presence=torch.logsumexp(obj.flatten(1)[:,valid],1)-math.log(int(valid.sum()))
        return {'objectness':obj,'boxes':box,'P_logits':p.reshape(-1,14,14),'P':p.sigmoid().reshape(-1,14,14),
                'class_score':self.classifier(g.flatten(2)[:,:,valid].mean(-1))[:,0],'presence_score':presence,
                'delta_ratio':delta.flatten(1).norm(dim=1)/(f.flatten(1).norm(dim=1)+1e-8)}

def boxes(raw,c):
    yy,xx=torch.meshgrid(torch.arange(14,device=raw.device),torch.arange(14,device=raw.device),indexing='ij')
    off=raw[:,:2];off=.5*off.tanh() if c['bounded_offsets'] else off
    cx=(xx+.5+off[:,0])/14;cy=(yy+.5+off[:,1])/14;wh=raw[:,2:].sigmoid()
    return torch.stack([cx-wh[:,0]/2,cy-wh[:,1]/2,cx+wh[:,0]/2,cy+wh[:,1]/2],-1)

def giou(p,g):
    lo=torch.maximum(p[...,:2],g[...,:2]);hi=torch.minimum(p[...,2:],g[...,2:])
    inter=(hi-lo).clamp_min(0).prod(-1);pa=(p[...,2:]-p[...,:2]).clamp_min(0).prod(-1);ga=(g[...,2:]-g[...,:2]).clamp_min(0).prod(-1)
    union=pa+ga-inter;enc=(torch.maximum(p[...,2:],g[...,2:])-torch.minimum(p[...,:2],g[...,:2])).prod(-1)
    return inter/union.clamp_min(1e-7)-(enc-union)/enc.clamp_min(1e-7)

def source_loss(o,t,c):
    logits=o['objectness'][:,0];dev=logits.device;valid=valid_grid(dev).reshape(14,14)
    gt=t['boxes'];positive=t['positive'];n=positive.sum().clamp_min(1)
    centers=((gt[:,:2]+gt[:,2:])*.5*14).long().clamp(0,13);ix,iy=centers[:,0],centers[:,1]
    yy,xx=torch.meshgrid(torch.arange(14,device=dev),torch.arange(14,device=dev),indexing='ij')
    heat=torch.exp(-((xx-ix[:,None,None])**2+(yy-iy[:,None,None])**2)/2)*positive[:,None,None]
    if c['objectness_loss']=='focal':
        p=logits.sigmoid();pos=heat.eq(1)
        raw=-(1-p).square()*torch.nn.functional.logsigmoid(logits)*pos-p.square()*torch.nn.functional.logsigmoid(-logits)*(1-heat).pow(4)*(~pos)
    else:raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,heat,reduction='none')
    obj=(raw*valid).sum()/n
    radius=c['regression_radius'];offset=torch.tensor([(dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)],device=dev)
    ys=iy[:,None]+offset[:,0];xs=ix[:,None]+offset[:,1];keep=(ys>=0)&(ys<14)&(xs>=0)&(xs<14)&positive[:,None]
    w=torch.exp(-offset.square().sum(1)/2)[None]*keep;w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
    b=boxes(o['boxes'],c);pred=b[torch.arange(len(gt),device=dev)[:,None],ys.clamp(0,13),xs.clamp(0,13)]
    gg=gt[:,None].expand_as(pred)
    l1=torch.nn.functional.smooth_l1_loss(pred,gg,reduction='none').mean(-1)
    reg=((5*l1+c['giou_weight']*(1-giou(pred,gg)))*w).sum()/n
    cl=torch.nn.functional.binary_cross_entropy_with_logits(o['class_score'],t['labels'].float())
    target=t['mask_box' if c['mask_target']=='box' else 'mask_curve'];pos=target==1;neg=target==0
    raw=torch.nn.functional.binary_cross_entropy_with_logits(o['P_logits'],target.clamp_min(0),reduction='none')
    pc=pos.sum((1,2));nc=neg.sum((1,2));pl=(raw*pos).sum((1,2))/pc.clamp_min(1);nl=(raw*neg).sum((1,2))/nc.clamp_min(1)
    pat=torch.where(pc>0,.5*(pl+nl),nl).mean()
    loss=c['objectness_weight']*obj+c['box_weight']*reg+c['source_class_weight']*cl+c['mask_weight']*pat
    return loss,dict(objectness=obj,box=reg,image_class=cl,pattern=pat)

def real_loss(o,t,c):
    assert set(t)=={'labels'},'Real training whitelist must contain no localization targets'
    y=t['labels'].float();cl=torch.nn.functional.binary_cross_entropy_with_logits(o['class_score'],y)
    pr=torch.nn.functional.binary_cross_entropy_with_logits(o['presence_score'],y)
    return c['real_class_weight']*cl+c['presence_weight']*pr,dict(real_image_class=cl,real_presence=pr)
