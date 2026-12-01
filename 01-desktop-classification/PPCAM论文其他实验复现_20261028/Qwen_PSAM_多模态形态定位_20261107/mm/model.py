import math,torch
from torch import nn
from torch.nn import functional as F
from vendor.b11_model import Model as B11,source_loss as b11_source_loss,real_loss,valid_grid,boxes

class MorphologyModel(nn.Module):
    def __init__(self,c,prototypes,target_groups,seed=26):
        super().__init__();self.cfg=dict(c);self.base=B11(c,seed);self.mode=c['mode']
        assert prototypes.ndim==2 and len(target_groups)==len(prototypes)
        self.register_buffer('prototype_groups',torch.as_tensor(target_groups,dtype=torch.bool))
        assert self.prototype_groups.any() and (~self.prototype_groups).any()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+20261107)
            bank=prototypes.detach().float().clone()
            if self.mode=='random':bank=F.normalize(torch.randn_like(bank),dim=-1)
            self.register_buffer('prototype_vectors',bank)
            if self.mode!='baseline':
                d=c['align_dim'];ch=c['channels'];self.align_norm=nn.LayerNorm(ch);self.visual_projection=nn.Linear(ch,d,bias=False)
                if self.mode=='visual':self.visual_classifier=nn.Sequential(nn.Linear(d,bank.shape[1],bias=False),nn.GELU(),nn.Linear(bank.shape[1],len(bank)))
                else:self.text_projection=nn.Linear(bank.shape[1],d,bias=False)
                if c['fusion']:
                    self.residual_norm=nn.LayerNorm(ch);self.residual_down=nn.Conv2d(ch,c['rank'],1);self.residual_up=nn.Conv2d(c['rank'],ch,1)
                    self.beta_raw=nn.Parameter(torch.zeros(()))
                    # Deliberately nonzero up projection: beta is the sole zero-initialized gate.
                    nn.init.normal_(self.residual_up.weight,std=.01);nn.init.zeros_(self.residual_up.bias)

    def _features(self,f):
        b=self.base;c=self.cfg;valid=valid_grid(f.device)
        z=b.down(b.input_norm(f.permute(0,2,3,1)).permute(0,3,1,2));t=z.flatten(2).transpose(1,2)+b.position
        t=torch.cat([b.cls.expand(len(f),-1,-1),t],1);aa=[]
        for block in b.blocks:t,a=block(t,valid);aa.append(a)
        delta=b.gamma*b.up(t[:,1:].transpose(1,2).reshape_as(z));g=f+delta;a=torch.stack(aa).mean(0);h=b.local(g)
        p=b.pattern(h).flatten(1)+b.eta_logit.sigmoid()*torch.log((a*valid.sum()).clamp_min(1e-8))
        return g,h,p,delta,valid

    def alignment(self,g):
        tokens=g.flatten(2).transpose(1,2);v=F.normalize(self.visual_projection(self.align_norm(tokens)).float(),dim=-1)
        if self.mode=='visual':
            q=self.visual_classifier(v);global_q=self.visual_classifier(v[:,valid_grid(g.device)].mean(1))
        else:
            text=F.normalize(self.text_projection(self.prototype_vectors).float(),dim=-1)
            q=(v@text.T)/self.cfg['temperature']
            pooled=F.normalize(v[:,valid_grid(g.device)].mean(1),dim=-1);global_q=(pooled@text.T)/self.cfg['temperature']
        target=q[:,:,self.prototype_groups];negative=q[:,:,~self.prototype_groups]
        margin=torch.logsumexp(target,-1)-math.log(target.shape[-1])-torch.logsumexp(negative,-1)+math.log(negative.shape[-1])
        return q,global_q,margin.reshape(-1,1,14,14)

    def forward(self,f):
        if self.mode=='baseline':return self.base(f)
        b=self.base;g,h,p,delta,valid=self._features(f);q,global_q,margin=self.alignment(g)
        correction=torch.zeros_like(g);beta=g.new_zeros(())
        if self.cfg['fusion']:
            beta=self.cfg['beta_max']*self.beta_raw.tanh()
            correction=beta*margin.tanh()*self.residual_up(F.gelu(self.residual_down(self.residual_norm(g.permute(0,2,3,1)).permute(0,3,1,2))))
            hm=b.local(g+correction)
        else:hm=h
        obj=b.objectness(hm)
        return dict(objectness=obj,boxes=b.box(hm),P_logits=p.reshape(-1,14,14),P=p.sigmoid().reshape(-1,14,14),
            class_score=b.classifier(g.flatten(2)[:,:,valid].mean(-1))[:,0],presence_score=torch.logsumexp(obj.flatten(1)[:,valid],1)-math.log(int(valid.sum())),
            delta_ratio=delta.flatten(1).norm(dim=1)/(f.flatten(1).norm(dim=1)+1e-8),attribute_logits=q,global_attribute_logits=global_q,
            morphology_logits=margin[:,0],beta=beta,correction_ratio=correction.flatten(1).norm(dim=1)/(g.flatten(1).norm(dim=1)+1e-8))

def masked_attribute_loss(logits,attributes,roi,global_logits=None):
    if global_logits is None:
        weights=roi.flatten(1).float();pooled=(logits*weights[:,:,None]).sum(1)/weights.sum(1).clamp_min(1)[:,None]
        known=(attributes>=0)&weights.any(1)[:,None]
    else:pooled=global_logits;known=attributes>=0
    raw=F.binary_cross_entropy_with_logits(pooled.float(),attributes.clamp_min(0).float(),reduction='none')
    return (raw*known).sum()/known.sum().clamp_min(1)

def balanced_ground_loss(logits,target):
    pos=target==1;neg=target==0;raw=F.binary_cross_entropy_with_logits(logits.float(),target.clamp_min(0).float(),reduction='none')
    pc=pos.sum((1,2));nc=neg.sum((1,2));pl=(raw*pos).sum((1,2))/pc.clamp_min(1);nl=(raw*neg).sum((1,2))/nc.clamp_min(1)
    terms=torch.where((pc>0)&(nc>0),.5*(pl+nl),pl+nl);known=(pc+nc)>0
    return (terms*known).sum()/known.sum().clamp_min(1)

def source_loss(o,t,c):
    # The frozen vendor loss sees exactly its original target fields.
    original={k:t[k] for k in ['labels','boxes','positive','mask_curve','mask_box']}
    loss,parts=b11_source_loss(o,original,c)
    if c['mode']=='baseline':return loss,parts
    attr=masked_attribute_loss(o['attribute_logits'],t['attributes'],t['attribute_roi'],o['global_attribute_logits'] if c['attribute']=='global' else None)
    ground=balanced_ground_loss(o['morphology_logits'],t['ground_target']) if c['ground'] else loss*0
    loss=loss+c['attr_weight']*attr+c['ground_weight']*ground
    return loss,{**parts,'attribute':attr,'grounding':ground}
