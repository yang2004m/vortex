"""Qwen frozen-feature PPCAM; no language model and no train/eval map path discrepancy."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from vendor.models import LocalizationHead

def valid_grid(device):
    y,x=torch.meshgrid(torch.arange(14,device=device),torch.arange(14,device=device),indexing='ij')
    return ((x-6.5)**2+(y-6.5)**2<6.9**2).flatten()

class PPBlock(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(64);self.qkv=nn.Linear(64,192)
        self.proj=nn.Linear(64,64);self.cnorm=nn.LayerNorm(64);self.cqkv=nn.Linear(64,192)
        self.cproj=nn.Linear(64,64);self.fnorm=nn.LayerNorm(64)
        self.ff=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
    def forward(self,x,valid):
        b,n,d=x.shape;allvalid=torch.cat([torch.ones(1,device=x.device,dtype=torch.bool),valid])
        q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,4,16).permute(2,0,3,1,4)
        att=(q@k.transpose(-2,-1))/4;att=att.masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
        x=x+self.proj((att@v).transpose(1,2).reshape(b,n,d))
        patches=x[:,1:];cq,ck,cv=self.cqkv(self.cnorm(patches)).reshape(b,n-1,3,4,16).permute(2,0,3,1,4)
        mask=valid[None,None,:,None].to(cq.dtype)
        channel=((cq*mask).transpose(-2,-1)@(ck*mask))/valid.sum().sqrt()
        channel=channel.softmax(-1)
        patches=patches+self.cproj((cv@channel.transpose(-2,-1)).transpose(1,2).reshape(b,n-1,d))
        x=torch.cat([x[:,:1],patches],dim=1);x=x+self.ff(self.fnorm(x))
        qp=q@channel;kp=k@channel
        psa=(qp@kp.transpose(-2,-1))/4
        psa=psa.masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
        return x,psa[:,:,0,1:].mean(1)

class Model(nn.Module):
    def __init__(self,arm,epsilon=.2,seed=27):
        super().__init__();self.arm=arm;self.epsilon=0. if arm=='H' else epsilon
        self.geom=LocalizationHead(2560,seed)
        torch.manual_seed(seed+200)
        self.cls=nn.Parameter(torch.zeros(1,1,64));nn.init.normal_(self.cls,std=.02)
        y,x=torch.meshgrid(torch.linspace(-1,1,14),torch.linspace(-1,1,14),indexing='ij')
        base=torch.stack([x,y,torch.sin(math.pi*x),torch.sin(math.pi*y)],dim=0)
        self.register_buffer('position',base.repeat(16,1,1).flatten(1).T[None]*.02)
        if arm=='B':self.baseline=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GELU())
        else:self.blocks=nn.ModuleList([PPBlock(),PPBlock()])
        self.pattern=nn.Conv2d(64,1,1);self.semantic=nn.Conv2d(64,2,3,padding=1)
        self.eta_logit=nn.Parameter(torch.tensor(math.log(.1/.9)))
    def forward(self,f,valid_override=None):
        h=self.geom.shared(self.geom.adapter(F.normalize(f.float(),p=2,dim=1)*math.sqrt(f.shape[1])))
        obj=self.geom.objectness(h);box=self.geom.box(h);valid=valid_grid(f.device) if valid_override is None else valid_override
        if self.arm=='B':hp=h+self.baseline(h);a=torch.ones((len(f),196),device=f.device)/valid.sum()
        else:
            t=h.flatten(2).transpose(1,2)+self.position;t=torch.cat([self.cls.expand(len(f),-1,-1),t],dim=1);aa=[]
            for block in self.blocks:t,at=block(t,valid);aa.append(at)
            hp=t[:,1:].transpose(1,2).reshape(-1,64,14,14);a=torch.stack(aa).mean(0)
        p=self.pattern(hp).flatten(1)
        if self.arm!='B':p=p+self.eta_logit.sigmoid()*torch.log((a*valid.sum()).clamp_min(1e-8))
        m=self.semantic(hp);d=m[:,1]-m[:,0]
        logp=F.logsigmoid(p);s=d.flatten(1).sigmoid()
        # B has an uncoupled foreground map, matching shape supervision and image readout.
        logr=logp if self.arm=='B' else logp+torch.log(self.epsilon+(1-self.epsilon)*s+1e-8)
        # Stable logit of product without clipping positive/negative gradients.
        rlogit=logr-torch.log((-torch.expm1(logr)).clamp_min(1e-12))
        score=torch.logsumexp(rlogit[:,valid],dim=1)-math.log(int(valid.sum()))
        return {'p_logits':p.reshape(-1,1,14,14),'P':p.sigmoid().reshape(-1,1,14,14),
            'R':logr.exp().reshape(-1,1,14,14),'S':s.reshape(-1,1,14,14),
            'attention':a.reshape(-1,1,14,14),'class_score':score,'semantic_logits':m[:,:,valid.reshape(14,14)].mean(-1),
            'semantic_map':m,'objectness':obj,'boxes':box,'eta':self.eta_logit.sigmoid()}
