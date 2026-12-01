"""Full-width feature bypass; low-rank structure residual; no S or P*S gate."""
import math,torch
from torch import nn
from torch.nn import functional as F
def valid_grid(device):
    y,x=torch.meshgrid(torch.arange(14,device=device),torch.arange(14,device=device),indexing='ij')
    return ((x-6.5)**2+(y-6.5)**2<6.9**2).flatten()
class PPBlock(nn.Module):
    def __init__(self,d=128,heads=4):
        super().__init__();assert d%heads==0;self.heads=heads;self.dh=d//heads
        self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.cnorm=nn.LayerNorm(d);self.cqkv=nn.Linear(d,3*d);self.cproj=nn.Linear(d,d);self.fnorm=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,t,valid):
        b,n,d=t.shape;h=self.heads;dh=self.dh;allvalid=torch.cat([torch.ones(1,device=t.device,dtype=torch.bool),valid])
        q,k,v=self.qkv(self.norm(t)).reshape(b,n,3,h,dh).permute(2,0,3,1,4)
        a=(q@k.transpose(-2,-1))/math.sqrt(dh);a=a.masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
        t=t+self.proj((a@v).transpose(1,2).reshape(b,n,d));patch=t[:,1:]
        cq,ck,cv=self.cqkv(self.cnorm(patch)).reshape(b,n-1,3,h,dh).permute(2,0,3,1,4)
        mask=valid[None,None,:,None].to(cq.dtype);ch=(((cq*mask).transpose(-2,-1)@(ck*mask))/valid.sum().sqrt()).softmax(-1)
        patch=patch+self.cproj((cv@ch.transpose(-2,-1)).transpose(1,2).reshape(b,n-1,d))
        t=torch.cat([t[:,:1],patch],dim=1);t=t+self.ff(self.fnorm(t))
        a=((q@ch)@(k@ch).transpose(-2,-1))/math.sqrt(dh);a=a.masked_fill(~allvalid[None,None,None,:],-1e4).softmax(-1)
        return t,a[:,:,0,1:].mean(1)
class Model(nn.Module):
    def __init__(self,arm,c):
        super().__init__();assert arm in ['direct','residual_psam'];self.arm=arm;d=c['channels'];r=c['rank'];torch.manual_seed(c['init_seed'])
        # Same full-width prediction heads in both arms; no shared C->64 neck.
        self.local=nn.Sequential(nn.Conv2d(d,d,3,padding=1,groups=d),nn.GroupNorm(32,d),nn.GELU())
        self.objectness=nn.Conv2d(d,1,1);self.box=nn.Conv2d(d,4,1);self.pattern=nn.Conv2d(d,1,1)
        self.classifier=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1));self.eta_logit=nn.Parameter(torch.tensor(math.log(.1/.9)))
        nn.init.constant_(self.objectness.bias,-2.2);nn.init.zeros_(self.box.weight);nn.init.zeros_(self.box.bias)
        with torch.no_grad():self.box.bias[2:]=-1.4
        if arm=='residual_psam':
            torch.manual_seed(c['init_seed']+100);self.input_norm=nn.LayerNorm(d);self.down=nn.Conv2d(d,r,1);self.up=nn.Conv2d(r,d,1)
            nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias);self.gamma=nn.Parameter(torch.ones(()))
            self.cls=nn.Parameter(torch.zeros(1,1,r));nn.init.normal_(self.cls,std=.02)
            self.blocks=nn.ModuleList([PPBlock(r,c['heads']) for _ in range(c['blocks'])])
            y,x=torch.meshgrid(torch.linspace(-1,1,14),torch.linspace(-1,1,14),indexing='ij')
            self.register_buffer('position',torch.stack([x,y,torch.sin(math.pi*x),torch.sin(math.pi*y)]).repeat(r//4,1,1).flatten(1).T[None]*.02)
    def forward(self,f):
        valid=valid_grid(f.device);delta=torch.zeros_like(f)
        if self.arm=='residual_psam':
            z=self.input_norm(f.permute(0,2,3,1)).permute(0,3,1,2);z=self.down(z);t=z.flatten(2).transpose(1,2)+self.position
            t=torch.cat([self.cls.expand(len(f),-1,-1),t],dim=1);aa=[]
            for block in self.blocks:t,a=block(t,valid);aa.append(a)
            delta=self.gamma*self.up(t[:,1:].transpose(1,2).reshape_as(z));g=f+delta;a=torch.stack(aa).mean(0)
        else:g=f;a=torch.ones((len(f),196),device=f.device)/valid.sum()
        h=self.local(g);obj=self.objectness(h);box=self.box(h);p=self.pattern(h).flatten(1)+self.eta_logit.sigmoid()*torch.log((a*valid.sum()).clamp_min(1e-8))
        presence=torch.logsumexp(obj.flatten(1)[:,valid],1)-math.log(int(valid.sum()))
        return {'objectness':obj,'boxes':box,'P_logits':p.reshape(-1,14,14),'P':p.sigmoid().reshape(-1,14,14),
            'class_score':self.classifier(g.flatten(2)[:,:,valid].mean(-1))[:,0],'presence_score':presence,
            'delta_ratio':delta.flatten(1).norm(dim=1)/(f.flatten(1).norm(dim=1)+1e-8)}
