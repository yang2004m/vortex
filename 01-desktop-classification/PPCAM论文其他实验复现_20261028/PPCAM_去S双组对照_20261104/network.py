"""Native PPCAM backbone with full feature bypass and a lightweight P correction.

No class-specific dense S map and no P*S output. The classifier is global only.
The P prior uses the same coupled patch-to-patch incoming attention as code_stable.
P is detached to avoid an additional quadratic attention backward graph; backbone
weights still receive gradients through the complete feature path.
"""
import torch
from torch import nn
from stable_api import model as native_model

def valid_grid(device):
    y,x=torch.meshgrid(torch.arange(20,device=device),torch.arange(20,device=device),indexing='ij')
    return ((x-9.5)**2+(y-9.5)**2<9.8**2).flatten()

@torch.no_grad()
def incoming_pattern(q,k,channel,scale,chunk=64):
    # Explicit FP32 prevents AMP overflow while constructing a detached prior.
    with torch.autocast(device_type=q.device.type,enabled=False):
        q2=q.detach().float()@channel.detach().float();k2=k.detach().float()@channel.detach().float()
        # All 401 keys stay in softmax, including CLS, exactly as the native map.
        total=torch.zeros(q.shape[0],q.shape[1],k.shape[-2],device=q.device,dtype=torch.float32)
        for start in range(1,q.shape[-2],chunk):
            logits=(q2[:,:,start:start+chunk]@k2.transpose(-2,-1))*scale
            total+=logits.softmax(-1).sum(-2)
    return total.mean(1)[:,1:]/(q.shape[-2]-1)

class Model(nn.Module):
    def __init__(self,c):
        super().__init__();torch.manual_seed(c['seed']);base=native_model()
        self.patch_embed=base.patch_embed;self.cls_token=base.cls_token;self.pos_embed=base.pos_embed
        self.pos_drop=base.pos_drop;self.blocks=base.blocks;self.norm=base.norm
        # Original dense class convolution is deliberately not registered here.
        self.correction=nn.Sequential(nn.Conv2d(512,512,3,padding=1,groups=512),nn.GroupNorm(16,512),nn.Tanh())
        self.gamma=nn.Parameter(torch.tensor(.1));self.objectness=nn.Conv2d(512,1,1)
        self.classifier=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,1))
        nn.init.constant_(self.objectness.bias,-2.2)
        self.box=nn.Conv2d(512,4,1) if c.get('box_regression',False) else None
        if self.box is not None:
            nn.init.zeros_(self.box.weight);nn.init.zeros_(self.box.bias)
            with torch.no_grad():self.box.bias[2:]=-1.4
        self._qk={};self._priors=[];self._handles=[]
        for i,block in enumerate(self.blocks):
            def capture_qk(module,inputs,output,idx=i):self._qk[idx]=(output[2].detach(),output[3].detach(),output[4])
            def capture_channel(module,inputs,output,idx=i):
                q,k,s=self._qk.pop(idx)
                self._priors.append(incoming_pattern(q,k,output[1],s))
            self._handles.extend([block.attn.register_forward_hook(capture_qk),block.attn_chan.register_forward_hook(capture_channel)])

    def features(self,x):
        self._qk.clear();self._priors.clear();b=len(x)
        x=self.patch_embed(x);x=torch.cat([self.cls_token.expand(b,-1,-1),x],1)
        x=self.pos_drop(x+self.pos_embed)
        try:
            for block in self.blocks:
                out=block(x);x=out[0] if isinstance(out,tuple) else out
            x=self.norm(x);assert len(self._priors)==len(self.blocks)
            p=torch.stack(self._priors).mean(0).reshape(b,1,20,20)
            f=x[:,1:].transpose(1,2).reshape(b,512,20,20)
            return f,p
        finally:self._qk.clear();self._priors.clear()

    def forward(self,x):
        f,p=self.features(x);relative=p/p.mean((2,3),keepdim=True).clamp_min(1e-8)
        # Bounded soft correction leaves the entire original feature tensor available.
        g=f+self.gamma.tanh()*self.correction(f)*relative.clamp(0,2)
        obj=self.objectness(g);valid=valid_grid(x.device)
        presence=torch.logsumexp(obj.flatten(1)[:,valid],1)-torch.log(valid.sum().float())
        return {'objectness':obj,'P':p[:,0],
                'boxes':self.box(g) if self.box is not None else None,
                'class_score':self.classifier(g.flatten(2)[:,:,valid].mean(-1))[:,0],
                'presence_score':presence}
