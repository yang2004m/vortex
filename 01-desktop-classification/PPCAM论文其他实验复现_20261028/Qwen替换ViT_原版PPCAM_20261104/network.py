"""Official Qwen features feed the original PPCAM coupling stack and S head.

Qwen replaces the raw-pixel feature front end. The original eight coupled blocks
are explicitly retained as a task readout, not claimed to have disappeared.
"""
import torch
from torch import nn
from stable_api import model as native_model

class FeatureEmbedding(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(2560);self.proj=nn.Linear(2560,512)
        self.num_patches=196;self.img_size=(448,448)
    def forward(self,f):
        assert f.shape[1:]==(2560,14,14)
        return self.proj(self.norm(f.flatten(2).transpose(1,2)))

class Model(nn.Module):
    def __init__(self,c):
        super().__init__();torch.manual_seed(c['seed']);self.ppcam=native_model()
        self.ppcam.patch_embed=FeatureEmbedding()
        self.ppcam.pos_embed=nn.Parameter(torch.zeros(1,197,512))
        nn.init.trunc_normal_(self.ppcam.pos_embed,std=.02)
        # Original 8 coupled blocks, normalization, 2-class 3x3 S head and GAP retained.
        assert len(self.ppcam.blocks)==8 and self.ppcam.head.in_channels==512 and self.ppcam.head.out_channels==2
    def forward(self,f):return self.ppcam(f)
    def maps(self,f):
        assert not self.training
        _,patch,layers=self.ppcam.forward_features(f)
        b,n,d=patch.shape;assert (n,d)==(196,512)
        s=self.ppcam.head(patch.reshape(b,14,14,512).permute(0,3,1,2).contiguous())
        # Preserve the native operation order, including floating-point reductions.
        attention=torch.stack(layers).mean(dim=2)
        p=attention.sum(0)[:,1:,1:].sum(1).reshape(b,1,14,14)
        return self.ppcam.avgpool(s).flatten(1),{'P':p[:,0],'S':s[:,1],'R':(p*s[:,1:2]).relu()[:,0]}
