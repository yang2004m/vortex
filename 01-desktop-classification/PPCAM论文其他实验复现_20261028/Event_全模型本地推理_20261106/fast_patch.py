"""Exact non-overlapping patch Conv3D as a matrix multiply; same parameters."""
import types
import torch
from torch.nn import functional as F

def patch_linear(self,hidden_states):
    # Original Qwen first reshapes each processor row to C x T x H x W,
    # then applies one Conv3D kernel spanning this entire non-overlapping patch.
    # With one output location per patch this is the same linear dot product.
    conv=self.proj;assert conv.groups==1 and conv.padding==(0,0,0) and conv.dilation==(1,1,1)
    assert tuple(conv.kernel_size)==(self.temporal_patch_size,self.patch_size,self.patch_size)
    x=hidden_states.reshape(-1,conv.weight[0].numel()).to(dtype=conv.weight.dtype)
    return F.linear(x,conv.weight.reshape(self.embed_dim,-1),conv.bias)

def install(vision):
    vision.patch_embed.forward=types.MethodType(patch_linear,vision.patch_embed)

def cpu_contract():
    from types import SimpleNamespace
    torch.manual_seed(9031)
    conv=torch.nn.Conv3d(3,32,kernel_size=(2,14,14),stride=(2,14,14),bias=True)
    x=torch.randn(5,3,2,14,14)
    mock=SimpleNamespace(proj=conv,temporal_patch_size=2,patch_size=14,embed_dim=32)
    with torch.no_grad():
        a=conv(x).reshape(5,32);b=patch_linear(mock,x.reshape(5,-1))
        torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-5)
    return dict(status='PASS',maximum_absolute_difference=float((a-b).abs().max()),test='non-overlapping Conv3D vs identical linear dot product including bias')

if __name__=='__main__':print(cpu_contract())
