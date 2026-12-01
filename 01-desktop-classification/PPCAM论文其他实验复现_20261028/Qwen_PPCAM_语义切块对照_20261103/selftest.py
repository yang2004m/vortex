import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
import numpy as np
from common import ROOT,PRIOR,read,write,sha,binding,utc
from network import Model
from semantic import loss,freeze_semantic_only,region_logits
from vendor.network_original import Model as OriginalModel
def test():
    torch.set_num_threads(2);m=Model('H');cp=torch.load(PRIOR/'H/real_best.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['model'],strict=True)
    freeze_semantic_only(m);before={k:v.detach().clone() for k,v in m.state_dict().items() if not k.startswith('semantic.')}
    f=torch.randn(4,2560,14,14);rows=[{'label':i%2,'window_xyxy':[110,110,330,330]} for i in range(4)]
    for aligned in [False,True]:
        m.zero_grad(set_to_none=True);v,parts=loss(m,f,f,rows,torch.ones(2),aligned);assert torch.isfinite(v);v.backward()
        assert m.semantic.weight.grad.abs().sum()>0
        assert all(p.grad is None for n,p in m.named_parameters() if not n.startswith('semantic.'))
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==1154
    m.eval();a=m(f)['P'];b=m(f,valid_override=torch.ones(196,dtype=torch.bool))['P'];assert a.shape==b.shape
    original=OriginalModel('H');original.load_state_dict(cp['model'],strict=True);original.eval()
    with torch.no_grad():
        old=original(f);new=m(f)
        for k in ['P','S','R','class_score','semantic_logits']:assert torch.equal(old[k],new[k]),k
    manifest=read(read(ROOT/'data/current.json')['path']+'/manifest.json');rs=manifest['rows']
    assert len({r['id'] for r in rs})==len(rs)
    source=read(ROOT.parent/'Qwen_PPCAM_合成预训练_20261102/data/reuse_01/synthetic.json')['rows'];byid={r['id']:r for r in source}
    for r in rs:
        assert r['split']==byid[r['source_id']]['split']
        x1,y1,x2,y2=r['window_xyxy'];assert x2-x1==y2-y1 and 0<=x1<x2<=440 and 0<=y1<y2<=440
        if r['label']:assert all(x1<=b[0]-12 and y1<=b[1]-12 and x2>=b[2]+12 and y2>=b[3]+12 for b in r['original_boxes'])
    for st in range(0,len(rs),64):region_logits(torch.zeros(min(64,len(rs)-st),2,14,14),rs[st:st+64])
    write(ROOT/'checks/cpu_selftest.json',{'status':'PASS','utc':utc(),'source_binding':binding(),
        'only_trainable_parameters':1154,'frozen_parameters_no_grad':True,'new_gpu_forwards':0,'new_optimization':0,
        'crop_fov':'all-valid square; full original uses original circular FOV','roi_loss_finite':True,
        'default_outputs_bitwise_equal_to_old_model':True,'all_crop_full_grid_regions_nonempty':True,
        'crop_manifest_sha256':sha(read(ROOT/'data/current.json')['path']+'/manifest.json')})
    print('CPU SEMANTIC SELFTEST PASS',flush=True)
if __name__=='__main__':test()
