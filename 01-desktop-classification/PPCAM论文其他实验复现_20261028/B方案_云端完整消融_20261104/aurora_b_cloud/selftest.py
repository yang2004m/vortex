"""CPU fixtures are synthetic and discarded; no formal train or GPU encode."""
import ast,math,tempfile,json,gc
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from common import ROOT,write,utc,state_digest,torch_save
from experiments import configurations,plan,BASE
from model import Model,source_loss,real_loss,boxes,giou,valid_grid
from reference.network_original import Model as OriginalModel

def fixture(device):
    torch.manual_seed(991);f=torch.randn(2,2560,14,14,device=device)*.5
    mask=torch.zeros(2,14,14,device=device);mask[:,~valid_grid(device).reshape(14,14)]=-1;mask[1,5:8,5:8]=1
    t=dict(labels=torch.tensor([0,1],device=device),boxes=torch.tensor([[0.,0.,0.,0.],[.25,.2,.55,.6]],device=device),
           positive=torch.tensor([False,True],device=device),mask_curve=mask,mask_box=mask.clone())
    return f,t

def reference_loss():
    ns={'torch':torch,'F':F,'math':math,'valid_grid':valid_grid,'generalized_iou':giou,
        'dense_boxes_v1':lambda raw:boxes(raw,BASE)}
    for filename,names in [('geometry_original.py',['targets']),('spatial_original.py',['balanced_spatial_loss']),('losses_original.py',['source_loss'])]:
        tree=ast.parse((ROOT/'reference'/filename).read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),ns)
    return ns['source_loss']

def main(output=None,device='cpu'):
    dev=torch.device(device);torch.set_num_threads(2);f,t=fixture(dev);records=[]
    original=OriginalModel('residual_psam',{**BASE,'init_seed':27}).to(dev);full=Model(BASE,26).to(dev)
    for k,v in original.state_dict().items():assert torch.equal(v,full.state_dict()[k]),k
    a=original(f);b=full(f)
    for k in a:assert torch.equal(a[k],b[k]),('Canonical output mismatch',k)
    rr=[{'label':0,'boxes':[]},{'label':1,'boxes':[[110.,88.,242.,264.]]}]
    ref=reference_loss();rc={**BASE,'source_class_weight':.5,'pattern_weight':.2,'neighbor_radius':1,'neighbor_sigma':1.}
    la,pa=ref(a,rr,lambda rows,device:t['mask_curve'],rc);lb,pb=source_loss(b,t,BASE)
    assert torch.allclose(la,lb,rtol=1e-6,atol=2e-5),(la,lb)
    la.backward();lb.backward();max_grad=0.
    for (ka,va),(kb,vb) in zip(original.named_parameters(),full.named_parameters()):
        assert ka==kb
        if va.grad is None:assert vb.grad is None
        else:
            assert vb.grad is not None and torch.allclose(va.grad,vb.grad,rtol=3e-4,atol=3e-5),ka
            max_grad=max(max_grad,float((va.grad-vb.grad).abs().max()))
    heads={k:v.clone() for k,v in full.state_dict().items() if k.startswith(('objectness.','box.','classifier.','pattern.','local.'))}
    del original,full;gc.collect()
    for row in configurations():
        c=row['config'];m=Model(c,26).to(dev)
        for k,v in heads.items():assert torch.equal(v,m.state_dict()[k]),('Shared initialization changed',row['id'],k)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4)
        before=state_digest(m);o=m(f);sl,_=source_loss(o,t,c);rl,_=real_loss(o,{'labels':t['labels']},c)
        loss=sl+rl;assert torch.isfinite(loss);loss.backward()
        for k,p in m.named_parameters():
            if p.grad is not None:assert torch.isfinite(p.grad).all(),(row['id'],k)
        if c['box_weight']==0:assert m.box.weight.grad is None
        if c['mask_weight']==0:assert m.pattern.weight.grad is None
        if c['source_class_weight']==0 and c['real_class_weight']==0:assert m.classifier[1].weight.grad is None
        if not c['attention_prior']:assert m.eta_logit.grad is None
        try:real_loss(o,{'labels':t['labels'],'boxes':t['boxes']},c)
        except AssertionError:pass
        else:raise AssertionError('Real localization whitelist failed')
        opt.step();assert state_digest(m)!=before
        bb=boxes(o['boxes'],c);assert bb.shape==(2,14,14,4) and torch.isfinite(bb).all()
        records.append(dict(id=row['id'],loss=float(loss.detach()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
                            discarded_fixture_updates=1,new_encoder_forwards=0))
        del m,opt,o,sl,rl,loss;gc.collect()
    # Full optimizer checkpoint reload must reproduce the next step.
    m=Model(BASE,26).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    def step(mm,oo):
        oo.zero_grad();loss,_=source_loss(mm(f),t,BASE);loss.backward();oo.step()
    step(m,opt)
    temp_root=ROOT/'runtime'/'fixtures';temp_root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
        p=Path(tmp)/'fixture.pt';torch_save(p,dict(model=m.state_dict(),optimizer=opt.state_dict()))
        m2=Model(BASE,26).to(dev);opt2=torch.optim.AdamW(m2.parameters(),lr=1e-4)
        cp=torch.load(p,map_location=dev,weights_only=False);m2.load_state_dict(cp['model']);opt2.load_state_dict(cp['optimizer'])
        step(m,opt);step(m2,opt2)
        exact=True
        for k,v in m.state_dict().items():
            vv=m2.state_dict()[k];exact=exact and torch.equal(v,vv)
            assert torch.allclose(v,vv,rtol=1e-5,atol=1e-6),('Checkpoint next-step mismatch',k)
    assert (len(plan()),len(plan('core')),len(plan('full')))==(44,18,96)
    report=dict(status='PASS',utc=utc(),device=str(dev),configs=records,canonical_B_forward_exact=True,
                canonical_loss_and_gradients_equivalent=True,max_gradient_difference=max_grad,checkpoint_next_step_exact=exact,checkpoint_next_step_within_tolerance=True,
                new_encoder_forwards=0,formal_updates=0,discarded_fixture_updates=35)
    if output:write(output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='configs'}),flush=True)
    return report
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--output');a=p.parse_args();main(a.output,a.device)
