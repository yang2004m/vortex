import gc, json, math, time
import torch
from common import *
from study import Head, bce_by_image

verify_binding();seed(26);updates=0
assert score_image([[0,0,3,1]],[[1,0,4,1]])['tp']==0
assert score_image([[0,0,3,1]],[[0,0,3,1]])['tp']==1
assert score_image([],[])['fp']==0
z=score_image([[0,0,2,2],[8,8,10,10]],[[0,0,2,2],[20,20,21,21]])
assert [z[k] for k in ['tp','fp','fn','any_tp','any_fp','any_fn']]==[1,1,1,1,0,0]
assert filter_boxes([],[])==([],[])
model=load_detector().to(DEVICE).train()
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
x=torch.rand(3,64,64,device=DEVICE)
t=dict(boxes=torch.tensor([[14.,14.,48.,48.]],device=DEVICE),labels=torch.ones(1,dtype=torch.int64,device=DEVICE))
loss=sum(model([x],[t]).values());assert torch.isfinite(loss);loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
opt.step();updates+=1
model.eval()
with torch.no_grad():pred=model([torch.zeros(3,64,64,device=DEVICE)])[0]
assert torch.isfinite(pred['boxes']).all()
del model,opt;gc.collect();torch.cuda.empty_cache()
texts=torch.randn(4,512,device=DEVICE);texts[0]=0
item=dict(labels=torch.tensor([0.,1.,0.,1.,0.,1.]),valid=torch.ones(6,dtype=torch.bool))
for kind in ['M1_fusion','M2_selective']:
    seed(26);head=Head(kind).to(DEVICE)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    z,gate=head(torch.randn(6,2057,device=DEVICE),texts)
    ls=bce_by_image(z,item);value=ls.mean()
    if kind=='M2_selective':value=value+.5*(z[:,[2,3]].sigmoid()-z[:,[0]].sigmoid().detach()).square().mean()
    value.backward();assert torch.isfinite(value)
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    opt.step();updates+=1
    assert ((gate>=0)&(gate<=1)).all()
    del head,opt
gc.collect();torch.cuda.empty_cache()
enc=TextImageEncoder();txt,counts=enc.texts(read('data/text_conditions.json')['packs'])
assert set(txt)==set(read('data/text_conditions.json')['packs'])
assert all(torch.isfinite(v).all() for v in txt.values())
assert txt['none'].abs().sum()==0
assert all(max(v,default=0)<=77 for v in counts.values())
with torch.no_grad():imfeat=enc.images([Image.new('RGB',(64,64),'gray')])
assert imfeat.shape==(1,512) and torch.isfinite(imfeat).all()
assert updates==3
dump('review/preflight.json',dict(state='PASS',time=now(),synthetic_optimizer_updates=updates,real_optimizer_updates=0,generations=0,fixtures=['strict_iou_boundary','empty_predictions','multi_any_and_per_target_not_blended','finite_detector_gradient_and_empty_input','finite_fusion_gradient','finite_selective_gradient','no_text_branch','text_no_truncation','frozen_clip_synthetic_image'],tokens_by_clause=counts,binding_sha256=verify_binding()),exclusive=True)
print(json.dumps(dict(state='PREFLIGHT_PASS',synthetic_updates=updates,real_updates=0,generations=0)),flush=True)
