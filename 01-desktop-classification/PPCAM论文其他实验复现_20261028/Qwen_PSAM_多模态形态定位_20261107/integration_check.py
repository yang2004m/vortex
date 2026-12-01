"""CPU integration on a few existing cached image features, with clearly marked fixture text vectors."""
import json
import torch
from mm.common import ROOT,write,read,sha
from mm.data import Bank
from mm.config import BASE,SPECS
from mm.model import MorphologyModel,source_loss,real_loss

torch.set_num_threads(2)
bank=Bank(device='cpu',cache_device='cpu');prompts=read(ROOT/'prompts.json');gen=torch.Generator().manual_seed(901)
protos=torch.nn.functional.normalize(torch.randn(len(prompts['prototypes']),1024,generator=gen),dim=-1);groups=[p['target'] for p in prompts['prototypes']]
f,t=bank.batch(bank.ids('synthetic','train')[:2],'source');r,rt=bank.batch(bank.ids('real','train')[:2],'real');assert set(rt)=={'labels'}
results=[]
for method in ['M0','M1','M4','M6']:
    c={**BASE,**SPECS[method]};m=MorphologyModel(c,protos,groups,26)
    a=m(f);b=m(r);sl,parts=source_loss(a,t,c);rl,_=real_loss(b,rt,c);loss=sl+rl;assert torch.isfinite(loss)
    loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    results.append(dict(method=method,parameters=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                        combined_loss=float(loss),source_loss=float(sl),real_loss=float(rl),known_attribute_values=int((t['attributes']>=0).sum())))
write(ROOT/'checks/real_feature_integration.json',dict(status='PASS',device='CPU',cached_head_image_forwards=4*len(results),
    visual_encoder_forwards=0,qwen_text_encoder_forwards=0,text_inputs='deterministic fixture vectors; not real Qwen embeddings',optimizer_updates=0,results=results))
print(json.dumps(results,ensure_ascii=False,indent=2))
