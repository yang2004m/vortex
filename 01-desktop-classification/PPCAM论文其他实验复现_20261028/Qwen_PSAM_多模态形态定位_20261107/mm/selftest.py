import collections,copy,json,tempfile,time,contextlib
from pathlib import Path
import numpy as np,torch
from .common import ROOT,write,read,state_sha,sha
from .config import BASE,SPECS
from .model import MorphologyModel,source_loss,masked_attribute_loss,balanced_ground_loss
from .metrics import classification,summarize,first_valid
from .text import last_token_pool
from .train import train_job,PAUSED
from vendor.b11_model import Model as Original

class FixtureBank:
    def __init__(self):
        self.device=torch.device('cpu');gen=torch.Generator().manual_seed(482)
        self.prototypes=torch.nn.functional.normalize(torch.randn(2,16,generator=gen),dim=-1);self.groups=[True,False]
        self.features=torch.randn(12,32,14,14,generator=gen);self.rows=[]
        for i in range(12):
            domain='synthetic' if i<6 else 'real';split='train' if i<4 or 6<=i<10 else 'validation';y=i%2
            self.rows.append(dict(index=i,id=str(i),domain=domain,split=split,label=y,image_sha256='fixture',image='fixture',boxes=[[.35*440,.35*440,.65*440,.65*440]] if y and domain=='synthetic' else []))
    def ids(self,domain,split):return np.array([r['index'] for r in self.rows if r['domain']==domain and r['split']==split])
    def batch(self,ids,kind=None):
        ix=torch.as_tensor(ids);f=self.features[ix];labels=torch.tensor([self.rows[int(i)]['label'] for i in ids])
        if kind=='real':return f,{'labels':labels}
        if kind is None:return f,{}
        mask=torch.zeros(len(ix),14,14);roi=torch.zeros(len(ix),14,14,dtype=torch.bool);roi[:,4:9,4:9]=True
        mask[labels.bool(),4:9,4:9]=1
        attrs=torch.stack([labels,1-labels],1).float();ground=torch.full_like(mask,-1);ground[roi]=labels[:,None,None].expand_as(mask)[roi].float()
        return f,dict(labels=labels,positive=labels.bool(),boxes=torch.tensor([[.35,.35,.65,.65]]*len(ix)),mask_curve=mask,mask_box=mask,
                      attributes=attrs,attribute_roi=roi,ground_target=ground)

def cpu_tests():
    torch.set_num_threads(2);tests=[]
    hidden=torch.arange(2*4*3).reshape(2,4,3).float();mask=torch.tensor([[0,0,1,1],[1,1,0,0]])
    assert torch.equal(last_token_pool(hidden,mask),torch.stack([hidden[0,3],hidden[1,1]]));tests.append('Qwen last-valid-token pooling handles mixed padding')
    bank=FixtureBank();c={**BASE,**SPECS['M4'], 'channels':32,'rank':16,'align_dim':8,'text_dim':16,'precision':'fp32',
                        'source_epochs':2,'real_epochs':2,'source_batch':2,'real_batch':2,'replay_batch':2,'validation_batch':2}
    torch.manual_seed(26);original=Original(c,26);model=MorphologyModel(c,bank.prototypes,bank.groups,26)
    f,t=bank.batch(np.array([0,1]),'source');original.eval();model.eval()
    with torch.no_grad():a=original(f);b=model(f)
    for key in ['objectness','boxes','P','P_logits','class_score','presence_score']:assert torch.equal(a[key],b[key]),key
    tests.append('Zero beta reproduces B11 outputs exactly at initialization')
    loss,_=source_loss(model(f),t,c);loss.backward()
    assert model.beta_raw.grad is not None and model.beta_raw.grad.abs()>0
    assert model.text_projection.weight.grad is not None and model.text_projection.weight.grad.abs().sum()>0
    tests.append('Fusion gate and regional text projection receive gradients; no double-zero dead branch')
    for method,spec in SPECS.items():
        cc={**c,**spec};m=MorphologyModel(cc,bank.prototypes,bank.groups,26);l,_=source_loss(m(f),t,cc);assert torch.isfinite(l);l.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    tests.append('All seven configurations have finite forward/loss/backward paths')
    logits=torch.randn(2,196,2,requires_grad=True);unknown=torch.full((2,2),-1.);roi=torch.ones(2,14,14,dtype=torch.bool)
    l=masked_attribute_loss(logits,unknown,roi);assert l==0;l.backward();assert logits.grad.abs().sum()==0
    x=torch.randn(2,14,14,requires_grad=True);l=balanced_ground_loss(x,torch.full_like(x,-1));assert l==0;l.backward();assert x.grad.abs().sum()==0
    tests.append('Unknown semantic labels contribute exactly zero loss and gradient')
    cc=classification([1,0,-1],[1,1,0]);assert abs(cc['macro_f1']-1/3)<1e-12 and cc['images']==2
    result=summarize([dict(label=1,classification_prediction=1,domain='synthetic',predictions=[{'xyxy_normalized':[0,0,.1,.1]}],ground_truth_normalized=[[.7,.7,.9,.9]]),
                      dict(label=0,classification_prediction=0,domain='synthetic',predictions=[{'xyxy_normalized':[0,0,.1,.1]}],ground_truth_normalized=[])],True)
    assert result['synthetic_localization']['fp']==2 and result['synthetic_localization']['fn']==1
    try:summarize([dict(label=1,classification_prediction=1,domain='real',predictions=[],ground_truth_normalized=[])],True)
    except AssertionError:pass
    else:raise AssertionError('Real box metrics must be rejected')
    tests.append('Classification F1 ignores unknown labels; incorrect positive detections count FP+FN; real box metrics are rejected')
    # Highest scoring decoded box is degenerate: decoder must return the second valid candidate.
    obj=torch.full((1,1,14,14),-20.);raw=torch.zeros(1,4,14,14);obj[0,0,7,7]=10;obj[0,0,7,8]=9
    raw[0,0,7,7]=-100
    predictions,_=first_valid(dict(objectness=obj,boxes=raw,class_score=torch.zeros(1)),c)
    assert predictions[0][0]['grid_index']==7*14+8;tests.append('Single-box decoding uses stable first-valid, not top1-only')
    # Formal-width arithmetic smoke, no optimization and no real images.
    full={**BASE,**SPECS['M4']};g=torch.randn(1,2560,14,14);p=torch.nn.functional.normalize(torch.randn(2,1024),dim=-1)
    fm=MorphologyModel(full,p,bank.groups,26).eval()
    with torch.no_grad():out=fm(g)
    assert out['boxes'].shape==(1,4,14,14) and torch.isfinite(out['morphology_logits']).all();del fm,out
    tests.append('Full 2560-channel/1024-text-dimensional CPU forward passes')
    directory=ROOT/'checks/fixtures'/str(time.time_ns());directory.mkdir(parents=True)
    with contextlib.nullcontext(str(directory)) as directory:
        root=Path(directory);job=dict(id='M4_seed26',method='M4',seed=26,config=c)
        for n in ['full','resumed']:p=root/n;p.mkdir();write(p/'inputs.json',{'fixture':True,'version':1})
        assert train_job(job,root/'full',fixture=bank)==0
        assert train_job(job,root/'resumed',fixture=bank,stop_after=3)==PAUSED
        cp=read(root/'resumed/jobs/M4_seed26/checkpoint_receipt.json');assert cp['counts']['optimizer_updates']==3
        assert train_job(job,root/'resumed',fixture=bank,resume=True)==0
        a=torch.load(root/'full/jobs/M4_seed26/final.pt',weights_only=False,map_location='cpu');b=torch.load(root/'resumed/jobs/M4_seed26/final.pt',weights_only=False,map_location='cpu')
        assert a['counts']==b['counts']
        for key in a['model']:assert torch.equal(a['model'][key],b['model'][key]),key
        fixture_updates=read(root/'full/jobs/M4_seed26/training_receipt.json')['counts']['optimizer_updates']+read(root/'resumed/jobs/M4_seed26/training_receipt.json')['counts']['optimizer_updates']
    tests.append('Explicit pause after 3 updates + resume is bitwise equal to uninterrupted 8-update CPU fixture')
    return dict(status='PASS',fixture_only=True,tests=tests,formal_optimizer_updates=0,real_image_forwards=0,text_encoder_forwards=0,
                cpu_fixture_optimizer_updates=fixture_updates,note='CPU synthetic tensors only. Real Qwen text weights and CUDA kernels require the server preflight.')

def gpu_smoke(assets=None):
    from .data import Bank,prototype_bank
    from .model import real_loss
    from .evaluate import autocast
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4);bank=Bank(assets,'cuda','cpu');p,g=prototype_bank();c={**BASE,**SPECS['M4']};model=MorphologyModel(c,p,g,26).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=c['source_lr']);started=completed=updates=0
    for step in range(2):
        f,t=bank.batch(bank.ids('synthetic','train')[:2],'source');r,rt=bank.batch(bank.ids('real','train')[:2],'real');assert set(rt)=={'labels'}
        opt.zero_grad(set_to_none=True)
        with autocast(bank.device,'bf16'):
            started+=4;out=model(f);rr=model(r);completed+=4;loss,_=source_loss(out,t,c);rl,_=real_loss(rr,rt,c);loss=loss+rl
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();updates+=1
    torch.cuda.synchronize()
    return dict(status='PASS',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,bf16=True,synthetic_real_head_images_started=started,
                synthetic_real_head_images_completed=completed,discarded_optimizer_updates=updates,formal_optimizer_updates=0,visual_encoder_forwards=0,
                final_beta=float(model.cfg['beta_max']*model.beta_raw.tanh()),note='Two throwaway task-head checks; formal jobs initialize fresh.')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--gpu-smoke',action='store_true');p.add_argument('--assets-root');p.add_argument('--output');a=p.parse_args()
    r=gpu_smoke(a.assets_root) if a.gpu_smoke else cpu_tests()
    if a.output:write(a.output,r)
    print(json.dumps(r,ensure_ascii=False,indent=2))
