import json,random,time,copy,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from run import ROOT,items,dump,norm,iou,SEED
torch.set_num_threads(2)
# --- local run knobs (added for the long-budget follow-up) ---
# Neither touches the model, the losses, the optimizer, the batch order,
# the NMS budget, the metrics or the split; both only select what to run.
EPOCHS=int(os.environ.get('AE_EPOCHS','40'))
ONLY=os.environ.get('AE_VARIANTS','').strip()


def load_data():
    out=[]
    for x in items():
        z=np.load(ROOT/'cache'/(x['id'].replace('/','__')+'.npz'))
        for k,r in enumerate(x['regions']):
            out.append(dict(image=x['id'],day=x['day'],split=x['split'],region=r['region_id'],v=z['visual'].astype('float32'),g=z['global_visual'][0].astype('float32'),p=z['candidates'].astype('float32'),c=z['crop_visual'][k].astype('float32'),d=z['description'][k].astype('float32'),e=z['explanation'][k].astype('float32'),box=z['boxes'][k].astype('float32')))
    return out

class Model(nn.Module):
    def __init__(self,dim=2048,variant='full',hidden=64):
        super().__init__();self.variant=variant
        self.down=nn.Linear(dim,hidden,bias=False);self.geo=nn.Linear(4,hidden)
        self.context=nn.Linear(dim,hidden,bias=False)
        self.attn=nn.MultiheadAttention(hidden,2,batch_first=True)
        self.up=nn.Linear(hidden,dim,bias=False);nn.init.zeros_(self.up.weight)
        self.ta=nn.Sequential(nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,dim));nn.init.zeros_(self.ta[-1].weight);nn.init.zeros_(self.ta[-1].bias)
        self.score=nn.Sequential(nn.Linear(hidden+4,hidden),nn.GELU(),nn.Linear(hidden,1));nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
        self.boxhead=nn.Sequential(nn.Linear(hidden+4,hidden),nn.GELU(),nn.Linear(hidden,4));nn.init.zeros_(self.boxhead[-1].weight);nn.init.zeros_(self.boxhead[-1].bias)
        self.fusion=nn.Parameter(torch.tensor(0.))

    def text(self,d,e):
        if self.variant=='no_description':z=e
        elif self.variant=='no_explanation':z=d
        else:z=F.normalize(d+torch.sigmoid(self.fusion)*e,dim=-1)
        if self.variant not in ['no_text','box_only']:z=F.normalize(z+.1*self.ta(z),dim=-1)
        return z

    def forward(self,v,g,p,d,e):
        z=self.text(d,e)
        t=self.down(v)+self.geo(p)+self.context(g)[:,None,:]
        if self.variant!='no_spatial':t=t+self.attn(t,t,t,need_weights=False)[0]
        h=F.normalize(v+.1*self.up(t),dim=-1) if self.variant!='no_spatial' else F.normalize(v,dim=-1)
        joint=self.down(h)*self.down(z)[:,None,:]
        if self.variant=='visual_only':joint=self.down(h)
        if self.variant=='box_only':joint=torch.zeros_like(joint)
        features=torch.cat([joint,p],-1)
        s=(h*z[:,None,:]).sum(-1)/.07
        if self.variant not in ['cosine_head']:
            s=s+self.score(features).squeeze(-1)
        if self.variant in ['visual_only','box_only']:s=self.score(features).squeeze(-1)
        delta=.15*torch.tanh(self.boxhead(features))
        b=p+delta
        lo=torch.minimum(b[...,:2],b[...,2:]).clamp(0,1);hi=torch.maximum(b[...,:2],b[...,2:]).clamp(0,1)
        b=torch.cat([lo,hi],-1)
        if self.variant=='no_localizer':b=p
        return s,b,h,z

def tiou(a,b,giou=False):
    lo=torch.maximum(a[...,:2],b[...,:2]);hi=torch.minimum(a[...,2:],b[...,2:]);inter=(hi-lo).clamp_min(0).prod(-1)
    area=lambda x:(x[...,2:]-x[...,:2]).clamp_min(0).prod(-1)
    union=area(a)+area(b)-inter;v=inter/union.clamp_min(1e-7)
    if giou:
        enc=(torch.maximum(a[...,2:],b[...,2:])-torch.minimum(a[...,:2],b[...,:2])).clamp_min(0).prod(-1)
        v=v-(enc-union)/enc.clamp_min(1e-7)
    return v

def batch(xs,device):
    return {k:torch.tensor(np.stack([x[k] for x in xs]),device=device) for k in ['v','g','p','c','d','e','box']}

def losses(model,b,xs):
    s,pred,h,z=model(b['v'],b['g'],b['p'],b['d'],b['e'])
    overlap=tiou(b['p'],b['box'][:,None,:]);target=F.softmax(overlap/.07,-1)
    match=-(target*F.log_softmax(s,-1)).sum(-1).mean()
    weights=target*(overlap>.05);weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
    loc=((pred-b['box'][:,None,:]).abs().mean(-1)+1-tiou(pred,b['box'][:,None,:],True))
    loc=(loc*weights).sum(-1).mean()
    if model.variant=='no_localizer':loc=loc*0
    region=(h*target[:,:,None]).sum(1);region=F.normalize(region,dim=-1)
    crop=(1-(region*F.normalize(b['c'],dim=-1)).sum(-1)).mean()
    if model.variant=='no_crop':crop=crop*0
    # Cross-image/day alternatives only: same-day candidates are not safe negatives.
    sim=region@z.T/.07
    mask=torch.tensor([[i==j or xs[i]['day']!=xs[j]['day'] for j in range(len(xs))] for i in range(len(xs))],device=s.device)
    sim=sim.masked_fill(~mask,-1e4)
    evidence=F.cross_entropy(sim,torch.arange(len(xs),device=s.device))
    if model.variant in ['visual_only','box_only']:evidence=evidence*0
    total=match+2*loc+.5*crop+.2*evidence
    return total,dict(match=match.item(),box=loc.item(),crop=crop.item(),evidence=evidence.item())

@torch.no_grad()
def evaluate(model,data,device,frozen=False):
    rows=[];model.eval()
    for x in data:
        b=batch([x],device)
        if frozen:
            z=F.normalize(b['d']+.5*b['e'],dim=-1);s=(b['v']*z[:,None,:]).sum(-1);pred=b['p']
        else:s,pred,_,_=model(b['v'],b['g'],b['p'],b['d'],b['e'])
        scores=s[0].cpu().numpy();boxes=pred[0].cpu().numpy();order=np.argsort(-scores)
        # NMS with same budget for all methods.
        keep=[]
        for j in order:
            if not keep or np.all(iou(boxes[j],boxes[keep])<.5):keep.append(j)
            if len(keep)==5:break
        vals=iou(boxes[keep],x['box']);oracle=float(iou(x['p'],x['box']).max())
        row=dict(image=x['image'],region=x['region'],day=x['day'],split=x['split'],top1_iou=float(vals[0]),best5_iou=float(vals.max()),recall1_05=int(vals[0]>=.5),recall5_05=int(vals.max()>=.5),recall5_03=int(vals.max()>=.3),oracle_iou=oracle,top_box=boxes[keep[0]].tolist(),top_score=float(scores[keep[0]]))
        rows.append(row)
    return rows

def aggregate(rows):
    # Each image equal weight, then mean across images. Regions are not independent images.
    metrics=['top1_iou','best5_iou','recall1_05','recall5_05','recall5_03','oracle_iou']
    groups={}
    for r in rows:groups.setdefault(r['image'],[]).append(r)
    return {k:float(np.mean([np.mean([r[k] for r in rs]) for rs in groups.values()])) for k in metrics}

def smoke():
    x=items()[0];z=np.load(ROOT/'cache'/(x['id'].replace('/','__')+'.npz'))
    r=x['regions'][0];sample=dict(image=x['id'],day=x['day'],split=x['split'],region=r['region_id'],v=z['visual'],g=z['global_visual'][0],p=z['candidates'],c=z['crop_visual'][0],d=z['description'][0],e=z['explanation'][0],box=z['boxes'][0])
    torch.manual_seed(SEED);m=Model(dim=z['visual'].shape[1]);b=batch([sample],'cpu');loss,parts=losses(m,b,[sample]);loss.backward()
    assert torch.isfinite(loss);assert m.boxhead[-1].weight.grad.abs().sum()>0;assert m.up.weight.grad.abs().sum()>0
    result={'loss':float(loss),'parts':parts,'candidates':len(z['candidates']),'dim':z['visual'].shape[1],'bbox_gradient_nonzero':True,'adapter_gradient_nonzero':True,'real_image':x['image'],'metrics':aggregate(evaluate(m,[sample],'cpu'))}
    dump(ROOT/'results/smoke.json',result);print(json.dumps(result),flush=True)

def run():
    data=load_data();tr=[x for x in data if x['split']=='train'];va=[x for x in data if x['split']=='val'];te=[x for x in data if x['split']=='test']
    device='cuda' if torch.cuda.is_available() else 'cpu';dim=tr[0]['v'].shape[1]
    variants=['full','no_description','no_explanation','no_crop','no_spatial','no_text','cosine_head','no_localizer','shuffled','visual_only','box_only','full_stepmatched']
    if ONLY:variants=[v for v in variants if v in ONLY.split(',')]
    summary=[]
    frozen=Model(dim=dim).to(device)
    for split,ds in [('val',va),('test',te)]:
        rows=evaluate(frozen,ds,device,True);dump(ROOT/f'results/frozen_seed0_{split}_predictions.json',rows)
        summary.append(dict(variant='frozen',seed=0,split=split,**aggregate(rows)))
    for seed in [0,1]:
        for variant in variants:
            out=ROOT/f'results/{variant}_seed{seed}.json'
            if out.exists():summary.extend(json.loads(out.read_text())['summary']);continue
            torch.manual_seed(SEED+seed);np.random.seed(SEED+seed);rng=random.Random(SEED+seed)
            model=Model(dim,variant).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
            training=copy.copy(tr)
            if variant=='shuffled':
                perm=list(range(len(tr)));rng.shuffle(perm);training=[dict(x,d=tr[j]['d'],e=tr[j]['e']) for x,j in zip(tr,perm)]
                dump(ROOT/f'results/shuffle_seed{seed}.json',{'mapping':perm,'fixed_points':sum(i==j for i,j in enumerate(perm)),'same_day':sum(x['day']==tr[j]['day'] for x,j in zip(tr,perm)),'semantic_overlap_not_expert_verified':True})
            history=[];best=-1;beststate=None;t0=time.time();updates=0;budget=640 if variant=='full_stepmatched' else 10**9
            for epoch in range(1,EPOCHS+1):
                model.train();idx=list(range(len(training)));rng.shuffle(idx);acc=[]
                for start in range(0,len(idx),8):
                    xs=[training[j] for j in idx[start:start+8]];b=batch(xs,device);optimizer.zero_grad();loss,parts=losses(model,b,xs)
                    assert torch.isfinite(loss),(variant,epoch)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();updates+=1;acc.append([loss.item(),*parts.values()])
                    if updates>=budget:break
                h=dict(epoch=epoch,**dict(zip(['loss','match','box','crop','evidence'],np.mean(acc,axis=0).tolist())))
                if epoch%5==0 or epoch==1 or updates>=budget:
                    met=aggregate(evaluate(model,va,device));h.update({'val_'+k:v for k,v in met.items()})
                    if met['best5_iou']>best:best=met['best5_iou'];beststate={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bestepoch=epoch
                history.append(h)
                if updates>=budget:break
            model.load_state_dict(beststate);torch.save({'state':beststate,'variant':variant,'dim':dim,'seed':seed,'epoch':bestepoch},ROOT/f'checkpoints/{variant}_seed{seed}.pt')
            sm=[]
            for split,ds in [('val',va),('test',te)]:
                rows=evaluate(model,ds,device);dump(ROOT/f'results/{variant}_seed{seed}_{split}_predictions.json',rows);sm.append(dict(variant=variant,seed=seed,split=split,**aggregate(rows)))
            result=dict(summary=sm,history=history,best_epoch=bestepoch,seconds=time.time()-t0,parameters=sum(p.numel() for p in model.parameters()),updates=updates)
            dump(out,result);summary.extend(sm);print(f'{variant} seed{seed} test {sm[-1]} seconds={result["seconds"]:.1f}',flush=True)
            del model;torch.cuda.empty_cache()
    dump(ROOT/'results/training_summary.json',summary)

if __name__=='__main__':run()
