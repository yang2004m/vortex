"""Hold all historical scoring inputs and selections fixed while training only fusion."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from aurora_qwen.five_view_experiment import read_frames
from replay import counts, paired, threshold, write
from run import diagnostic_at_cap, inputs
from screen import primary_training


def quality(frames,row,box):
    x1,y1,x2,y2=box
    with Image.open(frames[row]["path"]) as im:
        light=np.asarray(im.convert("L"),dtype=np.float32)
    h,w=light.shape
    region=light[y1:y2,x1:x2]
    assert region.size
    low,high=np.quantile(region,[.10,.95])
    margin=max(2,round(min(region.shape)*.15))
    edge=np.concatenate((region[:margin].ravel(),region[-margin:].ravel(),region[:,:margin].ravel(),region[:,-margin:].ravel()))
    edges_far=(x1,y1,w-x2,h-y2)
    return [float(np.mean(region>=245)),float(np.mean(edge>=235)),float((high-low)/255),
            float(high/255),float(np.mean(region<=16)),float(min(edges_far)/max(h,w))]


def quality_data(a,frames,held):
    review=json.loads(a.review.read_text())
    excluded=set(review["exclude"])
    masked={(x["id"],tuple(x["box"])) for x in review["items"] if x["action"]=="mask"}
    train=[]
    with gzip.open(a.train,"rt",encoding="utf8") as src:
        for row in map(json.loads,src):
            if row["id"] not in excluded:
                for c in row["proposals"]:
                    if (row["id"],tuple(c["box"])) not in masked:
                        train.append(quality(frames,row["id"],c["box"]))
    train=np.asarray(train,dtype=np.float32)
    mean,scale=train.mean(0),train.std(0).clip(min=.02)
    normalize=lambda x:torch.from_numpy(((np.asarray(x,dtype=np.float32)-mean)/scale).clip(-5,5))
    held_np={p:normalize([quality(frames,r["id"],r["candidate"]["box"]) for r in held[p][0]]) for p in held}
    return normalize(train),held_np


class Gate(nn.Module):
    def __init__(self,width,cut):
        super().__init__()
        self.register_buffer("base",torch.tensor([.7,.2,.1]))
        self.net=nn.Sequential(nn.Linear(width,12),nn.Tanh(),nn.Linear(12,3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.bias=nn.Parameter(torch.zeros(()))
        self.temperature=nn.Parameter(torch.tensor(1.))
        self.cut=cut

    def output(self,z,meta):
        base=z@self.base
        # Far from the historical threshold the network has little influence.
        strength=torch.exp(-abs(base-self.cut)/.55)
        weight=(self.base.log()+.40*strength[:,None]*self.net(meta).tanh()).softmax(-1)
        return (weight*z).sum(1),weight


def features(z,m,q,use_quality):
    signed=torch.stack([z[:,0]-z[:,1],z[:,0]-z[:,2],z[:,1]-z[:,2]],1)
    parts=[z,m[:,:2],signed]
    if use_quality:parts.append(q)
    return torch.cat(parts,1).clip(-5,5)


def strict_threshold(rows,scores):
    cap=int(.02*sum(not r["label"] for r in rows))
    pairs=sorted(zip(scores,rows,strict=True),key=lambda p:-p[0])
    best=(0,0,float(np.nextafter(float(pairs[0][0]),np.inf)))
    hits=fp=0
    for i,(s,r) in enumerate(pairs):
        hits+=bool(r["label"] and r["iou"]>=.5)
        fp+=not r["label"]
        if i+1==len(pairs) or s!=pairs[i+1][0]:
            if fp>cap:
                break
            best=max(best,(hits,-fp,float(s)))
    return best[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","review","pool","train","whole","hybrid","out"):p.add_argument(k,type=Path)
    p.add_argument("--extra-whole",required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.train=primary_training(a.train,json.loads(a.review.read_text()),a.out)
    cfg=json.loads((a.hybrid/"summary.json").read_text())
    hold_cut=cfg["budgets"]["0.05"]["hybrid_threshold"]
    (z,m),y,importance,held,fmt,verified=inputs(a,cfg["normalization"])
    val,test=(held[p][0] for p in ("val","test"))
    ev={p:fmt(held[p][1]) for p in held}
    q,eq=quality_data(a,read_frames(a.manifest),held)
    assert len(q)==len(z)
    fixed=np.array([r["logit"] for r in test])
    keep=np.array([bool(r["boxes"]) for r in test])
    assert np.array_equal(fixed>=hold_cut,keep)
    val_fixed=np.array([r["logit"] for r in val])
    strict_fixed=strict_threshold(val,val_fixed)
    baseline=z@torch.tensor([.7,.2,.1])
    hp=torch.where((y>0)&(baseline>hold_cut-.6)&(baseline<hold_cut+.10))[0]
    hn=torch.where((y==0)&(baseline>=hold_cut-.25))[0]
    report=dict(records=len(z),positive=int(y.sum()),reviewed=dict(verified),
                hard_pos=len(hp),hard_neg=len(hn),val_fixed=counts(val,val_fixed>=hold_cut),
                test_fixed=counts(test,keep),fixed_caps={k:diagnostic_at_cap(test,fixed,k) for k in (8,13,18)},
                fixed_val2=dict(threshold=strict_fixed,val=counts(val,val_fixed>=strict_fixed),
                                test=counts(test,fixed>=strict_fixed)),runs=[])
    print("Setup",json.dumps(report),flush=True)
    for seed in (42,43,44):
        for name,use_quality,rank_loss in (("scores",False,False),("quality",True,False),("quality_rank",True,True)):
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed)
            sampler=torch.Generator().manual_seed(920+seed)
            context=features(z,m,q,use_quality)
            em={p:features(*ev[p],eq[p],use_quality) for p in ev}
            model=Gate(context.shape[1],hold_cut)
            opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
            best=None
            for epoch in range(1,6):
                losses=[]
                for idx in torch.randperm(len(y),generator=rng).split(128):
                    result,w=model.output(z[idx],context[idx])
                    bce=F.binary_cross_entropy_with_logits(result*model.temperature.exp()+model.bias,y[idx],reduction="none")
                    loss=(bce*importance[idx]).mean()+.15*(w-model.base).square().mean()
                    if rank_loss:
                        pi=hp[torch.randint(len(hp),(48,),generator=sampler)]
                        ni=hn[torch.randint(len(hn),(48,),generator=sampler)]
                        psc,_=model.output(z[pi],context[pi])
                        nsc,_=model.output(z[ni],context[ni])
                        loss=loss+.12*F.softplus((nsc-psc+.025)*5).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                with torch.inference_mode():
                    v=model.output(ev["val"][0],em["val"])[0].numpy()
                h,n,t=threshold(val,v)
                order=(h,n,-epoch)
                print("Epoch",json.dumps(dict(seed=seed,arm=name,epoch=epoch,val_hits=h,val_fp=-n,
                                              mean_loss=float(np.mean(losses)))),flush=True)
                if best is None or order>best[0]:
                    best=order,t,{k:v.detach().clone() for k,v in model.state_dict().items()}
            order,t,state=best
            model.load_state_dict(state)
            with torch.inference_mode():
                s,w=(d.numpy() for d in model.output(ev["test"][0],em["test"]))
                v=model.output(ev["val"][0],em["val"])[0].numpy()
            strict_cut=strict_threshold(val,v)
            emit=s>=t
            result=dict(seed=seed,arm=name,epoch=-order[2],threshold=t,test=counts(test,emit),
                        fixed_cut_test=counts(test,s>=hold_cut),paired=paired(test,emit,keep),
                        posthoc={k:diagnostic_at_cap(test,s,k) for k in (8,13,18)},
                        val2=dict(threshold=strict_cut,val=counts(val,v>=strict_cut),test=counts(test,s>=strict_cut)),
                        median_weights=np.median(w,axis=0).tolist())
            report["runs"].append(result)
            print("Selected",json.dumps(result),flush=True)
            torch.save(state,a.out/f"{name}-{seed}.pt")
            with (a.out/f"{name}-{seed}.jsonl").open("w") as dst:
                for r,score,published in zip(test,s,emit,strict=True):
                    dst.write(json.dumps(dict(id=r["id"],label=r["label"],iou=r["iou"],
                                              score=float(score),released=bool(published)))+"\n")
    write(a.out/"summary.json",report)


if __name__=="__main__":
    main()
