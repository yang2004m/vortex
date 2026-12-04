"""Compare bounded dynamic gates and a hard-pair ranking objective on fixed candidates."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, softplus

from run import diagnostic_at_cap, inputs
from replay import counts, paired, threshold, write


ARMS=("global","directional","near_cut","two_experts","directional_rank")


def primary_training(path,review,out):
    reviewed={(r["id"],tuple(r["box"])) for r in review["items"]}
    result=out/"primary-train.jsonl.gz"
    with gzip.open(path,"rt",encoding="utf8") as src,gzip.open(result,"wt",encoding="utf8") as dst:
        for r in map(json.loads,src):
            selected=[c for c in r["proposals"] if c["rank"]==1 or (r["id"],tuple(c["box"])) in reviewed]
            assert sum(c["rank"]==1 for c in selected)==1
            dst.write(json.dumps({**r,"proposals":selected})+"\n")
    return result


class Gate(nn.Module):
    def __init__(self,arm,cut):
        super().__init__()
        self.arm=arm
        self.cut=cut
        self.register_buffer("base",torch.tensor([.7,.2,.1]))
        self.mix=nn.Parameter(torch.zeros(3))
        self.gain=nn.Parameter(torch.zeros(()))
        self.bias=nn.Parameter(torch.zeros(()))
        if arm!="global":
            self.net=nn.Sequential(nn.Linear(8,12),nn.Tanh(),nn.Linear(12,1 if arm=="two_experts" else 3))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        if arm=="two_experts":
            self.experts=nn.Parameter(torch.tensor([[.06,-.06,0.],[-.06,.06,0.]]))

    def score(self,z,meta):
        start=z@self.base
        if self.arm=="global":
            weights=(self.base.log()+.7*self.mix.tanh()).softmax(-1).expand_as(z)
        else:
            signed=torch.stack((z[:,0]-z[:,1],z[:,0]-z[:,2],z[:,1]-z[:,2]),1)
            context=torch.cat((z,meta[:,:2],signed),1).clip(-5,5)
            gate=self.net(context)
            if self.arm=="two_experts":
                expert_weights=(self.base.log()+.7*self.experts.tanh()).softmax(-1)
                mix=gate.sigmoid()
                weights=expert_weights[0]*mix+expert_weights[1]*(1-mix)
            else:
                change=.7*gate.tanh()+.4*self.mix.tanh()
                if self.arm=="near_cut":
                    change=change*torch.exp(-abs(start-self.cut)/.30)[:,None]
                weights=(self.base.log()+change).softmax(-1)
        return (z*weights).sum(1),weights

    def loss_score(self,scores):
        return scores*self.gain.clamp(-1,2).exp()+self.bias


def eval_out(model,z,meta):
    with torch.inference_mode():
        s,w=model.score(z,meta)
        return s.numpy(),w.numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("review","pool","train","whole","hybrid","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--extra-whole",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    av=json.loads(a.review.read_text())
    a.train=primary_training(a.train,av,a.out)
    cfg=json.loads((a.hybrid/"summary.json").read_text())
    cut0=cfg["budgets"]["0.05"]["hybrid_threshold"]
    (x,m),y,importance,held,fmt,verified=inputs(a,cfg["normalization"])
    val,test=[held[p][0] for p in ("val","test")]
    cal=fmt(held["val"][1])
    test_array=fmt(held["test"][1])
    base=np.array([r["logit"] for r in test])
    yes=np.array([bool(r["boxes"]) for r in test])
    assert np.array_equal(base>=cut0,yes)
    fixed=x@torch.tensor([.7,.2,.1])
    hard_p=torch.where((y==1)&(fixed>=cut0-.65)&(fixed<cut0+.10))[0]
    hard_n=torch.where((y==0)&(fixed>=cut0-.30))[0]
    assert len(hard_p)>30 and len(hard_n)>30
    report=dict(training_candidates=len(x),train_frames=round(float(importance.sum())),positive=int(y.sum()),
                hard_pool_positive=len(hard_p),hard_pool_negative=len(hard_n),verified=dict(verified),
                baseline=counts(test,yes),runs=[])
    print("Setup",json.dumps(report),flush=True)
    for seed in (42,43,44):
        for arm in ARMS:
            torch.manual_seed(seed)
            perm=torch.Generator().manual_seed(seed)
            sampler=torch.Generator().manual_seed(seed+400)
            model=Gate(arm,cut0)
            opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
            best=None
            for epoch in range(1,11):
                running=[]
                for batch in torch.randperm(len(x),generator=perm).split(128):
                    predicted,weights=model.score(x[batch],m[batch])
                    bce=binary_cross_entropy_with_logits(model.loss_score(predicted),y[batch],reduction="none")
                    loss=(bce*importance[batch]).mean()+.1*(weights-model.base).square().mean()
                    if arm=="directional_rank":
                        pi=hard_p[torch.randint(len(hard_p),(48,),generator=sampler)]
                        ni=hard_n[torch.randint(len(hard_n),(48,),generator=sampler)]
                        sp,_=model.score(x[pi],m[pi])
                        sn,_=model.score(x[ni],m[ni])
                        loss=loss+.15*softplus((sn-sp+.05)*4).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    running.append(loss.item())
                v,_=eval_out(model,*cal)
                h,neg,t=threshold(val,v)
                event=dict(seed=seed,arm=arm,epoch=epoch,val_hits=h,val_fp=-neg,loss=float(np.mean(running)))
                print("Epoch",json.dumps(event),flush=True)
                order=(h,neg,-epoch)
                if best is None or order>best[0]:
                    best=order,event,t,{k:v.detach().clone() for k,v in model.state_dict().items()}
            _,event,cut,state=best
            model.load_state_dict(state)
            score,weight=eval_out(model,*test_array)
            release=score>=cut
            res=dict(**event,threshold=cut,test=counts(test,release),vs_fixed=paired(test,release,yes),
                     hits_at_18_test_fp=diagnostic_at_cap(test,score,18),
                     weight_quantiles=np.quantile(weight,[.1,.5,.9],axis=0).tolist())
            report["runs"].append(res)
            print("Selected",json.dumps(res),flush=True)
            torch.save(state,a.out/f"{arm}-{seed}.pt")
            with (a.out/f"{arm}-{seed}.jsonl").open("w") as f:
                for row,s,emit in zip(test,score,release,strict=True):
                    f.write(json.dumps(dict(id=row["id"],label=row["label"],iou=row["iou"],score=float(s),
                                            release=bool(emit)))+"\n")
    write(a.out/"summary.json",report)


if __name__=="__main__":
    main()
