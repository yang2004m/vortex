"""Fit global and candidate-dependent fusion while freezing candidate selection."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from replay import counts, paired, read_part, threshold, write


def unpack(c, local, whole):
    x1,y1,x2,y2 = c["box"]
    return [local,c["score"],whole], [np.log(max((x2-x1)*(y2-y1),1)/440**2),
                                     float(c["view"]=="full")]


def inputs(args, baseline):
    with np.load(args.whole/"whole-image-heads.npz",allow_pickle=False) as f:
        head={k:f[f"frame-{k}"] for k in ("mean","scale","weight","bias")}
    def whole_scores(part):
        with np.load(args.whole/f"whole-features-{part}.npz",allow_pickle=False) as f:
            scores=((f["features"]-head["mean"])/head["scale"])@head["weight"]+head["bias"]
            return dict(zip(f["ids"].tolist(),scores.tolist(),strict=True))
    review=json.loads(args.review.read_text())
    actions={(x["id"],tuple(x["box"])):x["action"] for x in review["items"]}
    excluded=set(review["exclude"])
    whole=whole_scores("train")
    if args.extra_whole is not None:
        with np.load(args.extra_whole,allow_pickle=False) as f:
            scores=((f["features"]-head["mean"])/head["scale"])@head["weight"]+head["bias"]
            extra=dict(zip(f["ids"].tolist(),scores.tolist(),strict=True))
            assert not extra.keys() & whole.keys()
            whole.update(extra)
    geometry={r["id"]:{tuple(c["box"]):c for c in r["candidates"]}
              for r in map(json.loads,args.pool.read_text().splitlines())}
    train, labels, importance, dates = [],[],[],set()
    verified=Counter()
    with gzip.open(args.train,"rt",encoding="utf8") as stream:
        for row in map(json.loads,stream):
            if row["id"] in excluded:
                continue
            dates.add(row["date"])
            candidates=[]
            for c in row["proposals"]:
                box=tuple(c["box"])
                action=actions.get((row["id"],box))
                if action:
                    verified[action]+=1
                if action=="mask":
                    continue
                dino=geometry[row["id"]][box]
                value=unpack(dino,c["local"],whole[row["id"]])
                label=action=="positive" or (action is None and row["label"] and c["iou"]>=.5)
                candidates.append((value,label))
            for value,label in candidates:
                train.append(value)
                labels.append(bool(label))
                importance.append(1/len(candidates))
    assert dict(verified)=={"positive":19,"negative":4,"mask":1}, verified
    held={}
    for part in ("val","test"):
        rows=read_part(args.hybrid/f"{part}-0.05-hybrid.jsonl")
        assert not dates&{r["date"] for r in rows}
        whole=whole_scores(part)
        error=max(abs(whole[r["id"]]-r["whole_logit"]) for r in rows)
        assert error<1e-3, error
        held[part]=(rows,[unpack(r["candidate"],r["candidate"]["local_logit"],r["whole_logit"]) for r in rows])
    assert not {r["date"] for r in held["test"][0]}&{r["date"] for r in held["val"][0]}

    def format_data(values):
        raw, context = (np.asarray(v,dtype=np.float32) for v in zip(*values,strict=True))
        z=(raw-np.asarray(baseline["mean"]))/np.asarray(baseline["std"])
        difference=np.abs(z[:,[0,0,1]]-z[:,[1,2,2]])
        meta=np.column_stack((context[:,0]+4,context[:,1],difference)).clip(-5,5)
        return torch.from_numpy(z.astype("float32")),torch.from_numpy(meta.astype("float32"))
    return format_data(train),torch.tensor(labels,dtype=torch.float32),torch.tensor(importance),held,format_data,verified


class Fusion(nn.Module):
    def __init__(self, dynamic):
        super().__init__()
        self.global_mix=nn.Parameter(torch.tensor([.7,.2,.1]).log())
        self.gain=nn.Parameter(torch.tensor(0.))
        self.bias=nn.Parameter(torch.tensor(0.))
        self.gate=nn.Sequential(nn.Linear(5,8),nn.Tanh(),nn.Linear(8,3)) if dynamic else None
        if self.gate is not None:
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def weights(self, meta):
        delta=.75*self.gate(meta).tanh() if self.gate is not None else 0.
        return (self.global_mix+delta).softmax(-1)

    def forward(self,z,meta):
        value=(self.weights(meta)*z).sum(1)
        return self.gain.clamp(-2,2).exp()*value+self.bias


def diagnostic_at_cap(rows, scores, cap):
    pairs=sorted(zip(scores,rows,strict=True),key=lambda x:-x[0])
    hits=fp=best=0
    for i,(score,r) in enumerate(pairs):
        hits+=bool(r["label"] and r["iou"]>=.5)
        fp+=not r["label"]
        if i+1==len(pairs) or pairs[i+1][0]!=score:
            if fp>cap:
                break
            best=hits
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("review","pool","train","whole","hybrid","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--extra-whole",type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    config=json.loads((a.hybrid/"summary.json").read_text())
    assert config["budgets"]["0.05"]["dynamic_penalty"]==0
    (x,m),y,importance,held,format_data,verified=inputs(a,config["normalization"])
    val,test=(held[k][0] for k in ("val","test"))
    eval_data={part:format_data(values) for part,(_,values) in held.items()}
    baseline=np.array([r["logit"] for r in test])
    base_release=np.array([bool(r["boxes"]) for r in test])
    base_cut=config["budgets"]["0.05"]["hybrid_threshold"]
    assert np.array_equal(base_release,baseline>=base_cut)
    output=dict(train_frames=round(float(importance.sum())),candidate_count=len(x),train_positive=int(y.sum()),
                review_used=dict(verified),baseline=counts(test,base_release),baseline_threshold=base_cut,runs=[])
    print("Setup",json.dumps(output),flush=True)
    for seed in (42,43,44):
        last={}
        for arm in ("B_global","C_dynamic"):
            torch.manual_seed(seed)
            rng=torch.Generator().manual_seed(seed)
            model=Fusion(arm=="C_dynamic")
            opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
            best=None
            for epoch in range(1,13):
                losses=[]
                for ii in torch.randperm(len(x),generator=rng).split(128):
                    pred=model(x[ii],m[ii])
                    loss=(binary_cross_entropy_with_logits(pred,y[ii],reduction="none")*importance[ii]).mean()
                    weight_center=torch.tensor([.7,.2,.1])
                    loss=loss+.05*(model.weights(m[ii])-weight_center).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                with torch.inference_mode():
                    valid=model(*eval_data["val"]).numpy()
                hits,neg,cut=threshold(val,valid)
                rank=(hits,neg,-epoch)
                print("Epoch",json.dumps(dict(seed=seed,arm=arm,epoch=epoch,val_hits=hits,val_fp=-neg,
                                              loss=float(np.mean(losses)))),flush=True)
                if best is None or rank>best[0]:
                    best=rank,cut,{k:v.detach().clone() for k,v in model.state_dict().items()}
            rank,cut,state=best
            model.load_state_dict(state)
            with torch.inference_mode():
                scores=model(*eval_data["test"]).numpy()
                weights=model.weights(eval_data["test"][1]).numpy()
            emitted=scores>=cut
            record=dict(seed=seed,arm=arm,epoch=-rank[2],threshold=cut,val_hits=rank[0],val_fp=-rank[1],
                        test=counts(test,emitted),vs_original=paired(test,emitted,base_release),
                        weights_q10_median_q90=np.quantile(weights.reshape(-1,3),[.1,.5,.9],axis=0).tolist(),
                        reference_curve={str(k):diagnostic_at_cap(test,scores,k) for k in (13,18,21)})
            if last:
                record["vs_global"]=paired(test,emitted,last["release"])
            last["release"]=emitted
            output["runs"].append(record)
            print("Selected",json.dumps(record),flush=True)
            torch.save(state,a.out/f"{arm}-{seed}.pt")
            with (a.out/f"{arm}-{seed}.jsonl").open("w") as f:
                for row,s,release in zip(test,scores,emitted,strict=True):
                    f.write(json.dumps(dict(id=row["id"],label=row["label"],iou=row["iou"],
                                            score=float(s),released=bool(release)))+"\n")
    output["baseline_curve"]={str(n):diagnostic_at_cap(test,baseline,n) for n in (13,18,21)}
    write(a.out/"summary.json",output)


if __name__=="__main__":
    main()
