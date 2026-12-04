"""Compare original, masked and repaired supervision on the same frozen Qwen features."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from replay import counts, paired, read_part, threshold, write


def key(frame, box):
    return frame + "|" + ",".join(map(str, box))


def load_bank(directory, split):
    with np.load(directory / f"features-{split}.npz", allow_pickle=False) as data:
        return dict(zip(data["ids"].tolist(), data["vectors"], strict=True))


def training(pool, bank, reviewed, excluded):
    records = {}
    for line in pool.read_text().splitlines():
        row = json.loads(line)
        if row["id"] in excluded:
            continue
        for c in row["candidates"]:
            ident = key(row["id"],c["box"])
            if ident in bank:
                records[ident] = float(row["label"] and c["iou"] >= .5)
    indices = {k:i for i,k in enumerate(records)}
    actions = {r["action"]: [] for r in reviewed}
    for r in reviewed:
        ident = key(r["id"],r["box"])
        assert records[ident] == 0
        actions[r["action"]].append(indices[ident])
    assert {k:len(v) for k,v in actions.items()} == {"positive":19,"negative":4,"mask":1}
    return np.stack([bank[k] for k in records]),np.array(list(records.values()), np.float32),actions


def predict(head, x):
    with torch.inference_mode():
        return head(x).flatten().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("review","pool","features","checkpoint","hybrid","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    review=json.loads(a.review.read_text())
    excluded=set(review["exclude"])
    assert len(excluded)==16
    x,y,ids=training(a.pool,load_bank(a.features,"train"),review["items"],excluded)
    device="cuda"
    send=lambda t:torch.as_tensor(t,device=device)
    x,y=send(x),send(y)
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    old=torch.nn.Linear(x.shape[1],1,device=device)
    old.load_state_dict(state)
    setup=json.loads((a.hybrid/"summary.json").read_text())
    scale=setup["budgets"]["0.05"]["weights"][0]/setup["normalization"]["std"][0]
    rows, vectors, logits, fusion = {},{},{},{}
    for part in ("val","test"):
        rows[part]=read_part(a.hybrid/f"{part}-0.05-hybrid.jsonl")
        cache=load_bank(a.features,part)
        assert not {r["id"] for r in rows[part]} & (excluded|{r["id"] for r in review["items"]})
        vectors[part]=send(np.stack([cache[key(r["id"],r["candidate"]["box"])] for r in rows[part]]))
        logits[part]=predict(old,vectors[part])
        fusion[part]=np.array([r["logit"] for r in rows[part]])
    original=np.array([bool(r["boxes"]) for r in rows["test"]])
    def measured(scores, cut):
        return counts(rows["test"],scores>=cut)
    def same_fp(scores):
        rank=np.argsort(-scores)
        rows_test=rows["test"]
        misses=np.asarray([not rows_test[i]["label"] for i in rank]).cumsum()
        good=np.asarray([rows_test[i]["label"] and rows_test[i]["iou"]>=.5 for i in rank]).cumsum()
        endpoints=np.r_[scores[rank][1:]!=scores[rank][:-1],True]
        acceptable=(misses<=18)&endpoints
        return int(good[acceptable].max()) if acceptable.any() else 0
    summary=dict(records=len(x),original_positives=int(y.sum()),excluded_frames=len(excluded),
                 review_counts={k:len(v) for k,v in ids.items()},
                 review_sha256=hashlib.sha256(a.review.read_bytes()).hexdigest(),
                 historic=counts(rows["test"],original),runs=[])
    print("Setup",json.dumps(summary),flush=True)
    for seed in (42,43,44):
        decisions={}
        for arm in ("A_original","B_masked","C_repaired"):
            weight=torch.ones_like(y)
            targets=y.clone()
            if arm=="B_masked":
                weight[ids["positive"]+ids["mask"]]=0
            if arm=="C_repaired":
                weight[ids["mask"]]=0
                targets[ids["positive"]]=1
            head=torch.nn.Linear(x.shape[1],1,device=device)
            head.load_state_dict(state)
            opt=torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
            rng=torch.Generator(device=device).manual_seed(seed)
            best=None
            for epoch in range(1,6):
                losses=[]
                for ix in torch.randperm(len(x),device=device,generator=rng).split(128):
                    bce=binary_cross_entropy_with_logits(head(x[ix]).flatten(),targets[ix],reduction="none")
                    loss=(bce*weight[ix]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                scores={part:fusion[part]+scale*(predict(head,vectors[part])-logits[part]) for part in rows}
                hits, neg, cut=threshold(rows["val"],scores["val"])
                print("Epoch",json.dumps(dict(seed=seed,arm=arm,epoch=epoch,mean_loss=float(np.mean(losses)),
                                             val_hits=hits,val_fp=-neg,threshold=cut)),flush=True)
                rank=(hits,neg,-epoch)
                if best is None or rank>best[0]:
                    best=(rank,cut,scores["test"],{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
            rank,t,selected,winner=best
            test_cut=selected>=t
            result=dict(seed=seed,arm=arm,epoch=-rank[2],threshold=t,val_hits=rank[0],val_fp=-rank[1],
                        test=measured(selected,t),epoch5=measured(scores["test"],cut),
                        posthoc_hits_at_18_fp=same_fp(selected),vs_historic=paired(rows["test"],test_cut,original))
            if decisions:
                result["vs_controls"]={name:paired(rows["test"],test_cut,pred) for name,pred in decisions.items()}
            decisions[arm]=test_cut
            summary["runs"].append(result)
            print("Selected",json.dumps(result),flush=True)
            torch.save(winner,a.output/f"{seed}-{arm}.pt")
            with (a.output/f"{seed}-{arm}-test.jsonl").open("w") as f:
                for r,s,emit in zip(rows["test"],selected,test_cut,strict=True):
                    f.write(json.dumps({"id":r["id"],"label":r["label"],"iou":r["iou"],
                                        "score":float(s),"released":bool(emit)})+"\n")
    write(a.output/"summary.json",summary)


if __name__=="__main__":
    main()
