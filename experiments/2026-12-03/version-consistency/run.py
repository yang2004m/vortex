"""Matched frozen-feature pilot with manually confirmed cross-version pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from replay import counts, paired, read_part, threshold, write


def box_key(frame, box):
    return frame + "|" + ",".join(map(str, box))


def bank(root, part):
    with np.load(root / f"features-{part}.npz", allow_pickle=False) as src:
        return dict(zip(src["ids"].tolist(), src["vectors"], strict=True))


def train_data(pool, features, excluded, hold_dates, pairs):
    records = {}
    for line in pool.read_text().splitlines():
        r = json.loads(line)
        if r["date"] in hold_dates or r["id"] in excluded:
            continue
        for c in r["candidates"]:
            key = box_key(r["id"], c["box"])
            if key in features:
                records[key] = float(r["label"] and c["iou"] >= .5)
    index = {key:i for i,key in enumerate(records)}
    pair_idx = [[index[k] for k in p] for p in pairs]
    assert all(list(records.values())[j] == 1. for p in pair_idx for j in p)
    return np.stack([features[k] for k in records]), np.array(list(records.values()), dtype=np.float32), pair_idx


def fit(x, y, pair_idx, state, seed, strength):
    device = x.device
    rng = torch.Generator(device=device).manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], 1, device=device)
    head.load_state_dict(state)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=.01)
    for epoch in range(1, 6):
        total, bces, gaps = [], [], []
        for indices in torch.randperm(len(x), device=device, generator=rng).split(128):
            scores = head(x[indices]).flatten()
            bce = binary_cross_entropy_with_logits(scores,y[indices])
            logits = head(x[pair_idx]).squeeze(-1)
            gap = (logits[:,0] - logits[:,1]).square().mean()
            loss = bce + strength*gap
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.append(loss.item())
            bces.append(bce.item())
            gaps.append(gap.item())
        yield epoch, head, [float(np.mean(v)) for v in (total,bces,gaps)]


def infer(head, x):
    with torch.inference_mode():
        return head(x).squeeze(-1).cpu().numpy()


def pair_metrics(actual, cut):
    both = actual >= cut
    return dict(n=len(actual), gap=float(abs(np.diff(actual, axis=1)).mean()),
                both=int(both.all(axis=1).sum()), neither=int((~both).all(axis=1).sum()),
                discordant=int((both[:,0]!=both[:,1]).sum()), mean_score=float(actual.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "pool", "feature_dir", "head", "selection", "hybrid", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    review = json.loads(args.review.read_text(encoding="utf8"))
    confirmed = [r for r in review["pairs"] if r["decision"] == "same"]
    assert len(confirmed)==36 and len({r["date"] for r in confirmed})==36
    random.Random(42).shuffle(confirmed)
    hold, train = confirmed[:12], confirmed[12:]
    hold_dates = {r["date"] for r in hold}
    excluded = {r["candidates"][0]["id"] for r in review["negative"] if r["decision"]=="vortex_in_box"}
    assert len(excluded)==16
    keys = lambda r: [box_key(c["id"],c["box"]) for c in r["candidates"]]
    features = bank(args.feature_dir,"train")
    x,y,indices = train_data(args.pool,features,excluded,hold_dates,[keys(r) for r in train])
    assert len(indices)==24 and len({i for pair in indices for i in pair})==48
    device = torch.device("cuda")
    send = lambda a: torch.as_tensor(a,device=device)
    x,y,indices = send(x),send(y),send(indices)
    hold_x = send(np.array([[features[k] for k in keys(r)] for r in hold]))
    del features
    state = torch.load(args.head,map_location="cpu",weights_only=True)
    old = torch.nn.Linear(x.shape[1],1,device=device)
    old.load_state_dict(state)
    hold_cut = json.loads(args.selection.read_text())["metrics"]["0.05"]["threshold"]
    settings = json.loads((args.hybrid/"summary.json").read_text())
    lambda_local = settings["budgets"]["0.05"]["weights"][0]/settings["normalization"]["std"][0]
    frames, vectors, stored, old_logits = {},{},{},{}
    for part in ("val","test"):
        rows = read_part(args.hybrid/f"{part}-0.05-hybrid.jsonl")
        assert not {r["date"] for r in rows} & {r["date"] for r in confirmed}
        features = bank(args.feature_dir,part)
        frames[part] = rows
        vectors[part] = send(np.stack([features[box_key(r["id"],r["candidate"]["box"])] for r in rows]))
        old_logits[part] = infer(old,vectors[part])
        stored[part] = np.asarray([r["logit"] for r in rows])
    def scores(head):
        return {p:stored[p]+lambda_local*(infer(head,vectors[p])-old_logits[p]) for p in frames}
    reference = np.array([bool(r["boxes"]) for r in frames["test"]])
    def matched_test_diagnostic(scores_test, cap=18):
        # Diagnostic only. The cutoff looks at the reused test labels.
        rows=frames["test"]
        ordered=sorted(zip(scores_test,rows),key=lambda pair:pair[0],reverse=True)
        hits=fp=best=0
        for i,(score,row) in enumerate(ordered):
            hits+=bool(row["label"] and row["iou"]>=.5)
            fp+=not row["label"]
            if i+1==len(ordered) or ordered[i+1][0]!=score:
                if fp>cap:
                    return best
                best=hits
        return hits

    results = dict(review_sha256=hashlib.sha256(args.review.read_bytes()).hexdigest(), train_records=len(x),
                   train_positive_records=int(y.sum()), exclusion_count=len(excluded), fit_pairs=len(train),
                   held_pairs=len(hold), held_dates=sorted(hold_dates), lambda_local=lambda_local,
                   historical=counts(frames["test"],reference), held_old=pair_metrics(infer(old,hold_x),hold_cut), runs=[])
    local_val = np.array([r["candidate"]["local_logit"] for r in frames["val"]])
    results["held_old_recalibrated"]=pair_metrics(infer(old,hold_x),threshold(frames["val"],local_val)[2])
    print("Setup",json.dumps(results),flush=True)
    predictions = {}
    for seed in (42,43,44):
        for name,strength in (("bce",0.),("bce_consistency",.10)):
            best = None
            for epoch,head,losses in fit(x,y,indices,state,seed,strength):
                s = scores(head)
                h,neg,t = threshold(frames["val"],s["val"])
                local_cut=threshold(frames["val"],local_val+infer(head,vectors["val"])-old_logits["val"])[2]
                event=dict(seed=seed,arm=name,epoch=epoch,losses=losses,val_hits=h,val_fp=-neg,
                           held_recalibrated=pair_metrics(infer(head,hold_x),local_cut))
                print("Epoch",json.dumps(event),flush=True)
                rank=(h,neg,-epoch)
                if best is None or rank>best[0]:
                    best=(rank,event,s,t,infer(head,hold_x),{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
            last=dict(test=counts(frames["test"],s["test"]>=t),held_recalibrated=event["held_recalibrated"])
            _,event,s,t,held,winner=best
            torch.save(winner,args.output/f"{seed}-{name}.pt")
            release = s["test"]>=t
            record=dict(**event,threshold=t,test=counts(frames["test"],release),
                        held=pair_metrics(held,hold_cut),vs_historical=paired(frames["test"],release,reference),
                        fixed_epoch_5=last,posthoc_hits_at_most_18_test_fp=matched_test_diagnostic(s["test"]))
            if name=="bce":
                predictions[seed]=release
            else:
                record["vs_matched_bce"]=paired(frames["test"],release,predictions[seed])
            results["runs"].append(record)
            print("Selected",json.dumps(record),flush=True)
            with (args.output/f"{seed}-{name}-test.jsonl").open("w") as dst:
                for row, score, emit in zip(frames["test"],s["test"],release,strict=True):
                    dst.write(json.dumps(dict(id=row["id"],date=row["date"],label=row["label"],
                                              box=row["candidate"]["box"],iou=row["iou"],
                                              score=float(score),released=bool(emit)))+"\n")
    write(args.output/"summary.json",results)


if __name__ == "__main__":
    main()
