"""Compare visual retrieval, Qwen alone, and Qwen with true or random references."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random

import numpy as np
import torch

from aurora_qwen.adapters import Embedder, Instruct, loaded, render_request
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.prompts import Request
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration
from probe import CHINESE, CLASSES, context


def retrieve(gallery, query, vectors, gvec, random_ref=False):
    sim=vectors @ gvec.T
    randomizer=random.Random(20261204)
    chosen=[]
    for row,scores in zip(query,sim,strict=True):
        matches=[]
        for label in ("vortex","other"):
            eligible=[i for i,r in enumerate(gallery)
                      if r["label"]==label and r["date"]!=row["date"] and r["capture"]!=row["capture"]]
            if random_ref:
                randomizer.shuffle(eligible)
            else:
                eligible.sort(key=lambda i:-scores[i])
            used=set()
            for i in eligible:
                if gallery[i]["date"] in used:
                    continue
                matches.append(dict(gallery[i],similarity=float(scores[i]),index=i))
                used.add(gallery[i]["date"])
                if len(used)==2:break
            assert len(used)==2
        randomizer.shuffle(matches)
        chosen.append(matches)
    return chosen


def classify(model,picture,box,order,refs,images):
    options="\n".join(f"{letter}：{CHINESE[name]}" for letter,name in zip("ABC",order,strict=True))
    question=("第一张是极光整图，第二张是候选附近的局部。候选框在整图上的像素坐标为 "
              f"{box}，坐标原点为左上角。只判读候选区域内的结构，周围区域用于追踪亮臂。"
              "请从下面三项中选一项，只回答 A、B 或 C。\n"+options)
    if refs:
        question+="\n后四张为其他观测的形态参照，类别依次为："+ "、".join(
            "涡旋" if r["label"]=="vortex" else "其他形态" for r in refs)+"。结合正反例，独立判断候选。"
    request=Request([picture,context(picture,box,.65),*images],
                    ["full","candidate",*["reference"]*len(images)],question,[],1)
    data,_=render_request(model.processor,request,model.cfg)
    tokens=[model.processor.tokenizer.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(t)==1 for t in tokens)
    with torch.inference_mode():
        logits=model.model(**data.to(model.model.device),use_cache=False).logits[0,-1].float()
    return dict(zip(order,logits[[t[0] for t in tokens]].softmax(0).cpu().tolist(),strict=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","config","embed","instruct","review","gallery","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    frames=read_frames(a.manifest)
    queries=json.loads(a.review.read_text())
    random.Random(42).shuffle(queries)
    gallery=json.loads(a.gallery.read_text())
    gallery_ids={r["id"] for r in gallery}
    assert all(frames[k]["split"]=="train" for k in gallery_ids)
    for r in gallery+queries:
        f=frames[r["id"]]
        r.update(date=f["date"],capture=f["capture"])
    cfg=configuration(a.config)
    cfg.models["embedding_batch_size"]=8
    def crops(rows):
        return [dict(image=context(open_rgb(frames[r["id"]]["path"]),r["box"],.20)) for r in rows]
    with loaded(lambda:Embedder(cfg,a.embed)) as encoder:
        gvec=[]
        for i in range(0,len(gallery),64):
            gvec.append(encoder.encode(crops(gallery[i:i+64]))[1])
            print(f"Gallery embeddings {min(i+64,len(gallery))}/{len(gallery)}",flush=True)
        qvec=encoder.encode(crops(queries))[1]
    near=retrieve(gallery,queries,qvec,np.concatenate(gvec))
    shuffled=retrieve(gallery,queries,qvec,np.concatenate(gvec),random_ref=True)
    orders=list(itertools.permutations(CLASSES))
    rows=[]
    with loaded(lambda:Instruct(cfg,a.instruct)) as model:
        for i,(q,nn,rr) in enumerate(zip(queries,near,shuffled,strict=True)):
            order=orders[i%len(orders)]
            evidence={variant:refs for variant,refs in (("instruct",[]),("retrieved",nn),("random_refs",rr))}
            pic=open_rgb(frames[q["id"]]["path"])
            scores={v:classify(model,pic,q["box"],order,refs,[e["image"] for e in crops(refs)])
                    for v,refs in evidence.items()}
            results={v:max(x,key=x.get) for v,x in scores.items()}
            margin=np.mean([r["similarity"] for r in nn if r["label"]=="vortex"])-np.mean(
                [r["similarity"] for r in nn if r["label"]=="other"])
            results["embedding"]="vortex" if margin>0 else "other"
            rows.append(dict(**q,split=frames[q["id"]]["split"],predictions=results,
                             embedding_margin=float(margin),conditional_choice_probabilities=scores,references=evidence))
            if (i+1)%8==0 or i+1==len(queries):
                print(f"Candidate judgments {i+1}/{len(queries)}",flush=True)
    variants=list(rows[0]["predictions"])
    summary={"gallery":dict(Counter(r["label"] for r in gallery)),"gallery_dates":len({r["date"] for r in gallery}),
             "gallery_provenance":dict(Counter(r["provenance"] for r in gallery))}
    for field,subset in (("overall",rows),("test",[r for r in rows if r["split"]=="test"])):
        summary[field]={v:{"correct":sum(r["predictions"][v]==r["human"] for r in subset),"n":len(subset),
                       "matrix":{c:dict(Counter(r["predictions"][v] for r in subset if r["human"]==c))
                                 for c in CLASSES}} for v in variants}
    summary["paired_vs_instruct"]={v:{"gained":sum(r["predictions"][v]==r["human"]!=r["predictions"]["instruct"] for r in rows),
                                      "lost":sum(r["predictions"]["instruct"]==r["human"]!=r["predictions"][v] for r in rows)}
                                    for v in ("retrieved","random_refs")}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (a.out/"predictions.jsonl").open("w",encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
