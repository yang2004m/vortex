"""Probe fixed Qwen on the same region with ordinary and wider context."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random

import torch

from aurora_qwen.adapters import Instruct, loaded, render_request
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.prompts import Request
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration


CLASSES=("vortex","other","uncertain")
CHINESE={"vortex":"可辨认的涡旋亮弧，有局部亮带回卷证据",
         "other":"可辨认的其他形态，例如普通弯折、交叉或并行亮带",
         "uncertain":"证据不足，关键结构看不清或形态拿不准"}


def context(image,box,margin):
    x1,y1,x2,y2=box
    dx,dy=round((x2-x1)*margin),round((y2-y1)*margin)
    return image.crop((max(x1-dx,0),max(y1-dy,0),min(x2+dx,image.width),min(y2+dy,image.height)))


def model_input(model,picture,box,margin,order):
    options="\n".join(f"{letter}：{CHINESE[name]}" for letter,name in zip("ABC",order,strict=True))
    question=("第一张是极光整图，第二张是候选附近的局部。候选框在整图上的像素坐标为 "
              f"{box}，坐标原点为左上角。只判读候选区域内的结构，周围区域用于追踪亮臂。"
              "请从下面三项中选一项，只回答 A、B 或 C。\n"+options)
    request=Request([picture,context(picture,box,margin)],["full","candidate"],question,[],1)
    packed,_=render_request(model.processor,request,model.cfg)
    with torch.inference_mode():
        logits=model.model(**packed.to(model.model.device),use_cache=False).logits[0,-1].float()
    token_ids=[model.processor.tokenizer.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(t)==1 for t in token_ids)
    return dict(zip(order,logits[[x[0] for x in token_ids]].softmax(0).cpu().tolist(),strict=True))


def measure(rows):
    return {mode:{"n":len(rows),"correct":sum(r["predictions"][mode]["label"]==r["human"] for r in rows),
                  "matrix":{human:dict(Counter(r["predictions"][mode]["label"] for r in rows if r["human"]==human))
                            for human in CLASSES}}
            for mode in ("standard","wide")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","config","adapter","review","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    frames=read_frames(args.manifest)
    queue=json.loads(args.review.read_text())
    orders=list(itertools.permutations(CLASSES))
    # Use a label-balanced cyclic mapping; preserve the mapping across both visual inputs.
    random.Random(42).shuffle(queue)
    rows=[]
    with loaded(lambda:Instruct(configuration(args.config),args.adapter)) as model:
        for i,row in enumerate(queue):
            frame=frames[row["id"]]
            picture=open_rgb(frame["path"])
            order=orders[i%len(orders)]
            predictions={}
            for mode,margin in (("standard",.20),("wide",.65)):
                probs=model_input(model,picture,row["box"],margin,order)
                predictions[mode]={"label":max(probs,key=probs.get),"conditional_choice_probabilities":probs}
            result={**row,"split":frame["split"],"order":order,"predictions":predictions}
            rows.append(result)
            print(json.dumps(result,ensure_ascii=False),flush=True)
    with (args.out/"predictions.jsonl").open("w",encoding="utf8") as dst:
        for row in rows:
            dst.write(json.dumps(row,ensure_ascii=False)+"\n")
    summary={"overall":measure(rows),
             "by_source":{s:measure([r for r in rows if r["source"]==s]) for s in sorted({r["source"] for r in rows})},
             "by_split":{s:measure([r for r in rows if r["split"]==s]) for s in sorted({r["split"] for r in rows})},
             "standard_wrong_wide_right":sum(r["predictions"]["standard"]["label"]!=r["human"]==r["predictions"]["wide"]["label"] for r in rows),
             "standard_right_wide_wrong":sum(r["predictions"]["standard"]["label"]==r["human"]!=r["predictions"]["wide"]["label"] for r in rows)}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
