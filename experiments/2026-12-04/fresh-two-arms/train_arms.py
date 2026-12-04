"""Fresh retrieval-conditioned and dynamic-fusion Qwen region verifiers."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aurora_qwen.adapters import Embedder, Instruct, loaded, render_request
from aurora_qwen.checkpoints import read_checkpoint
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.prompts import Request
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import _setup_lora
from replay import counts, paired, threshold, write


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def crop(image,box,margin):
    x1,y1,x2,y2=box
    dx,dy=round((x2-x1)*margin),round((y2-y1)*margin)
    return image.crop((max(0,x1-dx),max(0,y1-dy),min(image.width,x2+dx),min(image.height,y2+dy)))


def records(a,frames):
    review=json.loads(a.review.read_text())
    corrected={(r["id"],tuple(r["box"])):r["action"] for r in review["items"]}
    excluded=set(review["exclude"])
    rng=random.Random(42)
    train=[]
    audit=Counter()
    reviewed=[]
    optional={0:[],1:[]}
    for r in lines(a.train_pool):
        assert frames[r["id"]]["split"]=="train"
        if r["id"] in excluded:continue
        for i,c in enumerate(r["candidates"]):
            action=corrected.get((r["id"],tuple(c["box"])))
            if action:
                audit[action]+=1
                if action!="mask":
                    reviewed.append(dict(id=r["id"],label=r["label"],candidate=c,iou=c["iou"],
                                         target=int(action=="positive"),reviewed=True))
            elif i==0 and (not r["label"] or c["iou"]>=.5):
                target=int(bool(r["label"]))
                optional[target].append(dict(id=r["id"],label=r["label"],candidate=c,iou=c["iou"],
                                             target=target,reviewed=False))
    assert audit=={"positive":19,"negative":4,"mask":1},audit
    train.extend(reviewed)
    for label,pool in optional.items():
        rng.shuffle(pool)
        seen=set()
        for r in pool:
            if sum(t["target"]==label for t in train) >= a.train_per_class:break
            capture=frames[r["id"]]["capture"]
            if capture in seen:continue
            seen.add(capture)
            train.append(r)
    assert len(train)==2*a.train_per_class
    held={}
    for part in ("val","test"):
        held[part]=[dict(id=r["id"],label=r["label"],candidate=r["candidates"][0],
                         iou=r["candidates"][0]["iou"],date=r["date"]) for r in lines(a.held_pool/f"{part}-top5.jsonl")]
        assert all(frames[r["id"]]["split"]==part for r in held[part])
    return train,held


def refs_for_all(cfg,a,frames,train,held):
    cached=a.output/"references.json"
    if cached.is_file():return json.loads(cached.read_text())
    gallery=json.loads(a.gallery.read_text())
    assert all(frames[r["id"]]["split"]=="train" for r in gallery)
    ckpt=read_checkpoint(a.output/"embedding")
    queries=[dict(id=r["id"],box=r["candidate"]["box"]) for r in train+held["val"]+held["test"]]
    def images(rows):
        return [dict(image=crop(open_rgb(frames[r["id"]]["path"]),r["box"],0)) for r in rows]
    def enc(encoder,rows):
        result=[]
        for i in range(0,len(rows),64):
            result.append(encoder.encode(images(rows[i:i+64]))[1])
        return np.concatenate(result)
    cfg.models["embedding_batch_size"]=8
    with loaded(lambda:Embedder(cfg,ckpt.directory/"adapter")) as encoder:
        gallery_vec=enc(encoder,gallery)
        queries_vec=enc(encoder,queries)
    refs={}
    for r,scores in zip(queries,queries_vec@gallery_vec.T,strict=True):
        f=frames[r["id"]]
        candidates=[]
        for label in ("vortex","other"):
            eligible=[i for i,g in enumerate(gallery) if g["label"]==label and frames[g["id"]]["date"]!=f["date"]
                      and frames[g["id"]]["capture"]!=f["capture"]]
            winner=max(eligible,key=lambda i:scores[i])
            candidates.append(gallery[winner])
        refs[record_key(r["id"],r["box"])]=candidates
    write(cached,refs)
    return refs


def record_key(frame,box):
    return frame+"|"+",".join(map(str,box))


class Heads(nn.Module):
    def __init__(self,dim,dynamic):
        super().__init__()
        self.local=nn.Linear(dim,1)
        if dynamic:
            self.whole=nn.Linear(dim,1)
            self.gate=nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,3))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
            self.register_buffer("prior",torch.tensor([.7,.2,.1]))

    def forward(self,local,whole,dino):
        q=self.local(local).flatten()
        if whole is None:return q,None,None,None
        g=self.whole(whole).flatten()
        z=torch.stack((q,(dino-.24)/.09,g),dim=1)
        margin=torch.stack((z[:,0]-z[:,1],z[:,0]-z[:,2],z[:,1]-z[:,2]),1)
        weights=(self.prior.log()+.75*self.gate(torch.cat((z,margin),dim=1).clip(-6,6)).tanh()).softmax(-1)
        return (weights*z).sum(1),q,g,weights


def train_arm(a,frames,train,held,refs,cfg,arm):
    root=a.output/arm
    root.mkdir(exist_ok=True)
    torch.manual_seed(42)
    dynamic=arm=="dynamic"
    micro=a.micro_batch
    with loaded(lambda:Instruct(cfg)) as wrapper:
        model,metadata=_setup_lora(wrapper.model,8,embedding=False)
        base=model.get_base_model()
        head=Heads(base.config.text_config.hidden_size,dynamic).to(base.device)
        opt=torch.optim.AdamW([{"params":[p for p in model.parameters() if p.requires_grad],"lr":2e-5},
                               {"params":head.parameters(),"lr":3e-4}],weight_decay=.01)
        write(root/"setup.json",dict(fresh=True,epochs=5,micro_batch=micro,train=len(train),
                                    positive=sum(r["target"] for r in train),adapter_parameters=metadata["parameter_count"]))

        @lru_cache(maxsize=2700)
        def prepare(frame,box,whole=False):
            im=open_rgb(frames[frame]["path"])
            if whole:
                req=Request([im],["full"],"判断整张极光图里有无局部回卷的涡旋亮弧。",[],1)
            else:
                pictures=[im,crop(im,box,.65)]
                text="结合整图和局部图，复核候选区域是否准确框住可辨认的极光涡旋亮弧。考虑回卷和与普通折返或交叉的区别。"
                if refs is not None:
                    examples=refs[record_key(frame,box)]
                    pictures.extend(crop(open_rgb(frames[r["id"]]["path"]),r["box"],0) for r in examples)
                    text+=" 后两张是来自其他日期的参考，依次为已标注的涡旋和其他形态。"
                req=Request(pictures,["full","candidate",*["reference"]*(len(pictures)-2)],text,[],1)
            return render_request(wrapper.processor,req,cfg)[0]

        def feature(rows,whole=False):
            items=[prepare(r["id"],() if whole else tuple(r["candidate"]["box"]),whole) for r in rows]
            lens=[x["input_ids"].shape[1] for x in items]
            pad=wrapper.processor.tokenizer.pad_token_id
            packed={k:torch.cat([F.pad(x[k],(max(lens)-l,0),value=pad if k=="input_ids" else 0)
                                 for x,l in zip(items,lens,strict=True)]) for k in ("input_ids","attention_mask")}
            packed.update({k:torch.cat([x[k] for x in items]) for k in ("pixel_values","image_grid_thw")})
            hv=base.model(**{k:v.to(base.device) for k,v in packed.items()},use_cache=False,return_dict=True).last_hidden_state[:,-1].float()
            return F.layer_norm(hv,(hv.shape[-1],))

        def forward(rows):
            local=feature(rows)
            whole=feature(rows,True) if dynamic else None
            dino=local.new_tensor([r["candidate"]["score"] for r in rows])
            return head(local,whole,dino)

        def predict(rows):
            model.eval()
            head.eval()
            values=[]
            with torch.inference_mode():
                for start in range(0,len(rows),8):
                    values.extend(forward(rows[start:start+8])[0].cpu().tolist())
            return np.asarray(values)

        meter=random.Random(42).sample(held["val"],192)
        stats=[]
        for epoch in range(1,6):
            cp=root/f"epoch-{epoch:02d}"
            if (cp/"complete.json").is_file():
                state=torch.load(cp/"state.pt",map_location=base.device,weights_only=True)
                from aurora_qwen.adapters import peft_module
                peft=peft_module()
                peft.set_peft_model_state_dict(model,peft.load_peft_weights(str(cp/"adapter"),device="cpu"))
                head.load_state_dict(state["head"]);opt.load_state_dict(state["optimizer"])
                stats.append(json.loads((cp/"complete.json").read_text()))
                continue
            model.train()
            head.train()
            order=random.Random(42+epoch).sample(train,len(train))
            started=time.monotonic()
            losses=[]
            for step,start in enumerate(range(0,len(order),8),1):
                group=order[start:start+8]
                opt.zero_grad(set_to_none=True)
                total=0.
                for i in range(0,len(group),micro):
                    batch=group[i:i+micro]
                    score,l,w,weights=forward(batch)
                    target=score.new_tensor([r["target"] for r in batch])
                    loss=F.binary_cross_entropy_with_logits(score,target,reduction="sum")
                    if dynamic:
                        loss=loss+.3*F.binary_cross_entropy_with_logits(l,target,reduction="sum")
                        loss=loss+.3*F.binary_cross_entropy_with_logits(w,w.new_tensor([r["label"] for r in batch]),reduction="sum")
                        loss=loss+.05*(weights-head.prior).square().sum()
                    loss=loss/len(group)
                    loss.backward()
                    total+=loss.item()
                steps=math.ceil(len(order)/8)
                progress=((epoch-1)*steps+step)/(5*steps)
                factor=.15+.85*(1+math.cos(math.pi*progress))/2
                factor*=min(1,((epoch-1)*steps+step)/10)
                for pg,initial in zip(opt.param_groups,(2e-5,3e-4),strict=True):pg["lr"]=initial*factor
                torch.nn.utils.clip_grad_norm_([p for pg in opt.param_groups for p in pg["params"]],1.,error_if_nonfinite=True)
                opt.step()
                losses.append(total)
                if step==1 or step%10==0 or step==steps:
                    print(arm,epoch,f"step {step}/{steps}",f"loss {total:.5f}",flush=True)
            values=predict(meter)
            cut=threshold(meter,values)[2]
            stats.append(dict(epoch=epoch,elapsed=time.monotonic()-started,mean_loss=float(np.mean(losses)),
                              validation_probe=counts(meter,values>=cut)))
            staging=cp.with_name(cp.name+".pending")
            staging.mkdir(exist_ok=True)
            model.save_pretrained(staging/"adapter",safe_serialization=True)
            torch.save(dict(head=head.state_dict(),optimizer=opt.state_dict()),staging/"state.pt")
            write(staging/"complete.json",stats[-1])
            staging.rename(cp)
            print("Completed",arm,json.dumps(stats[-1]),flush=True)
        valid,test=(predict(held[part]) for part in ("val","test"))
        cut=threshold(held["val"],valid)[2]
        dino_v,dino_t=([r["candidate"]["score"] for r in held[p]] for p in ("val","test"))
        dc=threshold(held["val"],np.asarray(dino_v))[2]
        baseline=np.asarray(dino_t)>=dc
        write(root/"summary.json",dict(epochs=stats,cutoff=cut,validation=counts(held["val"],valid>=cut),
                                     test=counts(held["test"],test>=cut),dino=counts(held["test"],baseline),
                                     comparison=paired(held["test"],test>=cut,baseline)))
        with (root/"test-decisions.jsonl").open("w") as f:
            for row,s,emit in zip(held["test"],test,test>=cut,strict=True):
                f.write(json.dumps(dict(**row,score=float(s),released=bool(emit)))+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","config","gallery","review","train_pool","held_pool","output"):p.add_argument(k,type=Path)
    p.add_argument("arm",choices=("retrieval","dynamic"))
    p.add_argument("--micro-batch",type=int,default=2,choices=(1,2,4,8))
    p.add_argument("--train-per-class",type=int,default=320)
    a=p.parse_args()
    frames=read_frames(a.manifest)
    train,held=records(a,frames)
    cfg=configuration(a.config)
    refs=refs_for_all(cfg,a,frames,train,held) if a.arm=="retrieval" else None
    train_arm(a,frames,train,held,refs,cfg,a.arm)


if __name__=="__main__":
    main()
