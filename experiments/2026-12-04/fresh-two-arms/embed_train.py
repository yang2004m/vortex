"""Train a fresh image-to-image Qwen embedding adapter for five epochs."""
import argparse
import json
from pathlib import Path
import random

from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","config","gallery","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    items=json.loads(a.gallery.read_text())
    frames=read_frames(a.manifest)
    assert len(items)==240 and all(frames[x["id"]]["split"]=="train" for x in items)
    rng=random.Random(42)
    triplets=[]
    for q in items:
        date=frames[q["id"]]["date"]
        pos,neg=([r for r in items if (r["label"]==q["label"])==same and frames[r["id"]]["date"]!=date]
                 for same in (True,False))
        chosen=(q,rng.choice(pos),rng.choice(neg))
        record={"partition":"train"}
        for key,row in zip(("query","positive","negative"),chosen,strict=True):
            f=frames[row["id"]]
            record[key]={"image":str(f["path"]),"box":row["box"]}
            record[key+"_group"]=f["date"]
        triplets.append(record)
    a.output.mkdir(parents=True,exist_ok=True)
    dataset=a.output/"image-triplets.jsonl"
    with dataset.open("w") as f:
        for r in triplets:f.write(json.dumps(r)+"\n")
    cfg=configuration(a.config)
    args=argparse.Namespace(command="train-embedding",dataset=dataset,out=a.output/"embedding",
                            epochs=5,rank=4,lr=5e-5,grad_accum=8,micro_batch_size=2,seed=42,
                            save_every_epochs=1,save_every_steps=0,lr_schedule="cosine",
                            warmup_steps=10,min_lr=5e-6)
    print("Fresh BF16 embedding: 240 image triplets, 5 epochs, no adapter initialization",flush=True)
    train(args,cfg)


if __name__=="__main__":
    main()
