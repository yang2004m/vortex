"""Export pre-NMS DINO queries on each historical five-view route."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from aurora_qwen.adapters import Dino, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.geometry import five_views, pixel_box
from aurora_qwen.storage import open_rgb
from aurora_qwen.text_prompt_experiment import FIXED, configuration


def batch(detector, group):
    views = [five_views(im.size) for _,im in group]
    images = [im.crop(v.box) for (_,im),vs in zip(group,views,strict=True) for v in vs]
    phrases = [phrase for (phrase,_),vs in zip(group,views,strict=True) for _ in vs]
    args=detector.processor(images=images,text=phrases,padding=True,return_tensors="pt",
                            size={"shortest_edge":detector.side,"longest_edge":detector.side}).to(detector.device)
    with torch.inference_mode():
        output=detector.model(**args)
        p=output.logits.float().sigmoid().amax(dim=-1).cpu().numpy()
        b=output.pred_boxes.float().cpu().numpy()
    offset=0
    for vs in views:
        keep=[]
        for vi,v in enumerate(vs):
            w,h=v.size
            rect=b[offset+vi]
            xy=np.concatenate((rect[:,:2]-rect[:,2:]/2,rect[:,:2]+rect[:,2:]/2),axis=1)*[w,h,w,h]
            for j,(coords,score) in enumerate(zip(xy,p[offset+vi],strict=True)):
                if np.isfinite(coords).all() and np.isfinite(score):
                    px=pixel_box(coords.tolist(),v.size)
                    if px:
                        keep.append([*v.original(px),round(float(score),6),vi,j])
        offset+=len(vs)
        yield sorted(keep,key=lambda row:-row[4])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","config","dino","hybrid","ids","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    frames=read_frames(a.manifest)
    selected=set(json.loads(a.ids.read_text()))
    route={}
    for line in a.hybrid.read_text().splitlines():
        row=json.loads(line)
        if row["id"] in selected:
            route[row["id"]]=row["prompt"] if row["called_dynamic"] else None
    assert route.keys()==selected
    cfg=configuration(a.config)
    cfg.paths["dino"]=a.dino
    rows=list(route)
    with loaded(lambda:Dino(cfg)) as detector,gzip.open(a.out,"wt",encoding="utf8",compresslevel=3) as dst:
        for offset in range(0,len(rows),4):
            ids=rows[offset:offset+4]
            images=[open_rgb(frames[k]["path"]) for k in ids]
            fixed=list(batch(detector,[(FIXED,im) for im in images]))
            active=[(k,im) for k,im in zip(ids,images,strict=True) if route[k]]
            extras=dict(zip((k for k,_ in active),
                            batch(detector,[(route[k],im) for k,im in active]) if active else (),strict=True))
            for k,f in zip(ids,fixed,strict=True):
                dst.write(json.dumps(dict(id=k,fixed=f,dynamic=extras.get(k,[])),separators=(",",":"))+"\n")
            if offset%20==0 or offset+4>=len(rows):
                print(f"DINO raw query export {min(offset+4,len(rows))}/{len(rows)}",flush=True)


if __name__=="__main__":
    main()
