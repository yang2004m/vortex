"""Report both finished arms using identical candidates and a paired comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from replay import paired, write


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def at_most_false(rows, scores, cap):
    best = hits = false = 0
    order=sorted(zip(scores,rows,strict=True),key=lambda pair:-pair[0])
    for i,(score,r) in enumerate(order):
        hits+=bool(r["label"] and r["iou"]>=.5)
        false+=not r["label"]
        if i+1==len(order) or score!=order[i+1][0]:
            if false>cap:break
            best=hits
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    arms={}
    rows={}
    for name in ("retrieval","dynamic"):
        path=a.root/name
        arms[name]=json.loads((path/"summary.json").read_text())
        rows[name]=read(path/"test-decisions.jsonl")
        assert len(arms[name]["epochs"])==5 and len(rows[name])==741
        assert all(x["released"]==(x["score"]>=arms[name]["cutoff"]) for x in rows[name])
    a_rows,b_rows=rows["retrieval"],rows["dynamic"]
    for l,r in zip(a_rows,b_rows,strict=True):
        assert all(l[k]==r[k] for k in ("id","date","label","candidate","iou"))
    assert arms["retrieval"]["dino"]==arms["dynamic"]["dino"]
    scores={"retrieval":[r["score"] for r in a_rows],"dynamic":[r["score"] for r in b_rows],
            "dino":[r["candidate"]["score"] for r in a_rows]}
    s=dict(arms=arms,paired_dynamic_vs_retrieval=paired(a_rows,np.array([r["released"] for r in b_rows]),
                                                       np.array([r["released"] for r in a_rows])),
           posthoc_hit_caps={k:{cap:at_most_false(a_rows,values,cap) for cap in (13,18,21)}
                             for k,values in scores.items()})
    write(a.root/"comparison.json",s)
    print({k:{m:v["test"][m] for m in ("hits","fp","hits75")} for k,v in arms.items()})


if __name__=="__main__":
    main()
