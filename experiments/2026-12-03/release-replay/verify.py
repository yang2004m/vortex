"""Compare the independent replays, refresh the audit ledger and verify anonymized cards."""
import argparse
import base64
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile

from PIL import Image
from replay import write


def equivalent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equivalent(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return abs(a-b)<1e-9
    return a==b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("public",type=Path)
    p.add_argument("private",type=Path)
    args=p.parse_args()
    archive=args.private/"verified-replay.tar.gz"
    with tarfile.open(archive,"r:gz") as f:
        server=json.load(f.extractfile("summary.json"))
        for name in ("export.log","replay.log"):
            (args.public/("server-"+name)).write_bytes(f.extractfile(name).read())
    local=json.loads((args.public/"summary.json").read_text())
    assert equivalent(local,server), "CPU/server summary difference"
    key=json.loads((args.private/"coordinator-key.json").read_text())
    orders=[]
    for role in "AB":
        html=(args.private/f"review-{role}.html").read_text(encoding="utf8")
        deck=json.loads(re.search(r"const deck=(.*?),role=",html)[1])
        orders.append([r["case"] for r in deck])
        assert len(deck)==len(key) and set(orders[-1])=={r["case"] for r in key}
        for card in deck:
            assert set(card)=={"case","pics"} and len(card["pics"])==2
            for raw in card["pics"]:
                with Image.open(BytesIO(base64.b64decode(raw.split(",",1)[1],validate=True))) as im:
                    im.verify()
    assert orders[0]!=orders[1]
    delta=defaultdict(lambda:defaultdict(list))
    rows=[json.loads(l) for l in (args.private/"decisions.jsonl").read_text().splitlines()]
    ids={key:f"F{i:04d}" for i,key in enumerate(sorted({r["id"] for r in rows}),1)}
    times={key:f"T{i:03d}" for i,key in enumerate(sorted({r["capture"] for r in rows}),1)}
    with (args.public/"per-frame-decisions.jsonl").open("w",encoding="utf8") as out:
        for r in rows:
            public={k:v for k,v in r.items() if k not in {"id","capture","box"}}
            public.update(frame=ids[r["id"]],observation=times[r["capture"]])
            out.write(json.dumps(public,separators=(",",":"))+"\n")
    for r in rows:
        for arm,release in r["release"].items():
            if release==r["historical"]:
                continue
            event="good" if r["label"] and r["iou"]>=.5 else ("wrong_location" if r["label"] else "background")
            name=("added_" if release else "removed_")+event
            delta[f"fold{r['fold']}_{arm}"][name].append(r["id"])
    write(args.private/"changes-by-arm.json",delta)
    assert len(rows)==2*local["test_historical"]["frames"]
    for fold,part in local["folds"].items():
        for arm,result in part["arms"].items():
            group=delta[f"fold{fold}_{arm}"]
            for name,field in [("added_good","gained"),("removed_good","lost"),
                               ("added_background","new_fp"),("removed_background","removed_fp")]:
                assert len(group[name])==result["vs_historical"][field]
    result=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                all_cloud_local_values_agree=True,float_absolute_tolerance=1e-9,
                decisions=len(rows),review_cards_per_observer=len(key),verified_embedded_jpegs=4*len(key),
                both_case_sets_match=True,independent_orders=True,paired_flip_counts_match_ledger=True)
    write(args.public/"verification.json",result)
    print(result)


if __name__=="__main__":
    main()
