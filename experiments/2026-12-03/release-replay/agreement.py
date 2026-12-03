"""Analyze completed independent forms. A coordinator must separately verify physical correspondence."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random

from replay import write


def accepted(path,role,cases):
    form=json.loads(path.read_text(encoding="utf-8-sig"))
    ordered=list(cases)
    random.Random(73+("A","B").index(role)).shuffle(ordered)
    stamp=hashlib.sha256("|".join(ordered).encode()).hexdigest()[:16]
    if form["role"]!=role or form["packet"]!="aurora-review-"+stamp or set(form["records"])!=set(cases):
        raise ValueError(f"Expect complete packet {role} with its original identifiers")
    for case,row in form["records"].items():
        if row.get("decision") not in {"supports","other","uncertain"}:
            raise ValueError(f"Unfinished judgement in {role}: {case}")
    return form["records"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("key","form_a","form_b","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    cases=json.loads(args.key.read_text(encoding="utf8"))
    ids=[r["case"] for r in cases]
    a,b=(accepted(path,role,ids) for path,role in [(args.form_a,"A"),(args.form_b,"B")])
    joint=Counter((a[i]["decision"],b[i]["decision"]) for i in ids)
    n=len(ids)
    obs=sum(v for (left,right),v in joint.items() if left==right)/n
    marg=[Counter(book[i]["decision"] for i in ids) for book in (a,b)]
    chance=sum(marg[0][k]*marg[1][k] for k in marg[0])/n**2
    groups=defaultdict(list)
    for r in cases:
        groups[r["capture"]].append(r)
    queue, clear = [], []
    for key,rows in groups.items():
        if (len(rows)==2 and rows[0]["id"]!=rows[1]["id"] and
            all(book[r["case"]]["decision"]=="supports" for book in (a,b) for r in rows)):
            pair=dict(capture=key,cases=[r["case"] for r in rows])
            queue.append(pair)
            if all(book[r["case"]].get("visible")=="clear" for book in (a,b) for r in rows):
                clear.append(pair)
    write(args.out,dict(cards=n,agreement=obs,kappa=(obs-chance)/(1-chance) if chance<1 else None,
                         joint={f"{left}/{right}":v for (left,right),v in joint.items()},
                         double_support_pairs_for_geometry_confirmation=queue,
                         double_clear_pairs_for_geometry_confirmation=clear))


if __name__=="__main__":
    main()
