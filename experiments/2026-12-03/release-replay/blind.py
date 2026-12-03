"""Create two independent offline packets from scored training proposals only."""
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw
from replay import capture, write


def pictures(root, row):
    path = root/"images"/row["id"]/"original.jpg"
    with Image.open(path) as image:
        im = image.convert("RGB")
    x1,y1,x2,y2 = row["box"]
    assert 0 <= x1 < x2 <= im.width and 0 <= y1 < y2 <= im.height
    margin = round(max(x2-x1,y2-y1)*.25)
    crop = im.crop((max(0,x1-margin),max(0,y1-margin),min(im.width,x2+margin),min(im.height,y2+margin)))
    ImageDraw.Draw(im).rectangle((x1,y1,x2,y2),outline="#00c4ff",width=2)
    def encode(image):
        buf = BytesIO()
        image.save(buf,"JPEG",quality=95)
        return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")
    return [encode(im),encode(crop)]


def selection(rows):
    rng = random.Random(20261203)
    groups = defaultdict(list)
    for row in rows:
        for proposal in row["proposals"]:
            groups[capture(row["id"])].append(dict(id=row["id"],label=row["label"],date=row["date"],**proposal))
    strata = {
        "high_scoring_background":lambda r:not r["label"] and r["passed"] and r["rank"]==1,
        "wrong_on_positive":lambda r:r["label"] and r["iou"]<.5,
        "correct_rejected":lambda r:r["label"] and r["iou"]>=.5 and not r["passed"] and r["rank"]==1,
        "correct_accepted":lambda r:r["label"] and r["iou"]>=.5 and r["passed"] and r["rank"]==1,
    }
    chosen, used, days = [], set(), Counter()
    for stratum, qualifies in strata.items():
        groups_ok = []
        for key, options in groups.items():
            if key in used:
                continue
            anchors = [r for r in options if qualifies(r)]
            if not anchors:
                continue
            anchor = rng.choice(anchors)
            if stratum == "wrong_on_positive":
                peers = [r for r in options if r["id"]==anchor["id"] and r["iou"]>=.5]
            else:
                peers = [r for r in options if r["id"]!=anchor["id"] and r["rank"]==1
                         and r["label"]==anchor["label"] and (not r["label"] or r["iou"]>=.5)]
            opposite = [r for r in peers if r["passed"] != anchor["passed"]]
            peer = rng.choice(opposite or peers) if peers else None
            groups_ok.append((key,anchor,peer,rng.random()))
        for _ in range(18):
            if not groups_ok:
                raise ValueError("Insufficient training observations for "+stratum)
            def priority(t):
                _, anchor, peer, luck = t
                return (peer is None, days[anchor["date"]], peer is None or peer["passed"]==anchor["passed"], luck)
            item = min(groups_ok,key=priority)
            groups_ok.remove(item)
            key,anchor,peer,_ = item
            days[anchor["date"]] += 1
            used.add(key)
            for role, r in (("anchor",anchor),("peer",peer)):
                if r:
                    chosen.append(dict(capture=key,stratum=stratum,role=role,**r))
    rng.shuffle(chosen)
    codes = rng.sample(range(100000,999999),len(chosen))
    return [dict(case=f"R{code}",**row) for code,row in zip(codes,chosen,strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","audit","data","private","public"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    audit=json.loads(args.audit.read_text())
    with gzip.open(args.archive,"rt",encoding="utf8") as f:
        rows=[json.loads(line) for line in f]
    dates={r["date"] for r in rows}
    assert dates==set(audit["train"]["dates"]) and len(rows)==audit["train"]["frames"]
    assert not dates.intersection(audit["test"]["dates"]+audit["val"]["dates"])
    chosen=selection(rows)
    args.private.mkdir(exist_ok=True,parents=True)
    write(args.private/"coordinator-key.json",chosen)
    cards=[dict(case=r["case"],pics=pictures(args.data,r)) for r in chosen]
    template=Path(__file__).with_name("packet.html").read_text(encoding="utf8")
    for k,role in enumerate(("A","B")):
        deck=list(cards)
        random.Random(73+k).shuffle(deck)
        key=hashlib.sha256("|".join(c["case"] for c in deck).encode()).hexdigest()[:16]
        html=template.replace("__DECK__",json.dumps(deck)).replace("__ROLE__",role).replace("__STAMP__",key)
        (args.private/f"review-{role}.html").write_text(html,encoding="utf8")
    anchors=[r for r in chosen if r["role"]=="anchor"]
    peers={r["capture"]:r for r in chosen if r["role"]=="peer"}
    report=dict(training_frames=len(rows),training_dates=len(dates),source_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                observations=len(anchors),cards=len(cards),sample_dates=len(set(r["date"] for r in chosen)),
                strata=dict(Counter(r["stratum"] for r in anchors)),
                paired_observations=len(peers),other_versions=sum(peers[r["capture"]]["id"]!=r["id"] for r in anchors if r["capture"] in peers),
                same_frame_alternate_boxes=sum(peers[r["capture"]]["id"]==r["id"] for r in anchors if r["capture"] in peers),
                completed_human_reviews_at_creation=0)
    write(args.public/"packet-summary.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
