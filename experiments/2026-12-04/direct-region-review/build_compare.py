"""Create a side-by-side local page using the historical decision ledger and raw DINO export."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote


def lines(p):
    return {r["id"]:r for r in map(json.loads,p.read_text(encoding="utf8").splitlines())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("old_page","top5","hybrid","raw","out"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    data=json.loads(re.search(r'id="payload"[^>]*>(.*?)</script>',a.old_page.read_text(encoding="utf8"),re.S)[1])
    pool=lines(a.top5)
    hybrid=lines(a.hybrid)
    counts=Counter()
    by_frame={}
    chunks=[]
    with gzip.open(a.raw,"rt",encoding="utf8") as raw:
        for line in raw:
            r=json.loads(line)
            assert r["id"] not in by_frame
            counts.update({route:len(r[route]) for route in ("fixed","dynamic")})
            by_frame[r["id"]]=set(tuple(c[:4]) for c in r["fixed"]),set(tuple(c[:4]) for c in r["dynamic"])
            chunks.append(r["id"]+"|"+base64.b64encode(gzip.compress(line.encode("utf8"),compresslevel=3)).decode("ascii"))
    cards=[]
    for c in data["cards"]:
        k=c["id"]
        row=hybrid[k]
        assert (a.out.parent/unquote(c["image"])).is_file()
        options={}
        for i,b in enumerate(pool[k]["candidates"]):
            options.setdefault(tuple(b["box"]),dict(id=f"historical:fixed:{i+1}",box=b["box"],score=b["score"],title=f"历史固定词 Top-{i+1}"))
        assert tuple(row["fixed"]["box"]) in options
        inspected=[row["fixed"]["box"]]
        if row["called_dynamic"] and row["dynamic"]:
            b=row["dynamic"]
            options.setdefault(tuple(b["box"]),dict(id="historical:dynamic:1",box=b["box"],score=b["score"],title="历史动态词首选"))
            inspected.append(b["box"])
        fixed,dynamic=by_frame[k]
        counts["raw_covers_historical_fixed_primary"]+=tuple(row["fixed"]["box"]) in fixed
        counts["raw_covers_historical_dynamic_primary"]+=len(inspected)>1 and tuple(inspected[1]) in dynamic
        counts["historical_dynamic_frames"]+=len(inspected)>1
        cards.append(dict(id=k,image=c["image"],truth=c["truth"]+c["prior"],selected=row["candidate"]["box"],
                          reviewed=inspected,released=bool(row["boxes"]),logit=row["logit"],candidates=list(options.values())))
    assert set(by_frame)=={r["id"] for r in cards} and len(cards)==350
    stamp=hashlib.sha256("|".join(r["id"] for r in cards).encode()).hexdigest()[:16]
    threshold=json.loads((a.hybrid.parent/"summary.json").read_text())["budgets"]["0.05"]["hybrid_threshold"]
    contents=Path(__file__).with_name("compare-template.html").read_text(encoding="utf8")
    answers=dict(cards=cards,threshold=threshold,stamp=stamp)
    a.out.write_text(contents.replace("__PAYLOAD__",json.dumps(answers,separators=(",",":")))
                     .replace("__RAW__","\n".join(chunks)),encoding="utf8")
    counts.update(total_frames=len(cards),historical_released=sum(r["released"] for r in cards))
    a.out.with_name("dino-qwen-comparison-summary.json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf8")
    print(dict(counts))


if __name__=="__main__":
    main()
