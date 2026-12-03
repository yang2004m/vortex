"""Export actual detector proposals and the frozen Qwen review logit on training dates."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "features", "head", "selection", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    state = torch.load(args.head, weights_only=True, map_location="cpu")
    threshold = json.loads(args.selection.read_text())["metrics"]["0.05"]["threshold"]
    with np.load(args.features, allow_pickle=False) as bank:
        logits = bank["vectors"] @ state["weight"].numpy().ravel() + state["bias"].item()
        scores = dict(zip(bank["ids"].tolist(), logits.tolist(), strict=True))
    frames = candidates = 0
    with args.pool.open() as src, gzip.open(args.output, "wt", encoding="utf8") as out:
        for line in src:
            row = json.loads(line)
            proposals = []
            for rank, item in enumerate(row["candidates"], 1):
                key = row["id"] + "|" + ",".join(map(str, item["box"]))
                if key in scores:
                    proposals.append(dict(box=item["box"], iou=item["iou"], rank=rank,
                                          local=scores[key], passed=scores[key] >= threshold))
            if not proposals or proposals[0]["rank"] != 1:
                raise ValueError("Unscored first proposal: " + row["id"])
            out.write(json.dumps(dict(id=row["id"], date=row["date"], label=row["label"],
                                      proposals=proposals)) + "\n")
            frames += 1
            candidates += len(proposals)
    print(f"Frozen local-head threshold={threshold:.9f}, frames={frames}, scored proposals={candidates}")


if __name__ == "__main__":
    main()
