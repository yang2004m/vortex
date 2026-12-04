"""Extract the missing training-only whole-image features with the frozen BF16 model."""
import json
from pathlib import Path
import sys

import numpy as np

from qwen_grounded_prompt_complement import configuration, extract, read_frames


def main():
    cache, review_path, out = map(Path,sys.argv[1:])
    setup=json.loads((cache/"setup.json").read_text())
    with np.load(cache/"whole-features-train.npz",allow_pickle=False) as f:
        known=set(f["ids"].tolist())
    review=json.loads(review_path.read_text())
    frames=read_frames(Path(setup["manifest"]))
    target=[r for r in frames.values() if r["split"]=="train" and r["id"] not in known
            and r["id"] not in set(review["exclude"])]
    print("Missing whole-image training features",len(target),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    extract(configuration(Path(setup["config"])),Path(setup["adapter"]),{"missing":target},out,8)


if __name__=="__main__":
    main()
