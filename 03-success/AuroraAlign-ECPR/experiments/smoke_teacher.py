import json
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P
from data.bundle import load_bundle
from models.qwen4b_teacher import Qwen4BTeacher
from prompts.teacher_prompts import prompt_for

p = P()
data = load_bundle(with_candidates=False)
man = data.man.set_index("image_id")
top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
iid = top[top.label == 1].image_id.iloc[0]
g = top[top.image_id == iid].sort_values("rank")
img = Image.open(man.loc[iid, "original_image"]).convert("RGB")
def crop(r):
    return img.crop((int(r.xmin), int(r.ymin), int(r.xmax), int(r.ymax)))
t0 = time.time()
t = Qwen4BTeacher.get()
print("load_s", round(time.time() - t0, 1), "mem_gb",
      round(__import__("torch").cuda.max_memory_allocated() / 1e9, 2))
r = t.compare(crop(g.iloc[0]), crop(g.iloc[1]), prompt_for("neutral"))
print(json.dumps(r, ensure_ascii=False)[:800])
print("text", r["text"][:500])
