"""Cache local visual representations of every manually selected crop."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'Qwen_Model_Kit/examples'))
import torch
from qwen_core import load_embedder

INSTRUCTION="Represent the visible auroral ridge shape, including its winding, inward return and elongation."
REFERENCES=[
 ("V01","train1_image_kb/cases/T01/tight.png"),
 ("V01","image_vortex_additions/crops/I0173/tight.png"),
 ("V01","image_vortex_additions/crops/I0937/tight.png"),
 ("V02","image_vortex_additions/crops/I0072/tight.png"),
 ("V02","image_vortex_additions/crops/I0902/tight.png"),
 ("V02","train1_image_kb/cases/T02/tight.png"),
 ("V03","image_vortex_additions/crops/I0418/tight.png"),
 ("V03","image_vortex_additions/crops/I0208/tight.png"),
 ("V03","train1_image_kb/cases/T03/tight.png"),
 ("V03","image_vortex_additions/crops/I0117/tight.png"),
]

def prepared(path, transform=None):
 with Image.open(path) as f:
  image=f.convert("RGB")
 if transform is not None:
  image=image.transpose(transform)
 factor=160/max(image.size)
 return image.resize((max(16,round(image.width*factor)),max(16,round(image.height*factor))),Image.Resampling.BICUBIC)

def run():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--batch-size",type=int,default=24)
 args=parser.parse_args()
 inventory=json.loads((HERE/"inventory.json").read_text(encoding="utf8"))
 cache=HERE/"embeddings.npz"
 files=[r["crop"] for r in inventory]
 fingerprint=sha256(json.dumps([(r["case_id"],r["crop_sha256"]) for r in inventory]).encode()).hexdigest()
 if cache.is_file():
  with np.load(cache,allow_pickle=False) as f:
   if str(f["fingerprint"].item())==fingerprint:
    print("Existing visual representations match all source crops.",flush=True)
    return
 print("Loading local Qwen3-VL-Embedding-2B, 8-bit, offline.",flush=True)
 embedder=load_embedder(int8=True,max_pixels=160*160)
 entries=[(HERE/p,None) for p in files]
 labels=[]
 for label,filename in REFERENCES:
  for transform in (None,Image.Transpose.FLIP_LEFT_RIGHT,Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_270):
   entries.append((HERE.parent/filename,transform))
   labels.append(label)
 vectors=[]
 batch=args.batch_size
 offset=0
 start=time.perf_counter()
 while offset<len(entries):
  subset=entries[offset:offset+batch]
  images=[prepared(path,transform) for path,transform in subset]
  try:
   with torch.inference_mode():
    values=embedder.process([dict(image=image,instruction=INSTRUCTION) for image in images],normalize=True)
   vectors.extend(values.float().cpu().numpy())
   offset+=len(subset)
   del values
  except torch.cuda.OutOfMemoryError:
   torch.cuda.empty_cache()
   if batch<=2:raise
   batch=max(2,batch//2)
   print("Reducing GPU batch to",batch,flush=True)
   continue
  if offset%240<batch or offset==len(entries):
   print(f"Embedded {offset}/{len(entries)}, elapsed {time.perf_counter()-start:.1f}s",flush=True)
 vectors=np.asarray(vectors,np.float32)
 np.savez_compressed(cache,fingerprint=fingerprint,ids=np.array([r["case_id"] for r in inventory]),
                     vectors=vectors[:len(files)],reference_vectors=vectors[len(files):],
                     reference_labels=np.array(labels))
 print("Completed local visual representations.",flush=True)

if __name__=="__main__":
 run()

