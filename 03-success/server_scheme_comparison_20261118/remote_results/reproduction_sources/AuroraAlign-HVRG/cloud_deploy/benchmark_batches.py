"""Choose cloud batch size on schema-valid inner-training smoke inputs only."""
import json,os,sys,time
from pathlib import Path
import pandas as pd
from PIL import Image
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
os.environ.setdefault('HVRG_RUN_DIR',str(PROJECT/'runs/corrected_v2_seed0'))
from hvrg_utils.common import P,load_config,save_json
from hvrg_utils.protocol import checked_crop
from generation.validate_caption import parse_json,validate
from models.instruct_wrapper import InstructWrapper

def main():
 p=P();directory=p['out_results'].parent/'preflight'
 rows=[json.loads(s) for s in (directory/'patch_attempts.jsonl').read_text().splitlines()]
 rows=[r for r in rows if r['parse_success'] and r['schema_success']]
 man=pd.read_csv(p['out_manifests']/'region_manifest.csv').set_index('image_id')
 cfg=load_config('qwen_instruct');ev=load_config('evaluation');model=InstructWrapper(use_4bit=False);results=[]
 for batch in [16,64,128]:
  chosen=[rows[i%len(rows)] for i in range(batch)];items=[]
  for row in chosen:
   with Image.open(man.loc[row['image_id'],'original_image']) as src:
    im=src.convert('RGB');imgs=[checked_crop(im,row['box'])[0]]
    if row['kind']!='L':imgs.append(checked_crop(im,row['box'],1.5)[0])
   items.append((imgs,row['prompt']))
  try:
   out=model.generate_many(items,max_new_tokens=cfg['generation']['max_new_tokens'])
   valid=0
   for r,o in zip(chosen,out):
    obj,ok,_=parse_json(o['text']);valid+=int(ok and validate(obj,r['kind'],ev)['schema_success'])
   result=dict(batch=batch,valid=valid,total=batch,seconds=out[0]['batch_wall_seconds'],seconds_per_sequence=out[0]['seconds'],peak_memory_gb=out[0]['peak_memory_gb'])
   print(json.dumps(result),flush=True);results.append(result)
  except Exception as e:
   print(json.dumps(dict(batch=batch,error=type(e).__name__,detail=str(e)[:300])),flush=True)
   import torch
   if torch.cuda.is_available():torch.cuda.empty_cache()
  del items
 candidates=[r for r in results if r['valid']==r['total'] and r['peak_memory_gb']<45]
 if not candidates:raise RuntimeError('No safe batch configuration passed')
 best=min(candidates,key=lambda r:r['seconds_per_sequence'])
 save_json(directory/'batch_benchmark.json',dict(chosen_batch=best['batch'],results=results,selection_scope='outer0_inner_train; throughput/schema only'))
 print('CHOSEN_BATCH',best['batch'],flush=True)

if __name__=='__main__':main()
