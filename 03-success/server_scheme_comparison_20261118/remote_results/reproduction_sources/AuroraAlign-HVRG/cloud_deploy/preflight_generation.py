"""Real 20-region L/C/H/H9 smoke run, restricted to outer-0 inner-training images."""
import json,sys,time,os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT/'src'))
os.environ.setdefault('HVRG_RUN_DIR',str(PROJECT/'runs/corrected_v2_seed0'))
from hvrg_utils.common import P,ensure_dirs,load_config,save_csv,save_json,seed_everything
from hvrg_utils.protocol import PROTOCOL,cache_key,checked_crop,verify_image,derangement
from generation.runtime import run_requests,flatten
from prompting.prompts import GLOBAL_PROMPT,prompt_for
from models.instruct_wrapper import InstructWrapper

def main():
 p=ensure_dirs();cfg=load_config('qwen_instruct');ev=load_config('evaluation');seed_everything(20261115)
 out=p['out_results'].parent/'preflight';out.mkdir(parents=True,exist_ok=True)
 man=pd.read_csv(p['out_manifests']/'region_manifest.csv').set_index('image_id')
 inner=pd.read_csv(p['out_splits']/'inner_folds.csv')
 events=set(inner.loc[(inner.outer_fold==0)&(inner.inner_role=='train'),'date_group'].astype(str))
 train=sorted(man.index[(man.outer_fold!=0)&man.date_group.astype(str).isin(events)])
 selected=[train[int(i)] for i in np.linspace(0,len(train)-1,20,dtype=int)]
 model=InstructWrapper(use_4bit=cfg['model']['quantization']=='4bit')
 start=time.perf_counter();requests=[]
 for iid in selected:
  row=man.loc[iid];verify_image(row.original_image,row.image_sha256)
  def images(path=row.original_image):
   with Image.open(path) as im:return [im.convert('RGB')]
  key=cache_key(image_id=iid,proposal_id='',box=[],rho=1,source_sha=row.image_sha256,model=model.identity,prompt=GLOBAL_PROMPT,generation=cfg['generation'])
  requests.append((dict(key=key,kind='global',image_id=iid,global_id=key,source_sha=row.image_sha256,prompt_version='global_v2',prompt=GLOBAL_PROMPT),images,GLOBAL_PROMPT))
 globals_=run_requests(requests,model,out/'global_attempts.jsonl',cfg['generation'],ev)
 save_csv(out/'global.csv',[flatten(r) for r in globals_])
 if not all(r['schema_success'] and r['parse_success'] for r in globals_):
  save_json(out/'status.json',dict(status='failed_global_schema',n_valid=sum(r['schema_success'] for r in globals_)));raise SystemExit(2)
 gm={r['image_id']:r for r in globals_};donors=derangement(selected)
 proposals=pd.read_csv(p['out_proposals']/'proposals_selected.csv');requests=[]
 for count,iid in enumerate(selected):
  group=proposals[(proposals.evaluation_fold==0)&(proposals.image_id==iid)].sort_values('rank')
  row=group.iloc[[0,len(group)//2,len(group)-1][count%3]];source=man.loc[iid]
  box=[row.xmin,row.ymin,row.xmax,row.ymax];rho=1.5
  for cond in ['L','C','H','H9']:
   donor=donors[iid] if cond=='H9' else iid
   gid=gm[donor]['key'] if cond in ['H','H9'] else ''
   gd=gm[donor]['parsed']['global_description'] if gid else ''
   prompt=prompt_for(cond,gd)
   def images(path=source.original_image,box=box,cond=cond):
    with Image.open(path) as im:
     image=im.convert('RGB');patch=checked_crop(image,box)[0]
     return [patch] if cond=='L' else [patch,checked_crop(image,box,rho)[0]]
   key=cache_key(image_id=iid,proposal_id=str(row.patch_id)+('|outer0' if cond=='H9' else ''),box=box,rho=rho,source_sha=source.image_sha256,model=model.identity,prompt=prompt,generation=cfg['generation'],global_id=gid,global_description=gd)
   requests.append((dict(key=key,kind=cond,condition=cond,image_id=iid,proposal_id=row.patch_id,box=box,global_id=gid,global_source_image=donor if gid else '',source_sha=source.image_sha256,split_scope='outer0_inner_train',prompt=prompt),images,prompt))
 patches=run_requests(requests,model,out/'patch_attempts.jsonl',cfg['generation'],ev)
 save_csv(out/'patch.csv',[flatten(r) for r in patches])
 all_rows=globals_+patches;good=all(r['schema_success'] and r['parse_success'] for r in all_rows)
 status=dict(protocol=PROTOCOL,status='passed_schema' if good else 'failed_patch_schema',expert_verified=False,regions=20,conditions=['L','C','H','H9'],records=len(all_rows),valid_records=sum(r['schema_success'] and r['parse_success'] for r in all_rows),seconds=time.perf_counter()-start,peak_memory_gb=max(r['peak_memory_gb'] for r in all_rows),mean_seconds_per_sequence=float(np.mean([r['seconds'] for r in patches])),mean_output_tokens=float(np.mean([r['output_tokens'] for r in patches])),model_identity=model.identity)
 save_json(out/'status.json',status);print(json.dumps(status,indent=2),flush=True)
 if not good:raise SystemExit(3)

if __name__=='__main__':main()
