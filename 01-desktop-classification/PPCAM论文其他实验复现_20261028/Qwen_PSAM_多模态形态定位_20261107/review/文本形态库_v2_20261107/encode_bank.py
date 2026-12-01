"""Freeze and encode original descriptions only. Does not train or run a detector."""
from pathlib import Path
import sys,json,hashlib,datetime,traceback,os
import numpy as np
BASE=Path('/root/autodl-tmp/multimodal_deploy_20261107')
ROOT=BASE/'aurora_multimodal';sys.path.insert(0,str(ROOT))
from mm.runtime import exclusive_gpu,verify_code
from mm.text import last_token_pool

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 import torch,torch.nn.functional as F
 from transformers import AutoTokenizer,AutoModel
 here=Path(__file__).resolve().parent;cache=here/'encoded';cache.mkdir(exist_ok=False)
 source=here/'text_bank_v2.json';data=json.loads(source.read_text());rows=data['entries']
 modelpath=BASE/'Qwen3-Embedding-0.6B';started=completed=0
 try:
  with exclusive_gpu():
   code=verify_code();old_prompts=digest(ROOT/'prompts.json')
   tok=AutoTokenizer.from_pretrained(str(modelpath),local_files_only=True,trust_remote_code=False,padding_side='left')
   model=AutoModel.from_pretrained(str(modelpath),local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).cuda().eval().requires_grad_(False)
   vectors=[]
   for start in range(0,len(rows),8):
    batch=rows[start:start+8];texts=[f'Instruct: {data["instruction"]}\nQuery: {r["text_en"]}' for r in batch]
    x=tok(texts,padding=True,truncation=False,return_tensors='pt');assert x['input_ids'].shape[1]<=256
    x={k:v.cuda() for k,v in x.items()};started+=len(batch)
    with torch.inference_mode():
     v=F.normalize(last_token_pool(model(**x,use_cache=False).last_hidden_state,x['attention_mask']).float(),dim=1)
    assert torch.isfinite(v).all();vectors.extend(v.cpu().numpy());completed+=len(batch)
    print('TEXT_ENCODED',completed,'/',len(rows),flush=True)
   ar=np.stack(vectors).astype(np.float32);np.save(cache/'individual_120x1024.npy',ar,allow_pickle=False)
   groups=data['groups'];means=[]
   for group in groups:
    v=ar[[i for i,r in enumerate(rows) if r['group']==group['id']]].mean(0);v/=np.linalg.norm(v);means.append(v)
   grouped=np.stack(means);np.save(cache/'group_12x1024.npy',grouped,allow_pickle=False)
   ids=[x['id'] for x in groups];compat=grouped[[ids.index('local_fold'),ids.index('smooth_bridge')]]
   np.save(cache/'compatible_2x1024.npy',compat,allow_pickle=False)
   assert started==completed==120 and verify_code()==code and digest(ROOT/'prompts.json')==old_prompts
   old=np.load(ROOT/'text_cache/morphology.npy',allow_pickle=False)
   receipt=dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),fixture_only=False,input_sha256=digest(source),encoder_code_sha256=digest(__file__),
    model_path=str(modelpath),model_source_receipt_sha256=digest(BASE/'text_model_download_receipt.json'),model_weights_sha256=digest(modelpath/'model.safetensors'),
    text_sequences_started=started,text_sequences_completed=completed,optimizer_updates=0,image_encoder_forwards=0,detector_forwards=0,
    shape=list(ar.shape),group_ids=ids,entry_ids=[r['id'] for r in rows],group_cosine=(grouped@grouped.T).tolist(),
    compatible_group_ids=['local_fold','smooth_bridge'],old_fold_bridge_cosine=float(old[0]@old[1]),new_fold_bridge_cosine=float(compat[0]@compat[1]),
    note='Cosine is an embedding diagnostic, not localization accuracy. Twelve-group bank is not an already trained M4 replacement. No image labels added; old M4 prompts/code/weights untouched.',
    output_sha256={p.name:digest(p) for p in cache.glob('*.npy')})
   (cache/'encoding_receipt.json').write_text(json.dumps(receipt,indent=2));print('ENCODING_PASS',ar.shape,flush=True)
 except BaseException:
  (cache/'failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc(),started=started,completed=completed,automatic_retry=False),indent=2));raise

if __name__=='__main__':main()
