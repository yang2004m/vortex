import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'code'))
from job_io import *
from common import prepare_record
from transformers import AutoProcessor
from metrics import parse
assert not (ROOT/'results/status_qwen.json').exists(),'Main Qwen has started; do not race preview cache reuse'
binding=sha(ROOT/'binding.json');bound={e['path']:e for e in read(ROOT/'binding.json')['files']}
for p in [ROOT/'code/common.py',ROOT/'code/job_io.py',ROOT/'qwen_runtime.json',ROOT/'protocol.json',ROOT/'data/qwen_cache_candidates.json']:verify_entry(bound[str(p.resolve())])
proc=AutoProcessor.from_pretrained(P['qwen']['model_path'],min_pixels=50176,max_pixels=200704,local_files_only=True,trust_remote_code=False);ip=proc.image_processor;ip.min_pixels=50176;ip.max_pixels=200704
if hasattr(ip,'size'):ip.size={'shortest_edge':50176,'longest_edge':200704}
ids=['I8f06abce71f04314161d','I574aa3de91d665e2cc77','I9bd5c2105865040ae5fc','Ic3d327b2ed9533a3b820'];cc={c['id']:c for c in cases()};cachedata=read(ROOT/'data/qwen_cache_candidates.json');cache={r['image_sha256']:r for r in cachedata['records']};assert cachedata['pilot_id'] not in ids;receipts=[]
for ident in ids:
 c=cc[ident];assert not pred_path('qwen',c).exists();r=cache[c['sha256']];src=next(s for s in P['qwen']['source_finals'] if s['fold']==c['source_fold']);assert r['source_file_sha256']==sha(src['path'])==src['file_sha256'] and r['source_adapter_sha256']==src['adapter_state_sha256'];verify_entry(r['cache_source']);e=prepare_record(proc,c,False);assert e['input_sha256']==r['input_sha256'] and r['source_fold']==c['source_fold'];p=parse(r['raw_output'],440,440,False);boxes=[dict(zip(['x1','y1','x2','y2'],b),score=None) for b in p['boxes']]
 row=commit(c,'qwen',binding,boxes,src,result_status='invalid_output' if not p['json_ok'] or not p['schema_ok'] else ('ok' if boxes else 'no_box'),provenance='verified_previous_inference',input_sha256=e['input_sha256'],grid=e['grid'],raw_output=r['raw_output'],parse=p,source_adapter_sha256=src['adapter_state_sha256'],cached_source=r['cache_source'],cached_original_row_sha256=r['original_row_sha256'],generated_tokens=r['generated_tokens'],seconds=0.,original_generation_seconds=r.get('seconds'),wall_stop_hit=r.get('wall_stop_hit',False),token_cap_hit=r.get('token_cap_hit',False),early_cpu_verified_cache_preview=True)
 receipts.append(dict(id=ident,input_sha256=e['input_sha256'],prediction_sha256=sha(pred_path('qwen',c)),render=row['render']))
refresh(exports=True);dump(ROOT/'review/early_cache_preview_receipt.json',dict(state='PASS',records=receipts,actual_new_generations=0,GPU_model_loads=0,optimizer_updates=0,recipe_unchanged=True,time=utc()));print(json.dumps({'early_cached_previews':len(receipts)}),flush=True)
