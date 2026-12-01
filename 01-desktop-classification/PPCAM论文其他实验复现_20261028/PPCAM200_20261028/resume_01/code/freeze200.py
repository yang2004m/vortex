import ast
from common import ROOT,sha,now,read_json,write_json
assert not (ROOT/'review/freeze.json').exists()
assert read_json(ROOT/'review/cpu_check.json')['status']==read_json(ROOT/'review/gpu_preflight.json')['status']=='PASS'
config=read_json(ROOT/'protocol.json');trial=read_json(ROOT/'review/gpu_preflight.json')
config['preflight_accounting']={k:trial[k] for k in ['synthetic_forward_batches','synthetic_successful_updates_discarded','synthetic_AMP_skips','actual_image_eval_forwards','actual_image_optimizer_updates','formal_optimizer_updates']};write_json(ROOT/'protocol.json',config)
files=[]
for folder in ['code','data','source_snapshot']:
 for p in sorted((ROOT/folder).rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:
   if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'))
   files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size})
for p in [ROOT/'protocol.json',ROOT/'README.md',ROOT/'review/cpu_check.json',ROOT/'review/gpu_preflight.json',ROOT/'review/gpu_preflight_attempts.json',ROOT/'review/gpu_preflight_start.json']:
 files.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size})
write_json(ROOT/'review/freeze.json',{'time':now(),'files':files,'binding_policy':'read-only frozen training source/config/manifest; original external images checked by verify_binding','no_automatic_resume':True})
write_json(ROOT/'review/freeze_receipt.json',{'time':now(),'files':len(files),'binding_sha256':sha(ROOT/'review/freeze.json'),'protocol_sha256':sha(ROOT/'protocol.json')})
print('FROZEN',len(files),sha(ROOT/'review/freeze.json'),flush=True)
