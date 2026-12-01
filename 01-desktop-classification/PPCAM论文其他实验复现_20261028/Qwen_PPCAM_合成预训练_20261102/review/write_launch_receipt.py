from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT,read,write,utc,sha
run=Path(read(ROOT/'latest_run.json')['run']);cache=read(run/'cache_receipt.json')
updates=[json.loads(s) for s in (run/'B/journal.jsonl').read_text(encoding='utf-8').splitlines() if 'update_completed' in s]
last=updates[-1];pre=read(ROOT/'checks/latest_gpu_preflight.json');sealed=read(Path(pre['path'])/'sealed_receipt.json')
write(run/'launch_receipt.json',{'utc':utc(),'status':'FORMAL_RUNNING','tool_session':17596,
    'supervisor':read(run/'run_receipt.json')['pid'],'first_arm':read(run/'B_launch.json'),
    'current_observed_update_evidence':last,'real_cache_encoder_forward_images':cache['forward_images'],
    'preflight':read(sealed['gpu_preflight_receipt']),'preflight_not_formal':True,
    'source_binding_file_sha256':sha(run/'source_binding.json'),'data_reuse_receipt':read(ROOT/'data/reuse_01/receipt.json'),
    'new_synthetic_training_images':0,'cpu_preview_excluded_from_training':True,
    'requested_sequence':['B','H','S','SP'],'planned_formal_updates_per_arm':3920,
    'manual_review_pending_on_completion':True})
print('launch receipt saved; observed B updates',last['updates'])
