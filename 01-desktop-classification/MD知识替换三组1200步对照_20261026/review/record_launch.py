from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *

rows=journal();done=[r for r in rows if r['event']=='update_complete'];assert done,'Need an actual real completed update'
pre=read(ROOT/'review/gpu_preflight.json');assert pre['state']=='PASS' and pre['forecast']['fits_authorized_wall_budget']
assert read(ROOT/'review/preflight_wrapper_exit.json')['exit_code']==0
launch=read(ROOT/'launch.json');process=read(ROOT/'process.json')
worker=next(r for r in rows if r['event']=='worker_started')
receipt={'state':'REAL_TRAINING_CONFIRMED','time':utc(),'binding_sha256':sha(ROOT/'binding.json'),
    'supervisor_pid':launch['supervisor_pid'],'launcher_pid':process['launcher_child_pid'],'worker_pid':worker['pid'],
    'wrapper_pid':read(ROOT/'review/train_wrapper_process.json')['wrapper_pid'],
    'actual_updates_started':sum(r['event']=='update_start' for r in rows),'actual_updates_completed':len(done),
    'current_arm':done[-1]['arm'],'last_step':done[-1]['step'],'last_loss':done[-1]['loss'],
    'new_generation_calls':0,'synthetic_successful_updates':3,'synthetic_generation_calls':1,
    'AMP_skips':sum(r['event']=='amp_skipped_update' for r in rows),'automatic_F1':False,
    'review_url':'http://127.0.0.1:7962/','preflight_peak_reserved_MiB':pre['peak_reserved_MiB'],
    'worst_length_training_plus_reserve_hours':(pre['forecast']['worst_length_training_seconds']+3600)/3600}
dump(ROOT/'review/launch_receipt.json',receipt,new=True)
work=read(ROOT/'review/work_status.json');work.update(state='TRAINING',time=utc(),real_updates=len(done),
    current_arm=done[-1]['arm'],last_step=done[-1]['step'],supervisor_pid=launch['supervisor_pid'],worker_pid=worker['pid'])
dump(ROOT/'review/work_status.json',work)
m=read(ROOT/'review/milestones.json');m['training_launched']={'time':utc(),'notified':True,'actual_completed_updates':len(done)};dump(ROOT/'review/milestones.json',m)
files=[]
for p in [Path(__file__),ROOT/'review/launch_receipt.json']:
    files.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
dump(ROOT/'review/launch_receipt_binding.json',{'time':utc(),'scope':'Review-only launch evidence','files':files},new=True)
print(json.dumps(receipt))
