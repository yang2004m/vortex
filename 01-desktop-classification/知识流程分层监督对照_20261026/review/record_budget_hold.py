from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from shared import *

assert read(ROOT/'review/preflight_wrapper_exit.json')['exit_code']==0
pre=read(ROOT/'review/gpu_preflight.json');assert pre['state']=='PASS'
assert not pre['forecast']['fits_12h_by_worst_length_estimate']
assert not (ROOT/'launch.json').exists()
assert pre['synthetic_updates_completed']==3 and pre['real_optimizer_updates']==0 and pre['real_generations']==0
proposal={'state':'WAITING_FOR_TIME_BUDGET_DECISION','time':utc(),'formal_training_started':False,
    'current_wall_seconds_max':43200,'proposed_wall_seconds_max':86400,
    'anchor_unchanged':read(ROOT/'review/gpu_budget_anchor.json'),'forecast':pre['forecast'],
    'synthetic_successful_updates':3,'real_successful_updates':0,'real_generations':0,
    'configuration_change':'Time ceiling only; preserve all training/evaluation inputs and no automatic correctness scoring.',
    'original_binding_sha256':sha(ROOT/'binding.json'),'preflight_sha256':sha(ROOT/'review/gpu_preflight.json'),
    'no_automatic_launch_until_human_decision':True}
dump(ROOT/'review/budget_change_proposal.json',proposal,new=True)
work=read(ROOT/'review/work_status.json');work.update(state=proposal['state'],time=utc(),gpu_preflight='PASS',
    formal_training_started=False,synthetic_successful_updates=3,real_successful_updates=0,
    estimated_worst_length_total_hours=(pre['forecast']['worst_length_training_seconds']+3600)/3600)
dump(ROOT/'review/work_status.json',work)
m=read(ROOT/'review/milestones.json');m['budget_decision_needed']={'time':utc(),'notified':True};dump(ROOT/'review/milestones.json',m)
event('等待确认训练时间上限',preflight='PASS',real_updates=0,original_hours=12,proposed_hours=24)
files=[]
for name in ['预算调整_待批准.md','record_budget_hold.py','budget_change_proposal.json']:
    path=ROOT/'review'/name;files.append({'path':'review/'+name,'bytes':path.stat().st_size,'sha256':sha(path)})
dump(ROOT/'review/budget_proposal_binding.json',{'time':utc(),'scope':'Review-only proposal; not authorization','files':files},new=True)
print(json.dumps({'state':proposal['state'],'forecast_total_hours':work['estimated_worst_length_total_hours'],
    'real_updates':0,'synthetic_updates':3,'original_frozen_files_unchanged':True}))
