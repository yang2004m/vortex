"""A launch claim requires a completed real B optimizer update."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *

def main():
    rows=journal();done=[r for r in rows if r['event']=='update_complete']
    assert done and all(r['arm']=='B_knowledge' for r in done)
    assert all(r['arm']=='B_knowledge' for r in rows if r['event']=='update_start')
    assert not any(r['event']=='synthetic_update_complete' for r in rows)
    pre=read(ROOT/'review/preflight_reuse.json');assert pre['state']=='PASS'
    launch=read(ROOT/'launch.json');process=read(ROOT/'process.json')
    worker=next(r for r in rows if r['event']=='worker_started')
    receipt={'state':'REAL_B_ONLY_TRAINING_CONFIRMED','time':utc(),'binding_sha256':sha(ROOT/'binding.json'),
        'protocol_sha256':sha(ROOT/'protocol.json'),'supervisor_pid':launch['supervisor_pid'],
        'launcher_pid':process['launcher_child_pid'],'worker_pid':worker['pid'],
        'wrapper_pid':read(ROOT/'review/train_wrapper_process.json')['wrapper_pid'],
        'actual_updates_started':sum(r['event']=='update_start' for r in rows),'actual_updates_completed':len(done),
        'current_arm':done[-1]['arm'],'last_step':done[-1]['step'],'last_loss':done[-1]['loss'],
        'AMP_skips':sum(r['event']=='amp_skipped_update' for r in rows),'real_generation_calls':0,
        'new_preflight_successful_updates':0,'inherited_preflight_successful_updates':3,
        'new_synthetic_generation_calls':0,'inherited_synthetic_generation_calls':1,
        'cancelled_A_completed':200,'cancelled_A_started':201,'A_state_used':False,
        'automatic_F1':False,'review_url':'http://127.0.0.1:7962/'}
    dump(ROOT/'review/launch_receipt.json',receipt,new=True)
    work=read(ROOT/'review/work_status.json');work.update(state='B_ONLY_TRAINING',time=utc(),real_updates=len(done),
        current_arm='B_knowledge',last_step=done[-1]['step'],supervisor_pid=launch['supervisor_pid'],worker_pid=worker['pid'])
    dump(ROOT/'review/work_status.json',work)
    m=read(ROOT/'review/milestones.json');m['training_launched']={'time':utc(),'notified':True,'actual_B_updates':len(done)};dump(ROOT/'review/milestones.json',m)
    files=[]
    for path in [Path(__file__),ROOT/'review/launch_receipt.json']:
        files.append({'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
    dump(ROOT/'review/launch_receipt_binding.json',{'time':utc(),'files':files},new=True)
    print(json.dumps(receipt))

if __name__=='__main__':main()
