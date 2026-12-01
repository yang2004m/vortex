"""Record the scope change and freeze-ready review evidence, without GPU calls."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *

def main():
    assert ROOT==Path(read(ROOT/'protocol.json')['production_root'])
    old=Path(read(ROOT/'protocol.json')['cancelled_ABC_history']['root'])
    sys.path.insert(0,str(old/'code'))
    oldrows=[json.loads(x) for x in (old/'results/events.jsonl').read_bytes().splitlines()]
    starts=[r for r in oldrows if r['event']=='update_start'];done=[r for r in oldrows if r['event']=='update_complete']
    assert len(starts)==201 and len(done)==200 and all(r['arm']=='A_basic' for r in starts)
    assert not any(r['event']=='generation_start' for r in oldrows)
    assert all(read(old/f'review/{n}.json').get('exit_code',read(old/f'review/{n}.json').get('worker_launcher_exit_code'))==4294967295
               for n in ['worker_exit','supervisor_exit','train_wrapper_exit'])
    confirmation={'state':'CANCELLED_BY_USER_SCOPE_CHANGE','time':utc(),'instruction':'只需要做B',
        'completed_A_updates':200,'started_A_updates':201,'uncompleted_starts':1,
        'B_updates':0,'C_updates':0,'real_generations':0,'durable_wrapper_supervisor_worker_exits_confirmed':True,
        'external_CIM_confirmed_all_four_training_PIDs_absent':True,
        'next_root':str(ROOT),'keep_all_original_files':True,'never_resume_old_ABC':True}
    dump(old/'review/B_only_cancellation_receipt.json',confirmation,new=True)
    oldwork=read(old/'review/work_status.json');oldwork.update(confirmation);dump(old/'review/work_status.json',oldwork)
    oldm=read(old/'review/milestones.json');oldm['user_B_only_cancellation']={'time':utc(),'notified':True,'completed_A_updates':200};dump(old/'review/milestones.json',oldm)
    dump(ROOT/'review/previous_study_cancellation.json',confirmation,new=True)
    dump(ROOT/'review/work_status.json',{'state':'PREPARED_B_ONLY_NOT_STARTED','time':utc(),'real_updates':0,
        'root':str(ROOT),'review_url':'http://127.0.0.1:7962/','user_scope':'B only1200, full user MD per input, local PC',
        'automatic_F1':False,'human_review':'pending','automatic_resume':False,'automatic_extension':False},new=True)
    dump(ROOT/'review/milestones.json',{'CPU_ready':{'time':utc(),'notified':True},'training_launched':None,
        'all_training_to_evaluation':None,'new_predictions':None,'failure':None,'final_delivery':None},new=True)
    files=[]
    for path in list((ROOT/'review').glob('*.py'))+[ROOT/'review/后续检查说明.md',ROOT/'review/human_authorization.json',ROOT/'review/browser_QA.json']:
        files.append({'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)})
    dump(ROOT/'review/review_source_binding.json',{'time':utc(),'scope':'Review-only scope change and orchestration evidence','files':files},new=True)
    print(json.dumps({'state':'B_ONLY_READY_TO_FREEZE','old_A_completed':200,'old_A_started':201,'new_B_updates':0}))

if __name__=='__main__':main()
