from pathlib import Path
import json,datetime
ROOT=Path(__file__).resolve().parent.parent
snap=ROOT/'post96_diagnostics/remote_snapshot_1607.json'
s=json.loads(snap.read_text(encoding='utf-8'));dep=ROOT/'deployment'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
stamp=s['checked_china'].replace('-','').replace(':','').split('.')[0].replace('T','_')
old=load(dep/'followup_status.json');hist=dep/'followup_history';hist.mkdir(exist_ok=True)
save(hist/('before_post96_active_'+stamp+'.json'),old)
state=s['diagnostic_status'];failure=s.get('remaining_failure')
counts=(s.get('paired_encoder_receipt') or {}).get('counts',state.get('counts',{})).copy()
lines=(s.get('diagnostic_journal.jsonl') or '').splitlines()
last=None
for line in reversed(lines):
    try:last=json.loads(line);break
    except ValueError:pass
if last:counts=last.get('counts',counts)
old.update(checked_china=s['checked_china'],status='ALL96_PASS_POST_DIAGNOSTICS_RUNNING' if not failure else 'POST96_DIAGNOSTIC_FAILURE',
    diagnostic_tasks=state['tasks'],diagnostic_worker_pid=s['remaining_submission']['pid'],diagnostic_process_command=s['process_command'],
    diagnostic_new_optimizer_updates=0,diagnostic_counts=counts,diagnostic_latest_event=last,
    diagnostic_policy_sha256=s['remaining_launch_receipt']['policy_sha256'],diagnostic_code_sha256=s['remaining_launch_receipt']['code_sha256'],
    diagnostic_failure=failure,diagnostic_snapshot='../post96_diagnostics/'+snap.name,
    diagnostic_submission='../post96_diagnostics/remaining_submission_local.json',
    next_action='Follow PID40025 only; never resubmit. Verify completion/worker exit and all8 PASS; then build final diagnostic report and pause automation.',
    routine_notification_sent=False)
save(dep/'followup_status.json',old)
diag=load(dep/'post96_diagnostic_status.json');diag.update(checked_china=s['checked_china'],status='DIAGNOSTICS_RUNNING',tasks=state['tasks'],
    worker_pid=s['remaining_submission']['pid'],counts=counts,new_optimizer_updates=0,new_head_forwards=counts.get('new_head_images_completed',0),
    new_encoder_forwards=counts.get('new_encoder_images_completed',0),policy_sha256=s['remaining_launch_receipt']['policy_sha256'],
    code_sha256=s['remaining_launch_receipt']['code_sha256'],automatic_retry=False,expected_head_images=375552,expected_encoder_images=192)
save(dep/'post96_diagnostic_status.json',diag)
save(ROOT/'post96_diagnostics/remaining_submission_local.json',dict(remote_submission=s['remaining_submission'],remote_launch_receipt=s['remaining_launch_receipt'],
    cpu_validation='cpu_validation_v1/selfcheck_receipt.json',new_optimization_updates=0,final_source_syntax_verified_before_upload=True,
    post_cpu_validation_change='Only exclude mutable status files from final SHA manifest; numerical diagnostic functions unchanged',
    launch_once=True,automatic_retry=False))
save(ROOT/'post96_diagnostics/cpu_validation_history.json',dict(status='PASS_BEFORE_GPU_LAUNCH',
    history=[dict(step='stdin harness',result='PowerShell encoding could not represent Chinese path; no model loaded'),
             dict(step='file harness',result='Windows lacks fcntl; Linux-only import moved to main; no model loaded'),
             dict(step='CPU coordinate and pair-generation check',result='PASS;1152 positive boxes;192 paired images;0 model forwards;0 updates')],
    source_unchanged_after_remote_launch=True))
print(json.dumps(dict(tasks=state['tasks'],counts=counts,worker_pid=s['remaining_submission']['pid'],failure=failure)))
