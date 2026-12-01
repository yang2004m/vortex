from pathlib import Path
import json,hashlib,datetime
root=Path(__file__).resolve().parent.parent
p=root/'review/postprocess_binding.json'
assert not p.exists()
paths=[root/'review/finish_after_visual.py',root/'review/freeze_trial.py',root/'review/prepare_audit_guard.py',root/'review/record_launch.py']
entries=[{'path':f.relative_to(root).as_posix(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in paths]
p.write_text(json.dumps({'scope':'separate review helpers, no training-source mutation; finish requires actual visual observations and all phase exit0','files':entries,'training_binding_sha256':hashlib.sha256((root/'binding.json').read_bytes()).hexdigest(),'time':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False,indent=2),encoding='utf-8')
s=json.loads((root/'results/train_status.json').read_text(encoding='utf-8'))
print(json.dumps({'postprocess_helpers_signed':len(entries),'training_state':s['state'],'completed_updates':s['optimizer_updates_completed'],'current_fold':s.get('fold'),'current_step':s.get('step_completed')},ensure_ascii=True))
