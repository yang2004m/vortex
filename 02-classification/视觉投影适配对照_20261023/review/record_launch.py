from pathlib import Path
import json,datetime
root=Path(__file__).resolve().parent.parent
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
path=root/'launch.json';p=json.loads(path.read_text(encoding='utf-8-sig'));p['managed_session']=79780;p.update(json.loads((root/'process.json').read_text(encoding='utf-8')));p['observed_worker_pid']=json.loads((root/'results/train_status.json').read_text(encoding='utf-8'))['pid'];path.write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
m=root/'review/milestones.json';j=json.loads(m.read_text(encoding='utf-8'));j['events'].append({'event':'formal_visual_trial_started_and_user_notified','time':now,'session':79780,'driver_pid':p['driver_pid'],'worker_pid':p['observed_worker_pid'],'binding_sha256':p['binding_sha256']});m.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
s=root/'review/work_status.json';j=json.loads(s.read_text(encoding='utf-8'));j.update(state='formal_visual_trial_running',managed_session=79780,driver_pid=p['driver_pid'],training_worker_pid=p['observed_worker_pid'],updated_utc=now);s.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
import ast
ast.parse((root/'review/finish_after_visual.py').read_text(encoding='utf-8-sig'))
print(json.dumps({'session':79780,'driver_pid':p['driver_pid'],'worker_pid':p['observed_worker_pid'],'postprocessor_syntax':'PASS'}))
