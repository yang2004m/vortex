import csv,json,sys,statistics
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'PPCAM200_20261028';sys.path.insert(0,str(RUN/'code'))
from status import get_status
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
if (RUN/'review/pause_resume_20261028/pause_receipt.json').exists():
 print(json.dumps({'state':'USER_PAUSED','pause':read(RUN/'review/pause_resume_20261028/pause_receipt.json')},ensure_ascii=True))
 raise SystemExit(0)
s=get_status();now=datetime.now(timezone(timedelta(hours=8)))
assert s['run_started'] and s['counts']['updated']>0
receipt=RUN/'review/launch_receipt.json'
if not receipt.exists():
 with receipt.open('x',encoding='utf-8') as f:json.dump({'time':now.isoformat(),'tool_session':46931,'wrapper':read(RUN/'review/train_wrapper_start.json'),'supervisor':read(RUN/'review/supervisor_start.json'),'worker':read(RUN/'review/worker_process.json'),'frozen_binding':read(RUN/'review/freeze_receipt.json'),'observed_progress':s,'preflight_synthetic_updates_discarded':3,'preflight_real_optimization':0,'new_formal_updates_confirmed':s['counts']['updated'],'old_automations_remain_paused':True},f,ensure_ascii=False,indent=2)
with (RUN/'results/learning_curve.csv').open(encoding='utf-8-sig') as f:curves=list(csv.DictReader(f))
recent=statistics.median(float(r['epoch_seconds']) for r in curves[-5:]) if curves else None
anchor=read(RUN/'review/gpu_preflight_start.json');deadline=datetime.fromisoformat(anchor['time'])+timedelta(hours=8)
progress={'time':now.isoformat(),'progress':s,'recent5_epoch_median_seconds':recent,'fixed_budget_deadline':deadline.isoformat(),'budget_remaining_hours':(deadline-now).total_seconds()/3600,'training_task':'fresh200 originalPPCAM with3readouts','progress_only_from_append_journal':True}
write(RUN/'review/latest_progress_observation.json',progress)
status=read(ROOT/'review/work_status.json');status.update({'state':'PPCAM200_FRESH_TRAINING_RUNNING','active_run':'PPCAM200_20261028','PPCAM200_tool_session':46931,'PPCAM200_worker_pid':s['run_started']['pid'],'PPCAM200_last_completed_epoch':s['last_completed_epoch']['epoch'] if s['last_completed_epoch'] else 0,'PPCAM200_formal_updates_confirmed':s['counts']['updated'],'PPCAM200_AMP_skips_confirmed':s['counts']['AMP_skips'],'PPCAM200_budget_deadline':deadline.isoformat(),'last_progress_time':now.isoformat(),'old_automations_remain_paused':True,'PPCAM200_fresh200_explicitly_authorized':True})
write(ROOT/'review/work_status.json',status)
milestones=read(ROOT/'review/milestones.json');milestones.update({'PPCAM200_launch_reported':True,'PPCAM200_latest_epoch_reported':status['PPCAM200_last_completed_epoch'],'PPCAM200_latest_update_reported':s['counts']['updated'],'PPCAM200_last_progress_time':now.isoformat()});write(ROOT/'review/milestones.json',milestones)
guide=ROOT/'review/后续检查说明.md';txt=guide.read_text(encoding='utf-8-sig')
if '## 最新：独立fresh200训练正在运行' not in txt:
 section='''## 最新：独立fresh200训练正在运行，其他旧任务仍暂停

用户明确选择“从头训练，总计200轮（独立新实验）”。新子目录PPCAM200_20261028，工具session46931，wrapper92232／supervisor86056／worker51784；10:23:09正式run_start，已由追加journal证明真实更新。只在该目录用python -B code/status.py读进度，不轮询checkpoint。全部旧实验、旧automation、TS-CAM/CATR仍暂停，不重复launch。

fresh seed26、5475训练／603同源编辑验证、batch8、AdamW1e-4、WD.05、cosineTmax200；原100轮68400批次身份表循环两次，第二周期不是故障重放。epoch100/final200/原分类accuracy选择best均导出原PPCAM、PSA、固定alpha.5/T1类别差分软耦合。软耦合只是读出，没有新训练loss。旧Tmax100与新Tmax200不同，不能当单独追加轮次的严格对照。

本次绑定25项60c7211853fc63c9d6ec1e33c380c46fa4488dcbfaedef979a5d1c3e17f626b6，protocolSHA9af467c1568332d2c522536d325a6cd3ea08ac7497ec3d27ede9a8ff5f5e16f9；code/data/source_snapshot/protocol/README及绑定预检只读。预检3次合成更新已丢弃／0跳步、8张真实验证前向／真实优化0，正式另计。8小时从10:21:15首次GPU预检锚点计时，上限18:21:15，4GiB产物、剩余20GiB、最多136800正式批次尝试／512AMP跳步，不自动失败恢复。若当前速度不足完成，先如实报告，不绕预算／SHA／隐式恢复。supervisor在worker0后自动CPUaudit；核各durable退出和integrity PASS后再交付。

'''
 guide.write_text(txt.split('\n',1)[0]+'\n\n'+section+txt.split('\n',1)[1],encoding='utf-8')
print(json.dumps({'completed_epoch':status['PPCAM200_last_completed_epoch'],'counts':s['counts'],'last_event':s['last_event'],'recent_epoch_seconds':recent,'budget_deadline':deadline.isoformat()},ensure_ascii=True))
