import json,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'PPCAM200_20261028';PAUSE=RUN/'review/pause_resume_20261028'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
pause=read(PAUSE/'pause_receipt.json');ready=read(PAUSE/'resume_ready_receipt.json')
assert not pause['tail_after_checkpoint'] and not ready['resume_launched']
assert sha(Path(pause['checkpoint']))==pause['checkpoint_sha256']
for r in read(RUN/'review/freeze.json')['files']:assert sha(RUN/r['path'])==r['sha256']
for r in read(RUN/'resume_01/review/freeze.json')['files']:assert sha(RUN/'resume_01'/r['path'])==r['sha256']
for name in ['worker_process_exit','supervisor_exit','train_wrapper_exit']:assert read(RUN/'review'/f'{name}.json')['exit_code']==99
now=datetime.now(timezone(timedelta(hours=8))).isoformat()
state={'time':now,'state':'USER_PAUSED_RESUME_READY','epochs_completed':39,'next_epoch':40,'target_epoch':200,'batch_attempts':26676,'actual_optimizer_updates':26663,'AMP_skips':13,'checkpoint':pause['checkpoint'],'checkpoint_sha256':pause['checkpoint_sha256'],'model_optimizer_scheduler_scaler_RNG_preserved':True,'extra_batches_after_checkpoint':0,'required_replays':0,'controlled_exit_code':99,'exit_reason':'user-requested pause at complete checkpoint, not numerical failure','worker_python_finally_exit_file':'not written because explicitly stopped by OS; use pause_receipt and worker_process_exit durable receipts','worker_supervisor_wrapper_durably_exited':True,'resume_workspace':ready['resume_workspace'],'resume_started':False,'resume_requires_new_explicit_user_request':True,'active_budget_remaining_seconds':pause['remaining_active_budget_seconds'],'paused_time_not_charged_to_future_active_training_budget':True,'old_automations_remain_paused':True}
write(RUN/'review/work_status.json',state)
status=read(ROOT/'review/work_status.json');status.update({'state':'PPCAM200_USER_PAUSED_RESUME_READY','user_paused':True,'PPCAM200_user_paused':True,'PPCAM200_current_phase':'paused_after_epoch39','PPCAM200_last_completed_epoch':39,'PPCAM200_formal_updates_confirmed':26663,'PPCAM200_AMP_skips_confirmed':13,'PPCAM200_resume_workspace':str(RUN/'resume_01'),'PPCAM200_next_epoch':40,'PPCAM200_resume_launched':False,'resume_requires_explicit_human_instruction':True,'last_progress_time':now,'automatic_resume':False,'old_automations_remain_paused':True,'PPCAM200_budget_deadline':'suspended while user pause active; remaining active budget20737.75seconds'})
write(ROOT/'review/work_status.json',status)
m=read(ROOT/'review/milestones.json');m.update({'PPCAM200_user_pause_reported':True,'PPCAM200_paused_epoch':39,'PPCAM200_paused_updates':26663,'PPCAM200_resume_ready':True,'PPCAM200_resume_started':False,'PPCAM200_last_progress_time':now});write(ROOT/'review/milestones.json',m)
guide=ROOT/'review/后续检查说明.md';old=guide.read_text(encoding='utf-8-sig')
section='''## 最高优先级：用户已暂停当前200轮训练，已准备续训但禁止自动启动

用户明确说“先暂停当前的训练，准备随时继续”。已在第39轮完整保存后按用户请求停止worker51784；39轮26676批次开始／完成、26663有效更新、13跳步，日志无第40轮尾部批次，无需重放。不是数值故障。用户控制停止码99；worker_process_exit／supervisor_exit／train_wrapper_exit均durable99，OS WaitForSingleObject确认worker退出。worker的Python finally未执行，故原worker_exit文件缺失，不能伪填0；以pause_receipt与process_exit为据。

完整检查点PPCAM200_20261028/review/pause_resume_20261028/pause_checkpoint.pt，SHA8e7dec056818d21f793e21c65c0f83a9d65243f786e8f2defab56ff5d32dbac5；含152模型键、全部优化器、Tmax200调度器、AMP和Python/NumPy/Torch/CUDA RNG。原25项冻结源保持不变。pause_receipt、resume_ready_receipt和PPCAM200_20261028/review/work_status.json保存停点与实际计数。

续训工作区PPCAM200_20261028/resume_01已单独准备、另签绑定5908abe82f056acd531c8fa63dcca868dd815fb2200429dab10590e88944877d；CPU逐张量核对模型／优化器和随机状态往返PASS，新GPU前向0／优化0。保留原39轮日志、曲线、原best；未来从第40轮第1批／attempt26677继续，绝不重新初始化或重复原批次。CUDA RNG在用户明确继续后第一批前恢复，本次未做GPU续训测试。

**现在禁止运行原launch，也禁止运行resume_01/code/launch.ps1。必须等用户新的明确“继续／恢复训练”指令，再在resume_01执行code/launch.ps1 -UserRequestedResume；入口只允许一次启动。** 原8小时已用8062.25秒、剩余20737.75秒；暂停时间不计入后续活动预算，不重置已用时。整个原目录及续训输出合计4GiB／磁盘剩余20GiB限制。按此前速度剩余时间未必足够200轮，不能无授权加预算或隐藏恢复。

所有旧automation、TS-CAM/CATR、旧PPCAM等继续暂停；旧heartbeat或以下历史“正在运行”文字不构成恢复授权。读取状态时优先看本段和暂停收据，不将旧run_start或缺worker_exit误报为仍在训练。

'''
guide.write_text(old.split('\n',1)[0]+'\n\n'+section+old.split('\n',1)[1],encoding='utf-8')
write(PAUSE/'pause_delivery_receipt.json',{'time':now,'status':'USER_PAUSE_COMPLETE_RESUME_PREPARED_NOT_STARTED','pause_receipt_sha256':sha(PAUSE/'pause_receipt.json'),'resume_ready_receipt_sha256':sha(PAUSE/'resume_ready_receipt.json'),'original25_binding_unchanged':True,'continuation_binding_checked':True,'state':state,'new_GPU_forwards_during_preparation':0,'new_optimizer_updates_during_preparation':0})
print(json.dumps(state,ensure_ascii=True))
