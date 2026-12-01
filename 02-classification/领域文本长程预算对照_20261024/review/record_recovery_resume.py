from pathlib import Path
import json,sys,shutil
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1];d=R/'review/recovery_attempt_1'
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
now=datetime.now(timezone.utc).isoformat();js=[]
with (R/'results/optimizer_journal.jsonl').open(encoding='utf-8') as f:
 for line in f:
  try:js.append(json.loads(line))
  except json.JSONDecodeError:pass
old={x['step']:x for x in js if x['event']=='completed' and x['attempt']==0};new={x['step']:x for x in js if x['event']=='completed' and x['attempt']==1};assert all(s in new for s in range(301,314))
keys=('ids','loss','image_losses','grad_norm','nonzero_gradient_tensors','amp_scale')
for step in range(301,314):
 for k in keys:assert old[step][k]==new[step][k],(step,k,old[step][k],new[step][k])
put(d/'replay_check.json',{'state':'PASS','time':now,'replay_absolute_steps':list(range(301,314)),'matched_exactly':list(keys),'original_model_at313_not_saved_cannot_claim_all313_state_tensor_equality':True,'source300_checkpoint_full_state_SHA_verified':True,'frozen_binding_unchanged':True})
work=rd(R/'review/work_status.json');launch=rd(R/'launch.json');actual=next(x for x in rd(d/'observed_resume_processes.json') if x['ParentProcessId']==launch['child_pid'])
work.update(state='formal_long_training_resumed_after_IO_failure',latest_recovery_utc=now,supervisor_session=92612,supervisor_pid=launch['supervisor_pid'],launcher_child_pid=launch['child_pid'],actual_worker_pid=actual['ProcessId'],audit_waiter_session=15382,server_session=60533,server_pid=89220,old_attempt_exit=1,restore_checkpoint_step=300,replayed_steps=13,expected_actual_updates_if_no_further_recovery=3253,progress_reader='review/journal_view_server.py --status; never open mutable pipeline JSON during training',recovery_receipt='review/recovery_attempt_1/receipt.json',replay_check='review/recovery_attempt_1/replay_check.json')
put(R/'review/work_status.json',work)
m=rd(R/'review/milestones.json');m.update(IO_failure_0_preserved=True,IO_failure_notice_sent=True,recovery_1_pass_utc=now,recovery_1_notice_sent=True,source300_restart=True,replayed_steps=13);put(R/'review/milestones.json',m)
for name in ('后续检查说明.md','followup_source_binding.json'):
 p=R/'review'/name;shutil.copyfile(p,d/('before_recovery_'+name))
intro='''【最新恢复记录，优先于下文旧启动信息】\n2026-10-24原attempt0在绝对313步更新完成后，os.replace进度JSON遇WinError5，退出1。旧日志/失败/退出/未提交状态均完整保留review/recovery_attempt_1。实际完成193步，不是旧pipeline状态残留的192。原worker7480等退出已外部只读CIM确认。200/300检查点完整144键、optimizer步数、有限值及整个1338文件绑定验签通过。\n按完全相同冻结训练代码和配置supervise_long.py --resume从300恢复，301–313共13步重放已核对输入、损失、逐图loss、梯度范数、AMPscale完全相同（replay_check PASS），未保存旧313完整张量，不能宣称313全状态逐位验收。预计新实际总更新3253，唯一轨迹仍3240，开始次数上限3480保持。\n当前supervisor session92612/PID91820、launcher73296、实际worker78900；原session41620退出1，不得复用。审计waiter已重挂session15382，日志audit_attempt1_*，原失败审计和日志保留；当前7951只读服务session60533/PID89220使用review/journal_view_server.py，从只追加journal生成进度，不再打开训练正在原子替换的pipeline_status.json。原普通server84952已核身份后停止。共享删除读取原型fixture失败，已拒绝未应用；journal-only100次隔离读取测试PASS，训练源码/协议/绑定均未变。\n检查训练时请运行 Python -B review/journal_view_server.py --status 读进度，并读run_1_stdout/stderr尾部；不要用Get-Content/普通文件句柄打开可变pipeline_status.json。launch/process稳定元数据可读。后续如再失败先核当前durable退出，不重复launch。确认恢复原因只定位到Windows状态文件原子替换读取占用兼容，不冒称具体占用进程已查明。\n恢复延迟如实记录；新F1仍未产生。全部训练后锁定和552生成/138复用、分组口径与固定1200终点不变。以当前launch、work_status和实际文件为准。\n\n'''
p=R/'review/后续检查说明.md';p.write_text(intro+p.read_text(encoding='utf-8'),encoding='utf-8')
import hashlib
put(R/'review/followup_source_binding.json',{'files':[{'path':'review/后续检查说明.md','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}],'previous_binding_preserved':'review/recovery_attempt_1/before_recovery_followup_source_binding.json','training_binding_unchanged':True,'time':now})
print(json.dumps({'recovery':'PASS','new_completed_absolute_step':max(new),'13_replayed_step_input_loss_gradient_metrics_exact_match':True,'new_worker':actual['ProcessId'],'new_session':92612,'waiter_session':15382,'server_session':60533},ensure_ascii=True))
