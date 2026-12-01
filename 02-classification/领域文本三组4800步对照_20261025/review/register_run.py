from pathlib import Path
import json,hashlib,importlib.util
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
assert sha(R/'binding.json')=='094aeefb26431a4e00bdf8796ce89425ced11d5217364aae5190207b388aa815'
assert sha(R/'protocol.json')=='9bf0fadd119eebbefc9bf12ec7dd4f648bdeb9c40db7938d7f566c4402c106de'
assert rd(R/'review/preflight.json')['state']=='PASS'
spec=importlib.util.spec_from_file_location('journal_status_register',R/'review/journal_view_server.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);status=m.status();assert status['state']=='training' and status['new_optimizer_updates_completed']>0
with (R/'results/state_journal.jsonl').open(encoding='utf-8') as f:first=json.loads(f.readline())
l=rd(R/'launch.json');aud=rd(R/'review/audit_background_process.json');web=rd(R/'review/server_background_process.json');now=datetime.now(timezone.utc).isoformat()
receipt={'state':'PASS_FORMAL_GPU_TRAINING_OBSERVED','time':now,'root':str(R),'binding_sha256':sha(R/'binding.json'),'binding_items':2424,'supervisor_session':11337,'supervisor_pid':l['supervisor_pid'],'launcher_child_pid':l['child_pid'],'actual_worker_pid':first['pid'],'audit_waiter_session':89416,'audit_wrapper_pid':aud['supervisor_pid'],'audit_launcher_pid':aud['launcher_pid'],'server_session':77130,'server_wrapper_pid':web['supervisor_pid'],'server_pid':web['launcher_pid'],'results_url':'http://127.0.0.1:7952/review/index.html','real_training_observed':status,'new_updates_nominal':10800,'old_trajectory_updates_reused':3600,'fixed_source_step':1200,'fixed_final_step':4800,'new_generations_budget':414,'old_raw_outputs_bound_reuse':690,'synthetic_preflight_updates':3,'real_preflight_updates':0,'preflight_generations':0,'no_fresh_blind_test_claim':True,'old_experiments_read_only':True,'new_prompt_not_authorized_by_advice_question':True}
put(R/'review/launch_receipt.json',receipt);put(R/'review/work_status.json',dict(receipt,state='formal_three_arm4800_training_running'))
put(R/'review/milestones.json',{'preflight_PASS':True,'formal_GPU_started':True,'startup_notice_sent':True,'all_training_complete_notified':False,'numeric_results_notified':False,'final_delivery_notified':False,'original_source1200_reused':True,'no_automatic_beyond4800':True})
notes=f'''【当前任务优先：用户2026-10-25明确要求三组都训练到4800】
根：{R}。旧1200轮已完整完成并停止；用户新的明确命令取代旧条件2400停止，不重启旧项目。当前三组A基础/B极光知识/C等长度无关文本，从各自原1200完整144键adapter+optimizer+scaler+RNG到固定4800。新增唯一10800，旧3600轨迹复用；旧13恢复重放留在源项目，不冒充本轮执行数。预检963输入重建、3组1200往返逐位一致和合成下一步恢复PASS；本轮仅3次合成优化，真实预检0、生成0。日志source120_exact_restored仅是旧打印字段名，实际c.step与optimizer均检查1200，见preflight.source1200_states。

冻结绑定SHA094aeefb26431a4e00bdf8796ce89425ced11d5217364aae5190207b388aa815共2424项，protocolSHA9bf0fadd119eebbefc9bf12ec7dd4f648bdeb9c40db7938d7f566c4402c106de。commonSHA c382b724148ebcd4a40ac4ccba62eb7cea001853504afcd9fdc3e4e4e9d63055与旧数值核心字节一致；code/data/deps/web/protocol/根说明和绑定源不可编辑新增或绕hash。必要review修复保留旧失败/代码/绑定并另签，不改训练、不重训重推。

正式supervisor session11337/PID{l['supervisor_pid']}，launcher{l['child_pid']}，actualworker{first['pid']}。CPU审计waiter session89416，wrapper{aud['supervisor_pid']}，launcher{aud['launcher_pid']}，运行review/audit_4800.py --wait，日志audit_stdout/stderr。7952只读server session77130，wrapper{web['supervisor_pid']}，实际server{web['launcher_pid']}，review/journal_view_server.py；日志server_*。不要重复启动任何进程。原7946/7947/7948/7950/7951服务和全部标注/旧实验只读。新页http://127.0.0.1:7952/review/index.html。

先读protocol、review/work_status、milestones、launch/process和run_0日志尾部。进度只运行 D:/CodexEnvs/classification/python.exe -B review/journal_view_server.py --status，从只追加optimizer/generation journal推导；不要创建或读取任何GPU正在替换的pipeline进度文件。新GPU已不写可变pipeline_status.json；HTTP的同名路由是虚拟journal结果。读取checkpoint_index只在训练退出或确有需要时，不轮询它。每200步完整checkpoint，各组1400至4800共18份，常规54份；失败保留日志、error、未提交文件，先证明当前durable退出（沙箱PID空不等于退出，必要外部只读CIM），核绑定/索引/文件SHA再同配置supervise_long.py --resume。禁止删除旧/未知/损坏文件、隐藏重放。有部分generation_journal时runner拒绝自动恢复，先核全原始调用，不重复生成追框。开始上限11280含恢复；总wall24h从initial_started_unix算含全部尝试；产物<=4GiB，D剩余>=20GiB。

训练275图，46已看过的开发图（36单框/6多框/4负图），同日期/SHA排除，同seed26样本序列延长且前1200逐条一致，三组paired。原prompt/AdamW1e-4/constant/batch4/语言qv LoRA/冻结视觉/原loss不变；这不是新增论文全文语料。用户后续讨论改提示、顶刊建议仅为咨询，当前未授权改此已冻结实验，不中途替换提示。用户说明目前只有单张图片，不能推称真实旋转或物理涡度，也没有授权新实验。

全部三组4800完成后统一锁2400/3600/4800共9状态，再414次新开发生成；保留旧120/300/600/900/1200共690回答逐条SHA严格复用，不重推旧结果。固定最终4800，不按中间最好F1挑权重/seed/阈值；greedy160tokens/90秒，[]/异常/截断如实留存，不重问框。单框普通逐框F1；多框任意预测命中任意人工框strictIoU>.5即TP1，命中后额外框不扣分；全未中FN1且有预测FP1。全目标逐框F1、IoU>.3/.7、负图FP/图、格式失败率、漏检/计分FP与原图xyxy坐标均保留，不混合单/多F1平均。

GPU computational pending不等于验收。当前supervisor durable exit0后，已有CPUwaiter自动核2424源、10800唯一配对步骤和实际开始/完成（含重放/不明开始），所有保存checkpoint144键/optimizer计数/有限值、原1200历史prefix不变、全部锁先于推理、414新+690旧回答独立NumPy解码计分与原图SHA/CSV一致、终态无梯度。输出summary/学习曲线/分组/损失/逐图/漏检/计分FP/坐标CSV、4800步验证报告.md、review/numeric_audit.json PASS。仅同作者本地核验，不能叫独立P2。审计若源程序问题先保存旧源/旧绑定/失败再review单独修复并签名，不碰已锁训练或重复生成。

数值PASS后实际浏览7952 stage4800，4预选病例review/pilot_visual_cases.json×人工及3模型共16面板，真实截图读图并保存visual_acceptance含观察/来源SHA；不能程序假装读图，不能说46全已读。核单/多/负分组36/6/4和原440坐标。对比1200与4800固定终点，分析B-A/B-C、训练损失/F1回落、误检负图多框、bootstrap和已用开发集限制。旧64%分母/模型不同，不能直接排名。生成全复现清单/completion receipt后交付7952、报告/曲线/原图坐标和真实执行计数，随后暂停跟进，不自动再加时或改提示。只在三组全训练转推理、新真实结果、失败需操作、最终交付时通知一次，先读milestones去重。健康无新证据安静，不在聊天里等13小时。不新开agent，不用数学建模角色工作流。
'''
(R/'review/后续检查说明.md').write_text(notes,encoding='utf-8')
put(R/'review/operator_source_binding.json',{'scope':'Operator launch and followup instructions, separate from frozen training','files':[{'path':n,'sha256':sha(R/n)} for n in ['review/register_run.py','review/launch_receipt.json','review/后续检查说明.md','review/background_source_binding.json']]})
print(json.dumps({'state':receipt['state'],'supervisor_pid':l['supervisor_pid'],'actual_worker_pid':first['pid'],'observed_arm':status['arm'],'absolute_step':status['absolute_step_completed'],'new_completed':status['new_optimizer_updates_completed'],'results_url':receipt['results_url'],'frozen_binding_unchanged':True}))
