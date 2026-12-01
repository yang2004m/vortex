from pathlib import Path
import json,hashlib,sys,importlib.util
from datetime import datetime,timezone
R=Path("D:/classification/领域文本三组2400步对照_20261025")
def rd(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
sessions={"supervisor":int(sys.argv[1]),"audit":int(sys.argv[2]),"server":int(sys.argv[3])}
assert rd(R/"review/freeze_receipt.json")["state"]=="PASS"
binding=sha(R/"binding.json");protocol=sha(R/"protocol.json")
spec=importlib.util.spec_from_file_location("current2400status",R/"review/journal_view_server.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
status=m.status();assert status["new_optimizer_updates_completed"]>0 and status["state"]=="training"
first=json.loads((R/"results/state_journal.jsonl").read_text(encoding="utf-8").splitlines()[0])
l=rd(R/"launch.json");aud=rd(R/"review/audit_background_process.json");web=rd(R/"review/server_background_process.json")
receipt={"state":"PASS_FORMAL_GPU_TRAINING_OBSERVED","time":datetime.now(timezone.utc).isoformat(),"root":str(R),"binding_sha256":binding,"protocol_sha256":protocol,"binding_items":len(rd(R/"binding.json")["files"]),"supervisor_session":sessions["supervisor"],"supervisor_pid":l["supervisor_pid"],"launcher_child_pid":l["child_pid"],"actual_worker_pid":first["pid"],"audit_waiter_session":sessions["audit"],"audit_wrapper_pid":aud["supervisor_pid"],"audit_launcher_pid":aud["launcher_pid"],"server_session":sessions["server"],"server_wrapper_pid":web["supervisor_pid"],"server_pid":web["launcher_pid"],"results_url":"http://127.0.0.1:7955/review/index.html","real_training_observed":status,"new_unique_updates":3600,"fixed_start":1200,"fixed_final":2400,"new_generations_budget":276,"old_raw_outputs_bound_reuse":690,"development_loss_forward_calls":414,"synthetic_preflight_updates":3,"real_preflight_updates":0,"preflight_generations":0,"no_fresh_blind_test_claim":True,"old_experiments_read_only":True,"cancelled4800_remains_cancelled":True}
put(R/"review/launch_receipt.json",receipt);put(R/"review/work_status.json",dict(receipt,state="FORMAL_THREE_ARM_2400_TRAINING_RUNNING"))
put(R/"review/milestones.json",{"preflight_PASS":True,"formal_GPU_started":True,"startup_notice_sent":True,"all_training_complete_notified":False,"numeric_results_notified":False,"failure_notice_sent":False,"final_delivery_notified":False,"no_automatic_beyond2400":True})
old=(R/"review/后续检查说明.md").read_text(encoding="utf-8")
notes=f"""【最新正式2400任务，优先于所有旧4800与条件2400指令】
用户2026-10-25新命令：我不是有300多张标记好的图片嘛？用那个数据集，跑2400步。已明确告知沿用三组A基础/B原极光知识/C等长无关文本；每组从完整1200继续到总2400，新唯一3600，不是再加2400。根{R}，原1200全部只读，取消的4800不重启，其A1512部分状态不用于本轮。

冻结绑定SHA {binding}，共{receipt['binding_items']}项；protocolSHA {protocol}。训练数值核心common.py与原1200字节相同，SHA c382b724148ebcd4a40ac4ccba62eb7cea001853504afcd9fdc3e4e4e9d63055。code/data/deps/web/protocol/根README及绑定源禁止修改或绕签名；review修复须保留旧失败、旧源码、旧绑定并另签。

正式GPU supervisor session{sessions['supervisor']}/PID{l['supervisor_pid']}、launcher{l['child_pid']}、实际worker{first['pid']}；CPU本地审计waiter session{sessions['audit']}、wrapper{aud['supervisor_pid']}、launcher{aud['launcher_pid']}，运行review/audit_2400.py --wait；只读7955服务session{sessions['server']}、wrapper{web['supervisor_pid']}、server{web['launcher_pid']}。不要重复启动，不新开agent或数学建模角色工作流。原7946至7954服务保留，全部旧实验及标注只读。

先读protocol、review/work_status、milestones、launch/process及logs/run_0_stdout/stderr尾部。进度只运行 D:/CodexEnvs/classification/python.exe -B review/journal_view_server.py --status，从追加journal导出；不读取/写入正在原子替换的pipeline_status，不轮询checkpoint_index。HTTP同名路由是虚拟状态。GPU已实际完成至少{status['new_optimizer_updates_completed']}个新更新，本轮已进入正式训练。

数据为321张人工确认图338框，维持275训练/46开发（36单框/6多框/4负图）日期/SHA隔离；开发集已经看过，不能称盲测。原seed26配对顺序延长，前1200逐条相同，batch4/AdamW1e-4/constant/原prompt/语言qv LoRA/冻结视觉/answer-only CE不改。每组固定2400终点，不选最好中间分数。各组1400/1600/1800/2000/2200/2400共18常规全状态检查点；统一锁住1800/2400共6评估状态后才做开发损失与预测。

新增验证损失：固定1200/1800/2400×三组×46图，414次无梯度teacher-forced前向，0优化/0生成。冻结data/development_loss_input_manifest.json绑定138监督输入/标签SHA。不能以开发损失调参或提前停。随后1800/2400两阶段276新greedy生成，旧120/300/600/900/1200共690逐条SHA缓存复用，无追问追框。单框和多框任意命中F1分开，多框任一预测strictIoU>.5命中任一人工框TP1且额外框不扣分；完全未中FN1、有预测再FP1。另保留全目标逐框F1、IoU>.3/.7、负图FP/图、FP/FN/格式失败和原图连续xyxy坐标。

预算新唯一3600、含人工恢复开始最多3840；wall12小时含所有尝试，新产物<=4GiB，D剩余>=20GiB。预检已完成963旧输入+138验证监督输入，三源完整144键/optimizer/scaler/RNG精确恢复，合成3步下一步恢复逐位一致；真实预检0/生成0。不要重复预检或重做旧真实更新。若失败，先证当前durable supervisor退出，保留error/log/attempt，核绑定/最新完整checkpoint全部SHA再同配置supervise_long.py --resume；沙箱PID空不证明退出，必要外部只读CIM。出现部分generation_journal或development_loss_journal时禁止自动恢复，先核全部原记录，不重复生成或隐去前向/更新重放。绝不删除旧/未知/损坏文件。

当前supervisor durable exit0后，已有waiter自动逐条核3600唯一更新与实际开始/完成、18检查点144键/optimizer步数/有限值、旧1200历史prefix、276新+690缓存原始回答独立NumPy解码匹配、所有321源图SHA/CSV/锁时序/无梯度。验证损失414原记录、输入/检查点SHA与图像/token加权汇总另外核验，日志中无原始logits，不声称独立重算CE。输出2400步验证报告.md、学习/分组/训练损失/验证损失/逐图/漏检/计分FP/原坐标CSV、summary/gallery以及review/numeric_audit.json和development_loss_audit.json PASS。仅同作者本地数值核验，不叫独立P2。

数值PASS后实际浏览 http://127.0.0.1:7955/review/index.html，核stage2400四个原预选病例review/pilot_visual_cases.json×人工和三组16面板，真实截图读图、核单框/多框/负图筛选及原坐标；保存visual_acceptance含真实观察/源SHA，不程序冒充，不声称全46已读。保存简洁实证分析：1200→1800→2400训练与验证损失是否下降、F1/FP/FN是否改善或回落、B对A/C、多框/负图变化；不同F1不能平均，也不把中间最高值当固定最终。生成复现清单和completion receipt，给用户7955、报告/曲线/坐标与真实计数，随后暂停本跟进；不再自动延长/改提示或恢复4800。

健康无新里程碑保持安静，不在聊天中等待数小时。仅全部训练完成转评估、真实新结果、失败需操作、最终交付各通知一次，先读/更新milestones去重。保留原1200的13步恢复重放、取消4800的312完成/1不确定开始在历史来源中，本轮独立计数。
"""
(R/"review/后续检查说明.md").write_text(notes+"\n\n"+old,encoding="utf-8")
shutil=__import__("shutil");shutil.copy2(Path(__file__),R/"review/register_2400.py")
put(R/"review/operator_source_binding.json",{"scope":"Operator launch and followup separate from frozen training","files":[{"path":n,"sha256":sha(R/n)} for n in ["review/register_2400.py","review/launch_receipt.json","review/后续检查说明.md","review/background_run.py","review/prepare_audit_report.py"]]})
print(json.dumps(receipt,ensure_ascii=True))

