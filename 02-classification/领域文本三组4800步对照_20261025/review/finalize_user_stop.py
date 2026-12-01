from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, shutil
R=Path(r'D:\classification\领域文本三组4800步对照_20261025')
N=Path(r'D:\classification\涡旋极光知识证据定位论文方案_20261025')
now=datetime.now(timezone.utc).isoformat()
def rd(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
 return h.hexdigest()
def put(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(p):
 p=Path(p)
 return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()] if p.exists() else []
assert rd(R/'review/user_stop_request.json')['supersedes_earlier_4800_training_request']
assert not rd(R/'review/user_stop_processes_after.json')['remaining_training_or_audit_processes']
ex=rd(R/'results/launcher_exit_65584.json');assert ex['exit_code']!=0
assert rd(R/'review/audit_background_exit.json')['exit_code']==1
assert sha(R/'binding.json')=='094aeefb26431a4e00bdf8796ce89425ced11d5217364aae5190207b388aa815'
assert sha(R/'protocol.json')=='9bf0fadd119eebbefc9bf12ec7dd4f648bdeb9c40db7938d7f566c4402c106de'
tr=rows(R/'results/optimizer_journal.jsonl');ge=rows(R/'results/generation_journal.jsonl')
starts=[x for x in tr if x['event']=='started'];completed=[x for x in tr if x['event']=='completed']
started_keys={(x['attempt'],x['arm'],x['absolute_step']) for x in starts}
completed_keys={(x['attempt'],x['arm'],x['step']) for x in completed}
unmatched=sorted(started_keys-completed_keys)
assert len(starts)==313 and len(completed)==312 and unmatched==[(0,'A_basic',1513)]
assert not ge
checkpoints=rd(R/'results/checkpoint_index.json')['records']
for c in checkpoints: assert sha(c['path'])==c['file_sha256']
assert len(checkpoints)==1 and checkpoints[0]['step']==1400
history=R/'review/user_cancellation_history';history.mkdir(exist_ok=True)
for rel in ['review/work_status.json','review/milestones.json','review/后续检查说明.md','review/operator_source_binding.json']:
 p=R/rel
 if p.exists():
  q=history/(p.stem+'_'+sha(p)[:12]+p.suffix)
  if not q.exists():shutil.copy2(p,q)
receipt={'state':'cancelled_by_user','record_type':'intentional cancellation, not completed training or numeric acceptance','time_utc':now,'user_message_id':'01a16f78-aaf5-76c2-8295-d072dba90794','training_complete':False,'final_4800_evaluation_complete':False,'actual_new_optimizer_starts':len(starts),'actual_new_optimizer_completions_recorded':len(completed),'unique_completed_new_steps':len({(x['arm'],x['step']) for x in completed}),'unmatched_started_steps':[{'attempt':a,'arm':b,'step':c,'completion':'not established from durable journal; not claimed finished'} for a,b,c in unmatched],'last_recorded_completed_step_by_arm':{'A_basic':1512,'B_knowledge':1200,'C_unrelated_length_control':1200},'last_verified_saved_new_checkpoint':checkpoints[0],'new_generation_starts':0,'new_generation_completions':0,'no_4800_score_produced':True,'original_1200_results_preserved':True,'frozen_binding_manifest_sha256':sha(R/'binding.json'),'frozen_protocol_sha256':sha(R/'protocol.json'),'full_2424_source_reaudit_performed':False,'raw_supervisor_exit_code':ex['exit_code'],'raw_audit_exit_code':1,'raw_audit_failure_reason':'Preserve failed run; do not score partial curve','raw_failure_records_preserved':True,'audit_failure_is_expected_after_intentional_cancellation':True,'automatic_followup':'PAUSED','automatic_resume_authorized':False,'next_action':'Research design only; no new training has been launched','process_verification':'review/user_stop_processes_after.json'}
put(R/'review/user_stop_receipt.json',receipt)
put(R/'review/completion_receipt.json',receipt)
work=rd(R/'review/work_status.json');work.update(state='cancelled_by_user_research_design_only',time=now,stop_receipt='review/user_stop_receipt.json',automatic_followup='PAUSED',automatic_resume_authorized=False,real_training_observed_at_stop=receipt['last_recorded_completed_step_by_arm'],new_training_started=False)
put(R/'review/work_status.json',work)
m=rd(R/'review/milestones.json');m.update(user_requested_stop=True,user_stop_confirmed=True,automatic_followup_paused=True,no_automatic_resume=True)
put(R/'review/milestones.json',m)
f=R/'review/后续检查说明.md';old=f.read_text(encoding='utf-8-sig')
prefix='【最新人工取消优先：2026-10-25】\n用户最新明确要求停止全部4800训练，转向论文研究主线设计。训练与CPU审计已退出；自动跟进已PAUSED。禁止自动恢复、重启或新训练。review/user_stop_receipt.json记录313次开始、312次有完成记录、A1513完成状态未证、最后提交A1400检查点；B/C保持1200。新增推理0，无4800分数。保留所有旧源、检查点、日志、退出与审计非零记录。审计因主动取消拒绝不完整结果属预期，不改成PASS。新主线设计见D:/classification/涡旋极光知识证据定位论文方案_20261025/研究主线与消融方案.md。以下旧训练说明仅为历史，不再执行。\n\n'
f.write_text(prefix+old,encoding='utf-8')
N.mkdir(parents=True,exist_ok=True)
plan=N/'研究主线与消融方案.md'
assert not plan.exists(),'Preserve existing research plans; do not overwrite.'
plan.write_text('''# 单张涡旋极光图像的知识与视觉证据对齐：研究方案草案

2026-10-25。状态：研究设计，尚未实现新方法、启动新训练或验证创新性。用户现有数据只有单张图像。

## 研究问题与边界

研究问题：在人工框标注有限时，领域形态知识能否通过与局部可核验的视觉证据对齐，提高未见日期上的定位能力并减少困难负例误检？

拟议贡献是可检验的知识使用机制及其证据，而非仅改变提示词或训练步数。该构想还须与已有区域语言对齐、概念监督和知识辅助定位方法作近邻比较，不能目前就声明首创或保证顶刊录用。

只研究图像可见的卷曲、折叠、轮廓连接等形态与范围。单帧不能直接验证真实旋转、涡度、演化过程或因果物理机制。不把S形、闭环或圆形设成每张图必须满足的硬模板。

## 已有1200步结果的用途

原始实验只读：D:/classification/领域文本长程预算对照_20261024。其数值和4病例16面板视觉验收已完成。

| 组别 | 固定1200步全部目标F1 | 单框F1 |
|---|---:|---:|
| A 基础任务提示 | 54.74% | 63.01% |
| B 极光知识提示 | 58.06% | 66.67% |
| C 等长度无关文本 | 53.19% | 59.46% |

这是同一46张已反复观察的开发集结果；不是新的盲测结论，B与A/C差异的日期分组置信区间仍包含零。结果支持进一步检验，不足以证明知识有效。

1200步的三组模型可保留为已有基线及文本内容消融。如果新方案沿用相同275训练图片、人工框、预算和基础设置，可以把其固定模型与新方法在同一新测试集统一评估。若改变训练集、标注版本或训练预算，需增加统一条件下的对照，旧数字仍作为历史预实验，不能直接充当公平主对比。旧模型对新输入的回答必须新评估，不能把46开发图的缓存冒充新测试结果。

4800续训已由用户取消，只有A组延长的部分轨迹；不把未完成三臂试验用于最终性能排名。

## 拟议方法：先定位候选，再核验局部证据

1. 用定位模块或Qwen产生候选区域；其输出仍为候选，不能直接当真值。
2. 在区域内预测少量可观察属性或局部轮廓证据，例如可见卷曲程度、连贯轮廓及与邻近亮弧的关系。属性必须先由人工定义并确认；不使用模型自述作为证据真值。
3. 把文献知识拆成有来源、有适用条件、可标为不可判定的知识条目，与区域证据建立明确对应。
4. 联合定位与证据学习，输出框、知识条目对应证据以及不确定性；缺乏证据时允许拒判。拒判必须计入覆盖率和漏检，不能靠少报框虚增成绩。

先选一个最小可实现的证据机制，不同时堆叠多个新骨干、生成式解释和大量自由超参数。由具体实现和近邻文献比较决定是否需要局部特征对齐损失、属性头或候选一致性评分，现阶段不把这些模块当成已实现。

## 最小消融矩阵

| 对照 | 改变内容 | 回答的问题 |
|---|---|---|
| A/B/C，统一1200预算 | 基础、真实知识提示、等长度无关文本 | 仅文本内容有什么作用？ |
| E 纯视觉证据监督 | 增加人工属性/轮廓监督，使用与完整方法相同的额外头 | 提升是否只是额外人工监督和模型容量带来的？ |
| K 完整方法 | E加知识与局部证据的明确对齐 | 相比同等监督与容量，知识对齐还有收益吗？ |
| K去对齐 | 保留知识、证据监督和相同结构，取消对齐机制 | 新增对齐机制本身是否有用？ |
| K打乱知识对应 | 与K保持文本长度、计算、证据标签和结构，只固定打乱对应关系 | 有效的是语义对应关系还是一般正则化/更多文本？ |

以上是待预算核算的实验设计，不表示已自动启动全部组。额外人工标注数量、模型参数量、实际优化更新、输入长度和推理次数均需逐组报告。错误或打乱知识仅为实验控制，不用于修改正式人工标签。

## 数据与评估先于训练

现有321张确认图片含338个人工框，可继续作为开发资产。新增局部属性/轮廓证据需要人工确认，可先在训练侧做小规模一致性检查；必要时邀请第二位标注者独立评阅一部分。须记录模型辅助标注的来源，避免把模型偏见固化成专家真值。

先审计原始图片的文件SHA、近重复及日期/可识别事件分组，再决定是否有足够未使用日期建立锁定测试集。单有不同文件名或不同SHA不足以保证事件独立。不能把既有46开发图重新命名为盲测；若无法取得足够独立测试资料，应明确限制外推结论。

困难负例须含容易被误认成卷曲的亮斑、普通弧、断裂弧及边界不确定图；标注者可选择不确定，不强迫归类。测试集不得用于挑提示词、挑阈值、挑训练终点。

主指标保留全部目标逐框定位F1与定位精度；单框F1单独报告。按用户定义，多框另报任意预测命中任意人工框strict IoU>0.5的图像级F1，命中后的多余框不扣分，且不得替代全部目标指标或与单框F1平均。另报IoU>0.3/0.7、负图FP/图、拒判覆盖率、漏检、格式异常及计算成本。按日期/事件分组计算不确定性；在预算允许时用重复种子检查稳定性。

## 近期顺序与继续条件

先做近邻文献与现有数据可用性核对，再确定少量属性的标注规范和完整消融预算；之后才冻结新协议并训练。新机制应首先通过局部证据可核验性检查，再看未见日期的定位、负例误检及全目标指标。若完整机制不能超过同等人工监督的纯视觉对照，不把提升解释成领域知识贡献，照实记录负结果并修正研究假设。

1200步是当前可用的预算基线，不预设一定最优。是否增加训练长度应由提前定义的训练/开发方案决定，不使用最终测试集来决定。

## 参考与溯源

- Conditional Prompt Learning for Vision-Language Models（CoCoOp，CVPR 2022）：https://arxiv.org/abs/2203.05557 。说明条件提示与泛化已是已有研究方向；其任务主要是CLIP分类，不能直接当作Qwen框定位的证据。
- 现有实验数据：D:/classification/领域文本长程预算对照_20261024/review/completion_receipt.json 。
- 原始研究限制与指标对应：同目录review/实证分析与续训决定.md及review/historical_metric_reconciliation.json。

该路线目前是值得检验的假设。顶刊潜力取决于近邻工作差异、可靠人工证据、独立测试、困难负例表现与可复现机制，无法由现有开发集分数保证。
''',encoding='utf-8')
put(N/'研究状态.json',{'state':'design_only_no_new_training','time_utc':now,'source_user_message_id':receipt['user_message_id'],'cancelled_4800_root':str(R),'old1200_root':r'D:\classification\领域文本长程预算对照_20261024','old1200_is_development_evidence':True,'new_method_implemented':False,'new_training_started':False,'test_set_locked':False,'proposal_sha256':sha(plan)})
tracked=['review/user_stop_request.json','review/user_stop_worker_identity.json','review/user_stop_processes_after.json','review/user_stop_receipt.json','review/completion_receipt.json','review/work_status.json','review/milestones.json','review/后续检查说明.md','review/finalize_user_stop.py','results/launcher_exit_65584.json','review/audit_background_exit.json','review/audit_failure.json','results/optimizer_journal.jsonl','results/checkpoint_index.json']
put(R/'review/user_stop_record_binding.json',{'scope':'Post-cancellation operator records only; does not alter frozen training binding','time_utc':now,'files':[{'path':x,'sha256':sha(R/x)} for x in tracked if (R/x).exists()],'research_plan_path':str(plan),'research_plan_sha256':sha(plan),'no_gpu_training_started':True})
print(json.dumps({'state':receipt['state'],'new_started':len(starts),'new_completed_records':len(completed),'unmatched_step':1513,'new_generations':0,'saved_checkpoint_step':1400,'research_plan':str(plan),'new_training_started':False},ensure_ascii=True))