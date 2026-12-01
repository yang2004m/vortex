【最新用户条件授权2026-10-25，优先】
当前长程轮先按原冻结1200终点完成、审计与4预选实际读图。用户新同意：若明显改善，再跑一组更长；改善不大则暂停训练，等明天醒来安排。该授权在长程新预测0条时记录为review/conditional_extension_authorization.json，不修改当前冻结训练协议。
明确执行口径：仅A基础/B知识参与资格；固定1200相对各自120，单框F1和全目标F1都至少+0.05绝对值，FN严格减少、FP不增、负图FP每图不增、多框任一命中图数不减；本地数值及4病例真实视觉验收PASS。不得用中间最高值触发。
全部本轮验收后运行review/decide_extension.py，独立重读汇总表写extension_decision.json。若无资格，保存报告/源CSV/复现清单并暂停后续训练，等用户明天指示。若有资格，按固定1200全目标F1等预定顺序，只选一个合格A/B，在独立新根D:/classification/领域文本追加长程验证_20261025另立冻结方案，从其1200全状态恢复至2400（新增最多1200唯一步，含恢复开始上限1320），batch4/语言qv/原数据275和46/原提示/原loss/AdamW1e-4/配对order等保持；不把失败或修改过的配置混入。保留1500/1800/2100/2400checkpoint，全部锁后只评估1800/2400共92次生成；固定2400终点不选最好权重，不重新问框，不改标注，不扩数据或视觉分支。原1200三臂公平对照单独保留；追加一臂计算预算不同，只称后续开发曲线。预检需验冻结源、完整144键与optimizer/scaler/RNG和日期排除；不重复旧真实训练/推理，不恢复旧项目。
仅允许这一组有界追加，结束后无论正负都保存报告并暂停。当前轮仍须完成所有核验和交付。只在达标续训启动、失败/需操作、新真实结果或最终完成时通知，正常无新证据安静。

【最新恢复记录，优先于下文旧启动信息】
2026-10-24原attempt0在绝对313步更新完成后，os.replace进度JSON遇WinError5，退出1。旧日志/失败/退出/未提交状态均完整保留review/recovery_attempt_1。实际完成193步，不是旧pipeline状态残留的192。原worker7480等退出已外部只读CIM确认。200/300检查点完整144键、optimizer步数、有限值及整个1338文件绑定验签通过。
按完全相同冻结训练代码和配置supervise_long.py --resume从300恢复，301–313共13步重放已核对输入、损失、逐图loss、梯度范数、AMPscale完全相同（replay_check PASS），未保存旧313完整张量，不能宣称313全状态逐位验收。预计新实际总更新3253，唯一轨迹仍3240，开始次数上限3480保持。
当前supervisor session92612/PID91820、launcher73296、实际worker78900；原session41620退出1，不得复用。审计waiter已重挂session15382，日志audit_attempt1_*，原失败审计和日志保留；当前7951只读服务session60533/PID89220使用review/journal_view_server.py，从只追加journal生成进度，不再打开训练正在原子替换的pipeline_status.json。原普通server84952已核身份后停止。共享删除读取原型fixture失败，已拒绝未应用；journal-only100次隔离读取测试PASS，训练源码/协议/绑定均未变。
检查训练时请运行 Python -B review/journal_view_server.py --status 读进度，并读run_1_stdout/stderr尾部；不要用Get-Content/普通文件句柄打开可变pipeline_status.json。launch/process稳定元数据可读。后续如再失败先核当前durable退出，不重复launch。确认恢复原因只定位到Windows状态文件原子替换读取占用兼容，不冒称具体占用进程已查明。
恢复延迟如实记录；新F1仍未产生。全部训练后锁定和552生成/138复用、分组口径与固定1200终点不变。以当前launch、work_status和实际文件为准。

# 后续检查说明

本轮用户已明确同意较长GPU训练并分析为什么旧约64%与现分数不同。只推进此有界长程对照，不重启旧实验，不新开agent或应用数学建模角色工作流。

根：D:/classification/领域文本长程预算对照_20261024。Python为D:/classification/教师接口试测_20261023/.venv/Scripts/python.exe。固定绑定SHA bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b（1338项）。

从三个原120步完整检查点恢复，不重训原360步；A基础/B领域知识/C等长度无关。每组继续到1200步，新增3240更新，约17.45遍275图。固定开发评估120/300/600/900/1200；120缓存138条严格复用，新增552条。所有12阶段检查点先统一锁后推理，不看中途分数选权重；终点固定1200，不作最佳成绩替代。

原275训练/46开发的日期与SHA排除保持；46已看过，不能叫新盲测。单框36/多框6/负图4，按人工框数分组，多框仅需任意框严格IoU>.5命中记TP1，成功后多余框不扣分；完全未命中FN1且有预测则FP1。保留全部目标F1、IoU>.3/.7、逐图FP/FN与负图FP/图。不混合这两个F1取平均。

旧约64%为历史39图45框日期OOF（语言LoRA63.53%，加视觉投影64.29%），并非相同模型/分母；原单框34图73.53%曾逐字复现。旧模型在本轮新46图参考53.06%，新120步A51.76%。旧每模型25–27图60步约9遍，新275图120步仅1.75遍，长程才是检验训练预算的对照。历史差异见review/historical_metric_reconciliation.json。

先读protocol、review/work_status、review/milestones、launch/process、results/pipeline_status与launch日志尾部；检查现有会话，不重复启动。Supervisor session41620（PID79836，child52828；实际worker7480）；无GPU审计等待器session38755；7951查看服务session85320。原7946/7947/7948/7950服务不动。仅dtype/加载warning不是失败。沙箱PID空不证明退出，必要已授权外部只读CIM。

冻结code/data/deps/web/protocol/根说明及全部源依赖不可编辑新增或绕hash。review扩展单独签名；review/audit_source_binding绑定审计和只读查看页。预检PASS：963输入重建、三个源checkpoint完整144键/optimizer/scaler/RNG精确往返，合成3次更新恢复后下一步逐位一致；真实预检0/生成0。审计测试曾把sys.exit0当BaseException，原假失败保存review/implementation_history/fixture_exit0_false_failure.json，已在冻结前修正，当前fixture PASS；不重复预检或训练。

健康不重复launch。若失败，先读durable launcher_exit并保留failure/logs，再核checkpoint_index及每个文件SHA；仅有原失败退出receipt才能同配置code/supervise_long.py --resume。每次实际开始更新都入journal，含可能未完成及重放，开始次数上限3480；不得隐藏执行数。若已经有部分generation_journal，runner明确拒绝自动恢复，需要review另行核验完整记录再决定；不重复生成追框。禁止删旧/未知/损坏文件。新产物<=4GiB且D剩余>=20GiB。

GPU完成状态computations_complete_pending_local_audit还不是最终完成。等待器在durable当前supervisor exit0后执行review/audit_long.py：核所有源SHA、3240唯一配对步骤及全部实际执行计数、所有保存checkpoint144键/优化器步数/有限值、552新+138旧原始回答独立NumPy解码/匹配、分组和损失曲线、来源/锁/终态无梯度。输出results/summary.json、learning_curve/grouped_learning_curve/training_loss_curve/per_image_metrics/漏检/计分FP/坐标CSV及长程验证报告.md，状态review/audit_status numeric_complete_visual_pending。仅同作者本地核验，不能叫独立P2。

审计失败先保存错误和原审计源/绑定，再review下单独修复并签名；不改训练源或已锁结果、不重训重推。审计数值成功后实际打开7951页，检查固定stage1200的4预选病例（review/pilot_visual_cases.json）x人工框及三组预测，用真实截图读图，不能程序冒充观察；记录visual_acceptance含实际观察和来源SHA，只声明抽查4病例。检查表格、单框/多框筛选及坐标数据。之后保存简明结论：是否训练损失继续下降、F1是否提高或回落、B是否优于A/C、负图误检是否变差；不把最高中间检查点当固定最终成绩。全部原始结果保留，负结果也交付。

最终生成完整复现文件清单与completion receipt后通知用户，附7951结果页、报告、曲线CSV及实际计数。无独立专家评阅不声称顶会创新证据。没有批准自动架构改动/新提示/第三轮/盲测集替换。完成本轮可行核验后暂停跟进。正常健康无新结果保持安静，只在全部训练完成转推理、新真实结果、失败/需操作、最终交付时更新一次，先查milestones避免重复。
