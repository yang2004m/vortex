# 本次候选框复核接续说明

只处理D:/classification/1200步候选框局部复核对照_20261026。用户批准“测试一下这个方案，采用1200步，要与先前进行对比”，随后问是否需要后训练。已明确告知并采用已有三组正式1200步检查点；本轮追加训练0步。原训练、取消4800、2400与形态标注工具都保持只读，不自动后训练。

固定绑定79d4473c86a75bf6b42dd119ac2374dba23aa58e2954cff40e659fd1edbc68dd，共1788项。原根D:/classification/领域文本长程预算对照_20261024的binding bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b，1338项已全SHA核验。三份1200完整状态144 LoRA键、144优化器状态、step1200、有限值和scaler/RNG存在均PASS；这里只加载适配器作推理，不恢复训练。

三组旧原始定位回答138份严格缓存复用，47/45/46共138个候选框；每框same_global/same_local/base_local三次判定，共414个候选判定。精确相同输入复用2次，所以唯一真实新生成412次，绝不重复生成补足次数。所有视图和全部推理提示在生成前锁定；相同双图448×448与同一文本，整图对照重复整图，局部第二视图固定1.5倍扩边。base_local关闭LoRA但与其他条件共享预训练骨干，不是独立专家。

主规则只删除合法明确reject；support/uncertain/invalid/超时/token cap都保留。support-only只作预定敏感性分析，不挑高分替代主规则。不重定位、不移动/新增框，不改变GT。旧GT可能漏标，FP仅未匹配参考框，不是人工已确认的错误目标，模型二次回答不自动变人工真值。

只用python -B code/view_server.py --status读追加events.jsonl。不要打开尚在原子写入的结果状态；HTTP7958只在audit_exit稳定后提供summary/gallery。每条实际生成先记start后记complete，记录raw/token IDs/输入SHA/原图坐标。worker只读取任务而不读取评估GT。没有自动恢复；如失败先核durable worker_exit/supervisor_exit、保留所有错误/原始记录，再审计所有已开始和已完成调用，禁止静默重问。

当前supervisor session61879，PID91224；worker56516；7958只读服务85028。不重复启动。supervisor等待worker后自动启动CPU code/audit.py，无需新waiter。日志logs/worker_stdout.log、worker_stderr.log与audit_stdout/stderr.log。预算0新优化，2次合成兼容前向、0预检生成/0真实预检前向，最多412实际生成；wall3小时、新产物2GiB、D剩余20GiB。

worker durable exit0且audit_exit/supervisor_exit均0后，核numeric_audit PASS。必须真实浏览7958原4预选病例×三组，比较人工框、原框、整图复核、局部复核、原始Qwen复核，读原文、原坐标和单/多/负筛选，保存真实观察与源SHA；不冒充全46已读。报告已预先写明数值PASS仍待真实读图。最终补复现清单、artifact manifest与completion receipt，说明原基线复现、实际调用/精确复用、各类判定/格式失败、保留率、计分FP下降和真目标误删。仅同作者本地核验，不称独立P2、独立测试或知识理解证明。

原跟进automation ppcam-1-2-4-5仍PAUSED。不得恢复旧自动化或训练。当前轮完成后停止，不自动追加后训练。不要新开agent或数学建模角色流程。
