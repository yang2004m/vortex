# AuroraEvidence-300

300训练图（002=270，001=30），嵌套保留上一轮100训练图。原验证20、测试20及其监督文本保持不变，日期与SHA隔离。模型、Qwen编码协议及常规40epoch设置沿用100图实验；另加full_stepmatched，两种子均限制为原100图实验的640次更新，以区分数据规模和更新次数。

训练不使用JSON类别。主评价仍是未审核JSON建议框的文本条件定位一致性，不是涡旋真实检测精度。测试集已在上一轮查看，规模比较为探索性，不作为新盲测。

复现：先运行`D:/success/.venv/Scripts/python.exe prepare_expansion.py`，再运行`D:/success/.venv/Scripts/python.exe run.py --stage all`。输入清单冻结，复用经哈希核验的上一轮缓存，不覆盖旧实验。
