# 新版正式实验启动记录

- Run ID：formal-v2-20261115。
- 启动时间：2026-11-15 14:57:52（北京时间）。
- 服务器工程：/root/AuroraAlign-ECPR。
- 实时状态：runs_v2/formal-v2-20261115/status.json。
- 调度日志：runs_v2/formal-v2-20261115/supervisor.log。
- 当前推理日志：runs_v2/formal-v2-20261115/fold0_val_probe.log。
- 启动命令：`python -u experiments/run_formal_v2.py --run-id formal-v2-20261115`。

## 启动前检查

服务器 14 项测试通过。五个 D8 权重与 Windows 原 CDG E3 seed0 权重的 SHA256 一致；原训练代码明确只用当前外层折的 inner-train 事件训练。原 fixed_outer_cv 与 inner_folds 表和本工程表逐字段一致。利用原始训练代码、元数据、日志与划分重建 provenance 清单，并明确注明这不是训练当时直接导出的样本记录。所有证据文件和哈希均已保存，未改动原 CDG 项目。

完整开发验证的各折正图数为 28、18、30、24、18。运行前将最低正图数门槛由 prototype 的 20 固定为 18，使所有现有折具备进入验证的可能；未根据教师结果调整。其余配置不变。代码、配置在任何新推理前已用 protocol_lock.json 与 source_snapshot.zip 冻结。

## 执行顺序

先运行 fold0 全部 67 张验证图（28 正 / 39 负），18 边、4 组提示、完整 AB/BA，共 9,648 次真实调用，不带 --limit。prepare 已成功：provenance_verified=True、smoke=False。确认前 196 条原始生成已真实写入 JSONL，GPU 正在推理。

每折顺序为 prepare → probe → analyze → 检查开发门控 → 通过后运行该折 test；然后进入下一折。任一开发门控不通过则记录 stopped_gate 并停止扩展；程序异常记录 failed；只有五折测试全完成才生成 fivefold.json。不会绕过门控执行学生蒸馏。

这是启动记录，不是完成报告。耗时随实际输出长度变化；按最初吞吐，首轮开发验证预计为数十分钟。后台进程独立于 SSH 会话，不依赖聊天窗口保持打开。
