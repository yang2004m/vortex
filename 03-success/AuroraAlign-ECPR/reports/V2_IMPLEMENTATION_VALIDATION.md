# v2 重构与验证

已将默认 run_all.py 切换到 v2，新增 run_v2.py、src/ecpr_v2、configs/protocol_v2.yaml、README_V2.md。旧 experiments 和历史科研结果保留。服务器部署路径为 /root/AuroraAlign-ECPR；正式结果与 smoke 产物按 runs_v2/run-id/fold/split 隔离。

修复的主链路包含：当前评估折 checkpoint 统一评分；训练来源审计；按事件分组的 train/val/test 不交叉检查；候选/图哈希；非星形连通骨架与轮流选边；完整 AB/BA；相同模板的文本对照；严格 JSON 与 EOS 截断检查；按实际输入内容的缓存与失败重试；交换冲突弃权；归一化胜率；零均值纯 BT 与带 D8 先验 BT；收敛检查；验证集选正则/阈值；机器可读门控；强制五折完整性的汇总入口。

## 实际验证

- 本地和云服务器：14 tests passed。
- 最终代码 run-id：smoke-v2-release，fold0 验证集，1 正图 + 1 负图。
- 4 个提示条件 × 18 条边 × 2 个顺序 × 2 张图 = 288 次真实 4B 比较。
- 严格解析率 100%，已保存原始生成、完整输入键、候选、边、逐图预测、pair_metrics.csv 和 analysis.json。
- 重跑 probe：REQUESTED 288; PENDING 0，未重新加载模型进行生成。
- 请求该 smoke 运行的 test 阶段：以退出码 1 拒绝，错误为 Development teacher/graph gates failed; test inference forbidden。
- 完成正图 IoU、负图评分、NMS/无 NMS、事件 bootstrap 和拒检阈值分支的真实运行验证；另有合成数据端到端回归测试。

## 结果边界

这些是软件链路验证，不能用两张图评估科学假设或选择提示。真实训练来源证明缺失，运行自动标为 exploratory_only；没有伪造证明或绕过门控。未运行新的正式五折、学生蒸馏或 Top20/40 扩展。第三批实验仍应以可靠性和定位增量通过后为前提。

最初没有结构示例的提示导致大量输出缺 visibility；旧解析器会补默认值。最终提示明确字段结构且 v2 禁止补齐，288 条输出全部完整通过。初始失败日志仍在服务器，未替换为最终成功日志。

最终验证产物已同步到本地 runs_v2/smoke-v2-release 和 logs/v2。运行方法和 provenance 文件要求见 README_V2.md。
