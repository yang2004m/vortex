# 独立 M1：PASS

已只读复核定稿模型合同、实际模型/损失/采样/runner/binding 接口及17项输入 SHA。原族过滤、清单 schema 和外部域名/数量问题已修复；当前无未决 P0/P1 模型合同问题。

详细证据、输入快照和 P1 条件见 [m1_acceptance.json](m1_acceptance.json)，SHA-256：`0f6715af3bed6b8a0fa9b1e6399f79d2235c0edc751c6d63c74ec3a06a4b2605`。旧 pending 原件已保留在 `archive/m1_pending_pre_final_20261018.*`。

未占 GPU、未改主输入或代码。M1 不替代独立 P1；只有后者也 PASS 才可正式启动长训练。本轮仅验证冻结通用特征上的有限任务适配和历史零样本诊断，后续新真实空间标注及新事件验收仍未完成。
