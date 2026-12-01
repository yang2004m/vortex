# 首轮评估与报告契约

本契约仅约束新实验目录。旧实验数据和原模型源码均只读。第一版输出阶段 Markdown 和源 CSV，暂不正式绘制科研图；报告生成不意味着训练或最终验收完成。

## Python 接口

`code/evaluate.py`：

- `eval_predictions(predictions, gt_boxes, iou_threshold=.5)`：每张图一组原图坐标预测与真实框；预测字典包含 `x1,y1,x2,y2,score`，GT 为四元素连续 xyxy；返回汇总 TP/FP/FN/precision/recall/f1 和逐图匹配。
- `evaluate_model(model, records, device, batch_size=4, size=224, score_threshold=.3, *, iou_threshold=.5, topk=10, nms_iou=.3, decoder=None)`：RGB 转 float32 [0,1]，PIL BILINEAR 拉伸到 224；调用 `model.decode_detections` 后还原原图坐标。不做 min-max 或按图置信度归一。不修改模型权重，结束时恢复模型的 train/eval 状态。
- 输入 `records` 每项至少 `path`。有真实框时 `boxes=[[x1,y1,x2,y2],...]`；无框负图必须标 `negative_group=true` 或非空组名。`boxes` 缺失、null 或空列表且没有该显式标记时属于未标空间真值，保留预测但不参与任何定位汇总。负组同时带正框立即报错。
- 支持 `id,group,width,height,sha256,bytes`。每图始终重新读取实际尺寸及字节 SHA；已提供的尺寸、SHA 和 bytes 必须匹配，否则停止。坐标必须有效、有限且位于原图范围。
- `decoder` 仅用于 CPU 性质检查的依赖注入。正式推理使用模型组提供的固定译码函数。

严格 IoU `>.5`，一对一最大匹配先最大化 TP 数量，再最大化已匹配 IoU 之和。连续坐标面积不加一。汇总框计数后计算 `F1=2TP/(2TP+FP+FN)`，不平均每图 F1。显式负集或全空集的 recall/F1 为 null；没有预测时 precision 为 0。`eval_predictions` 是底层已标注接口，允许显式空 GT 列表；`evaluate_model` 对来源记录另做上述负组区分。

固定主置信度阈值 0.3；0.1 / 0.5 可预注册为描述性诊断，不选其最优值。39 张历史图不用于选择 epoch、阈值或参数。记录只含无框负组时可报告 FP/图，不能写负图 F1。

## 输入 JSON schema

`results/training_summary.json`：

```json
{
  "stage": "pilot",
  "runs": [
    {
      "arm": "example",
      "seed": 2026,
      "stage": "pilot",
      "status": "complete",
      "completed_steps": 1500,
      "planned_steps": 1500,
      "completed_epochs": null,
      "planned_epochs": null,
      "primary_checkpoint": "final_step1500",
      "final_sha256": "...",
      "strict_reload": true,
      "history": [{"step": 1, "loss": 0.0}]
    }
  ]
}
```

示例 `history` 仅示意第一行；实际必须含 step 1 到 completed_steps 的连续完整记录。首轮主进度是 optimizer step：每臂固定 1500 次优化器更新，不称为 1500 epochs。报告优先读取 `planned_steps/completed_steps`，只有这两字段都为空时才兼容旧 `planned_epochs/completed_epochs`。完成数要求 status=complete/completed 且所选单位的完成进度等于正整数计划进度，不能因 null epoch 把已完成1500 steps误报为0次完成。`primary_checkpoint` 原样保存（本轮 `final_step1500`）；`final_sha256` 为正式摘要字段，兼容 `final_sha` 别名且二者同时存在必须相同。`history` 为 runner 当前接口；兼容 `training_history` 别名。每步所有实际损失和诊断字段原样导出，不平均成虚构 epoch。

`results/evaluation/*.json` 每个直接 JSON 都应是一个评估结果。暂不把无关 manifest 或执行状态写进该目录。调用方在 `evaluate_model` 返回对象顶层补：

```json
{
  "arm": "example",
  "seed": 2026,
  "stage": "pilot",
  "domain": "synthetic",
  "group": "validation",
  "checkpoint_sha256": "...",
  "settings": {"score_threshold": 0.3},
  "aggregate": {"TP": 0, "FP": 0, "FN": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0},
  "per_image": []
}
```

上面是字段示意；真实 `aggregate` 和 `per_image` 必须来自同一评估，逐图计数需与汇总一致。`per_image` 每项含 `evaluated` 和 `metrics`；未标图 `metrics=null`，已标图为 TP/FP/FN 字典。完整字段由 `evaluate_model` 自动生成。推荐域名：`synthetic`、`aurora_diagnostic`、`aurora_negative`。`results/pipeline_status.json` 至少含 `status`，报告原样标示，不自行提升为 complete。

## 首轮报告

`code/report.py` 的 `build_report(root:Path)`：

- 读取上述三个输入，实际数据不存在就显示未完成；缺文件不补造结果，JSON 错误或基本汇总不一致写入 `read_or_render_errors`。
- 写 `reports/阶段结果.md`，五个 `reports/source/*.csv`（training_runs、training_history、evaluation_summary、per_image_metrics、prediction_boxes），以及包含源/输出 SHA 的 `reports/report_status.json`。training_history 每行对应一个实际 optimizer step，保留 arm、seed、stage、进度单位、主 checkpoint、step 及原始 loss/分项指标；legacy epoch 字段可保留但不与 step 互换。
- CSV null 留空，JSON null 保留。正图、负图、未标图、合成域、真实域分开列示。报告不自动宣布胜出、不自动继续训练、不宣称外部泛化。
- `checks/evaluation_test.json` 为小规模 CPU 检查记录，覆盖严格阈值边界、多预测一对一匹配、最大基数优先、总 IoU 次目标、无 GT null 规则、未标图排除、非方形原坐标还原、输入 hash 拒绝和模型状态恢复。
- `python -B code/report.py --self-test` 为不触碰正式结果的 CPU 报告检查，临时 fixture 限 checks 内，结果写 `checks/report_test.json` 并记录 report.py SHA；覆盖1500-step完成数、逐step导出、主checkpoint、SHA别名、legacy兼容、step优先、缺步报错、负图null、错误F1和NaN拒绝。
- 解释范围固定为：官方冻结通用视觉编码器、小规模有出处公共便利样本无标注重建、合成定位/几何监督、真实训练子集无标注重建适配；39图45框为未用于训练的历史真实零样本诊断，40图为旧非专家负组误报诊断。不能称为大规模通用视觉预训练、完整编码器域适配、专家新事件验证或整个真实定位任务最终完成。

## 后续科研图契约（本阶段不出图）

正式出图前由主代理依科研可视化技能做数据剖析、图型选择、真实读图及最终文件/字体审计。只对已存在的数据出图，不为凑数绘制空图。

| 图 | 论证目标 | 必需源 | 必须防止的误解 |
|---|---|---|---|
| 1 数据组成 | 呈现实际训练域、已标/未标样本覆盖 | 实际 manifest 与采样日志 | 星系/血管等标签不得冒充极光空间真值 |
| 2 形态分布 | 展示曲率、连接、断裂与绕转的实际采样 | 合成生成参数/样本 | 不把生成规则当真实极光必要条件 |
| 3 学习曲线 | 检查定位与几何损失是否学习/发散 | 完整逐 optimizer step 的 history | 横轴 step 不写 epoch；共享尺度、末轮点无遮挡、不能仅挑 best |
| 4 合成定位 | 固定阈值下比较各臂定位 | 逐图源预测/GT | 不拿合成结果代替真实迁移效果 |
| 5 真实历史诊断 | 描述39/45的真实定位表现 | 全部逐图预测和框 | 历史已看小样本，不能盲测/外部泛化 |
| 6 负图误报 | 描述同曝光强弧等相似结构误报 | 40非专家分组预测 | 负图 Recall/F1 必须 null |
| 7 干预一致性 | 位置平移、亮度变化和连接破坏后的响应 | 配对固定干预 manifest | 变换、框还原一致，不能只挑成功图 |
| 8 几何预测 | 原图/弧线/方向的同尺度对应 | 原始张量及合成真值 | 方向周期/置信度标清，不把伪标签画成专家真值 |
| 9 消融与不确定性 | 分离通用预训练/形态监督/真实域适配 | 实际预注册消融与重复结果 | 单种子不能画虚构误差棒或称稳定改善 |
| 10 流程图 | 解释真实数据流及监督接口 | 实际代码/配置 | 已实现/待实施区分，训练与推理输入区分 |

另选案例必须预先定义抽样规则，不以预测优劣挑选。彩色/灰度需逐图实际查看并保存观察和最终 SHA；程序自检不能代替读图。正式版按科研技能给出 PNG/PDF/SVG 与同源 CSV/NPZ，再做实际 PDF 字体检查。
