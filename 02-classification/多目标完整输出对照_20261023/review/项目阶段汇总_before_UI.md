# 项目阶段汇总

本次用户继续授权后的有界训练和本地验收已完成，整个研究项目尚需独立数据验证。

|模型版本|主F1（strict IoU>0.5）|TP|计分FP|FN|
|---|---:|---:|---:|---:|
|原语言LoRA|63.53%|27|13|18|
|图像多目标权重|63.53%|27|13|18|
|视觉投影LoRA|64.29%|27|12|18|
|本轮继续/结束边界LoRA|59.52%|25|14|20|
|专用448检测器seed26|74.42%|32|9|13|

本轮新执行180正式更新、3人工预检、39自主生成、78离线教师强制前向；被拒拼接分支没有训练。新旧结果全部保留，原74.42%模型不被覆盖。

本轮实质结论：{"fixed_primary_metric_f1": 0.5952380952380952, "delta_f1_points_vs_original_uniform": -4.005602240896355, "delta_fn": 2, "delta_fp": 1, "newly_matched": 1, "lost_matches": 3, "multi_target_tp": 1, "multi_target_gt": 11, "multi_target_fn": 10, "multi_target_recall": 0.09090909090909091, "single_target_f1": 0.7058823529411765, "practical_core_recall_improvement_with_no_extra_FP": false, "no_claim_of_independent_generalization": true, "no_further_automatic_training": true}

不将普通token权重、LoRA或常规增广组合称为已经成立的顶会创新。新的公开或专家空间标注、独立事件检验和可证伪机制证据仍是论文的重要缺口。

详见试验报告.md及results中的全部原始输出、计分表、逐图漏检清单、边界诊断。