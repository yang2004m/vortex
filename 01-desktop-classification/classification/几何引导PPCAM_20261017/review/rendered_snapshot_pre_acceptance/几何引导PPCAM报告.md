# 几何引导 PPCAM 单种子配对微调报告

本试验检验：在PPCAM局部—整体耦合框架中引入自动弧线几何提示后，固定协议下的定位结果是否变化。它是同一已训练权重起点、seed2026、每方案12轮微调的先导试验，不能作为从零复现、多种子稳定性或保证改善的证据。

## 预先固定的比较

主比较：source（原始第96轮best权重）、baseline_final（普通配对微调第12轮）、geometry_final（几何引导微调第12轮）。两微调方案初始状态、样本顺序、增强计划、学习率和12轮终点配对；不根据定位标注选择模型。

次要best权重仅按验证分类准确率选择，包含epoch0，准确率相同保留较早轮。它不代替第12轮主结果，也未额外扫描best定位。详见results/evaluation/best_secondary.json。

geometry_prior_off用同一个geometry_final权重关闭几何注入和注意力先验，属于机制诊断。训练期间改变的其他权重仍然保留，它不等于重新训练的baseline。

几何方案的辅助loss外部权重自epoch1即为0.1；只有输入适配器与注意力bias的注入强度在epoch1/2/3按0/0.25/0.5升高，之后保持0.5，不能把该设置描述为辅助loss也从零warmup。

## 分类结果

| 权重 | 图数 | 正确数 | 准确率 | 涡旋分类F1 |
|---|---:|---:|---:|---:|
| source | 1095 | 885 | 80.82% | 82.23% |
| baseline_final | 1095 | 887 | 81.00% | 82.72% |
| geometry_final | 1095 | 883 | 80.64% | 82.42% |

分类F1是整图二分类指标，与框定位F1不同。现有train4380/val1095划分保持不变，按用户要求未处理同源样本泄漏，因此以上不是独立数据泛化证据。

## 定位主结果：固定涡旋类、无分类门控

| 权重 | 地图 | P | R | F1 | TP/FP/FN |
|---|---|---:|---:|---:|---:|
| source | M0_SAF_only | 0.00% | 0.00% | 0.00% | 0/92/45 |
| source | M1_SA_x_SAF | 3.31% | 8.89% | 4.82% | 4/117/41 |
| source | M2_PSA_only | 7.02% | 26.67% | 11.11% | 12/159/33 |
| source | M3_PSA_x_SAF | 3.25% | 8.89% | 4.76% | 4/119/41 |
| baseline_final | M0_SAF_only | 0.00% | 0.00% | 0.00% | 0/77/45 |
| baseline_final | M1_SA_x_SAF | 1.56% | 4.44% | 2.31% | 2/126/43 |
| baseline_final | M2_PSA_only | 5.00% | 17.78% | 7.80% | 8/152/37 |
| baseline_final | M3_PSA_x_SAF | 4.13% | 11.11% | 6.02% | 5/116/40 |
| geometry_final | M0_SAF_only | 0.00% | 0.00% | 0.00% | 0/46/45 |
| geometry_final | M1_SA_x_SAF | 2.72% | 8.89% | 4.17% | 4/143/41 |
| geometry_final | M2_PSA_only | 5.49% | 20.00% | 8.61% | 9/155/36 |
| geometry_final | M3_PSA_x_SAF | 2.74% | 8.89% | 4.19% | 4/142/41 |

39图45框是本地诊断集合，不是论文原150图，不是任务3泛化测试。固定阈值0.2、8连通全部候选、最小面积1、IoU严格大于0.5、一对一匹配。未以此集合挑超参数、轮次或阈值。门控及geometry_prior_off完整数字保存在localization_summary.csv，不能与主结果混用。

## 强弧负图诊断

40图沿用已有AI视觉筛选的无涡旋类清单，非专家空间标注。下表报告无分类门控的候选误报；无目标集合的定位召回率/F1未定义，源文件为null。

| 权重 | 地图 | FP/图 | 空预测率 | 分类误报率 |
|---|---|---:|---:|---:|
| source | M0_SAF_only | 1.325 | 65.00% | 12.50% |
| source | M1_SA_x_SAF | 1.075 | 65.00% | 12.50% |
| source | M2_PSA_only | 7.275 | 0.00% | 12.50% |
| source | M3_PSA_x_SAF | 1.250 | 65.00% | 12.50% |
| baseline_final | M0_SAF_only | 0.550 | 80.00% | 12.50% |
| baseline_final | M1_SA_x_SAF | 0.700 | 80.00% | 12.50% |
| baseline_final | M2_PSA_only | 7.150 | 0.00% | 12.50% |
| baseline_final | M3_PSA_x_SAF | 0.775 | 80.00% | 12.50% |
| geometry_final | M0_SAF_only | 0.925 | 77.50% | 10.00% |
| geometry_final | M1_SA_x_SAF | 0.800 | 77.50% | 10.00% |
| geometry_final | M2_PSA_only | 7.050 | 0.00% | 10.00% |
| geometry_final | M3_PSA_x_SAF | 1.025 | 77.50% | 10.00% |

每图minmax会将非恒定负图的最高响应归一化为1，因此热图不是目标存在概率。

## 方法和结论边界

自动提示由原图Hessian脊线、双角轴向方向、相干性和局部弯曲计算，描述所有弧线；不是涡旋掩膜、不是人工空间真值，也不计算等离子体物理涡量。双侧峰值支持与梯度中心性提供软衰减，压低部分台阶/裁剪边响应，没有按FOV或矩形位置设置强制mask。固定尺度/响应强度可能遗漏暗弱、宽弧或交叉结构，边界反射和矩形角点仍可能制造局部伪响应，不能声称彻底消除裁剪线索。

本次为单帧试验，没有真实时序输入，不能声称学习了演变。辅助loss下降只能证明拟合自动提示，不能独立证明学会涡旋特征或消除shortcut。应结合配对误报/漏报、预选6图、原图几何提示和geometry_prior_off共同判断，不作单seed显著性结论。

## 图表及复核

图源CSV位于reports/source_data；原始图像plate另有无损NPZ数组。raw几何EDA为路径分层固定选择64图（每split/class16），4幅结构示例也在模型推理前固定。模型对照6图由evaluate_geometry独立预选，与raw4图用途不同。

所有正式图为600dpi PNG、嵌入TrueType的PDF、含可编辑文本SVG；原始图片/几何图层和热力图的栅格嵌入是明确的图像材料例外。彩色/灰度150dpi预览在reports/visual_review，严格绑定文件哈希。程序导出与布局检查不能代替实际逐图读图。当前实际读图状态为pending，最终验收需另外保存逐项结论和哈希。

图1：raw_q1_split_counts（raw；q1）。

![raw_q1_split_counts](../figures/raw_q1_split_counts.png)

图2：raw_q1_intensity_geometry（raw；q1）。

![raw_q1_intensity_geometry](../figures/raw_q1_intensity_geometry.png)

图3：raw_q1_geometry_examples（raw；q1）。

![raw_q1_geometry_examples](../figures/raw_q1_geometry_examples.png)

图4：process_q1_classification_curves（process；q1）。

![process_q1_classification_curves](../figures/process_q1_classification_curves.png)

图5：process_q1_geometry_losses（process；q1）。

![process_q1_geometry_losses](../figures/process_q1_geometry_losses.png)

图6：process_q1_optimization_schedule（process；q1）。

![process_q1_optimization_schedule](../figures/process_q1_optimization_schedule.png)

图7：result_q1_localization_metrics（result；q1）。

![result_q1_localization_metrics](../figures/result_q1_localization_metrics.png)

图8：result_q1_per_image_errors（result；q1）。

![result_q1_per_image_errors](../figures/result_q1_per_image_errors.png)

图9：result_q1_classification_paired（result；q1）。

![result_q1_classification_paired](../figures/result_q1_classification_paired.png)

图10：flow_overall_model（flow；q1）。

![flow_overall_model](../figures/flow_overall_model.png)
