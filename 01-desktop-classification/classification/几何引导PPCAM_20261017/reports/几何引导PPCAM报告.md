# 几何引导 PPCAM 单种子配对微调报告

本轮未观察到定位改善。按照预先固定的第12轮权重、39图45框、无分类门控的PSA×SAF融合协议，原权重定位F1为4.76%，普通微调对照为6.02%，几何引导版为4.19%。几何版比配对对照低约1.84个百分点；分类准确率分别为80.82%、81.00%、80.64%。这是一轮单种子、小规模定位诊断中的数值结果，不是统计显著性或跨数据集结论。

几何辅助loss从首轮约0.92下降到约0.35，但没有转化为可用的定位收益。几何版融合图匹配到45个标注目标中的4个，另有142个误报框、41个漏检；预选案例也没有显示稳定的几何优势。因此，本轮实现不能作为“定位已经改善”的方案交付，也不能据此断定整个几何方向无效。

本试验检验：在PPCAM局部—整体耦合框架中引入自动弧线几何提示后，固定协议下的定位结果是否变化。它是同一已训练权重起点、seed2026、每方案12轮微调的先导试验，不能作为从零复现、多种子稳定性或保证改善的证据。

## 预先固定的比较

主比较：source（原始第96轮best权重）、baseline_final（普通配对微调第12轮）、geometry_final（几何引导微调第12轮）。两微调方案初始状态、样本顺序、增强计划、学习率和12轮终点配对；不根据定位标注选择模型。

次要best权重仅按验证分类准确率选择，包含epoch0，准确率相同保留较早轮。它不代替第12轮主结果，也未额外扫描best定位。普通微调best为第11轮（891/1095，81.37%），几何版best为第0轮（885/1095，80.82%，几何注入强度0）。这意味着本次几何微调没有超过其起点的分类验证准确率。详见results/evaluation/best_secondary.json。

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

## 案例观察与当前含义

6幅案例在推理前按路径固定选择，未挑选改善案例。逐图观察中，有的图碎片候选减少但框仍偏宽或错位；有的图PSA留下局部响应而SAF或融合图为零，仍然漏掉标注目标。自动脊线能够描出普通亮弧，也保留部分视场边缘和矩形角点响应。单凭脊线拟合不能区分“普通弧线”和“涡旋弧线”。

现有结果与“分类线索不足以保证定位到涡旋形态”的担忧相容，但没有独立证明模型采用了哪一种shortcut。当前数据也不足以确定失败来自几何提示噪声、耦合约束、优化方式或标注/评估差异。本次不在这39图上继续调参追分；若以后开展新试验，需要先另行明确验证设计，不能把本轮负结果改写为改善。

## 执行与恢复记录

两臂各12轮训练均完成。首次评估曾在Windows替换分类缓存JSON时遇到PermissionError；错误、日志和当时缓存已归档至review/failure_20261017_032337Z。确认原进程退出后，以完全相同的冻结源码/配置续跑，复用完整训练权重，评估与出图随后成功完成，没有重新训练或修改原始结果。原pipeline_stderr.log与results/failure.json保留为历史记录；最新状态见process.json及最终验收记录。

独立数值复核曾有一张热图的单个像素超出原CPU/GPU插值容差。核实后，同一原始数组按冻结配置的确定性CUDA路径可逐位复现缓存和归一化图，阈值掩膜、候选框及匹配完全一致。复核保留原容差、原失败记录和原审核器，未修改训练源码或评估结果；最终只读验收入口为review/audit_geometry_results_v2.py，差异证据见review/bilinear_roundoff_investigation_v2.json。

## 图表及复核

图源CSV位于reports/source_data；原始图像plate另有无损NPZ数组。raw几何EDA为路径分层固定选择64图（每split/class16），4幅结构示例也在模型推理前固定。模型对照6图由evaluate_geometry独立预选，与raw4图用途不同。

10张报告图导出600dpi PNG，6张案例plate导出300dpi PNG；均另有嵌入TrueType的PDF和含可编辑文本SVG。原始图片/几何图层和热力图的栅格嵌入是明确的图像材料例外。彩色/灰度150dpi预览在reports/visual_review，严格绑定文件哈希。程序导出与布局检查不能代替实际逐图读图。独立P2数值验收通过：133,375项检查、0错误，包含5475原图签名、两臂各12轮、4份权重strict reload、1104组地图/连通分量/一对一匹配重算及全部结果闭环。10张报告图和彩灰案例共32个正式视图已实际逐图读取并通过；54个正式导出文件与16份PDF真实字体验收通过，无Type3字体。逐项记录为review/p2_numeric_acceptance_v2.json、p2_report_actual_visual_qa.json、p2_case_actual_visual_qa.json及file_font_acceptance.json。渲染时figure_manifest/completion中的pending字段作为原始快照保留；最终交付闭环以根目录final_acceptance.json为准。

图1：raw_q1_split_counts（raw；q1）。

![raw_q1_split_counts](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/raw_q1_split_counts.png)

图2：raw_q1_intensity_geometry（raw；q1）。

![raw_q1_intensity_geometry](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/raw_q1_intensity_geometry.png)

图3：raw_q1_geometry_examples（raw；q1）。

![raw_q1_geometry_examples](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/raw_q1_geometry_examples.png)

图4：process_q1_classification_curves（process；q1）。

![process_q1_classification_curves](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/process_q1_classification_curves.png)

图5：process_q1_geometry_losses（process；q1）。

![process_q1_geometry_losses](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/process_q1_geometry_losses.png)

图6：process_q1_optimization_schedule（process；q1）。

![process_q1_optimization_schedule](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/process_q1_optimization_schedule.png)

图7：result_q1_localization_metrics（result；q1）。

![result_q1_localization_metrics](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/result_q1_localization_metrics.png)

图8：result_q1_per_image_errors（result；q1）。

![result_q1_per_image_errors](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/result_q1_per_image_errors.png)

图9：result_q1_classification_paired（result；q1）。

![result_q1_classification_paired](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/result_q1_classification_paired.png)

图10：flow_overall_model（flow；q1）。

![flow_overall_model](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/figures/flow_overall_model.png)

## 6幅预选定位对照

每幅按行显示原权重、普通微调、几何引导；蓝色虚线为标注框，橙色实线为融合图候选框。几何提示与热图不是概率或人工空间真值。

- [预选案例1：bcbccbc99106cc9a](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_bcbccbc99106cc9a.png)
- [预选案例2：462470e8a764b78b](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_462470e8a764b78b.png)
- [预选案例3：f8751b0d957e21af](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_f8751b0d957e21af.png)
- [预选案例4：1bd76e63bfb58481](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_1bd76e63bfb58481.png)
- [预选案例5：355e5150502613a8](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_355e5150502613a8.png)
- [预选案例6：51271f1e2eabaebf](C:/Users/DeepLearningGroup/Desktop/classification/classification/几何引导PPCAM_20261017/results/evaluation/case_plates/compare_51271f1e2eabaebf.png)

复现命令、环境、参数与文件签名见results/复现清单.json；完整分类、四种定位图和两种门控均保存在results/evaluation。
