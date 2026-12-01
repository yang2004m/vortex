# Geometry Feature Report（几何特征有效性）

## 1. 结构提取是否可靠

- 正样本（人工框）150 个、同图随机裁剪 150 个、非涡旋整图随机裁剪 204 个。
- 几何可靠性 `q_g` 均值：真框 0.128，同图随机 0.161，非涡旋随机 0.185。
- 结构提取失败（无骨架路径）比例：真框 0.000，同图随机 0.000，非涡旋 0.000。

**重要观察**：真框的 `q_g` 反而低于随机裁剪，主要因为真框内的螺旋结构更复杂，Frangi 与 top-hat 两条独立路线的骨架一致性更低（0.438 vs 0.555）。这说明可靠性分数反映的是“测量的困难程度”，而不是“像不像涡旋”——把它当作涡旋置信度会适得其反（详见 Phase 8 的可靠性消融）。

## 2. 单特征判别力（未匹配负样本）

### 2.1 真涡旋框 vs 非涡旋整图随机裁剪

| 特征 | 组 | AUC | 95% CI | Cliff's δ |
|---|---|---|---|---|
| `struct_continuity` | structure | 0.129 | [0.094, 0.167] | -0.742 |
| `topo_len_max_over_total` | topology | 0.129 | [0.094, 0.167] | -0.742 |
| `topo_n_endpoints` | topology | 0.843 | [0.802, 0.878] | +0.686 |
| `img_std` | brightness_control | 0.842 | [0.802, 0.879] | +0.683 |
| `topo_n_paths` | topology | 0.835 | [0.795, 0.873] | +0.669 |
| `struct_n_components` | structure | 0.831 | [0.790, 0.869] | +0.662 |
| `struct_snr` | structure | 0.182 | [0.138, 0.230] | -0.636 |
| `img_p95` | brightness_control | 0.808 | [0.765, 0.850] | +0.617 |
| `kappa_entropy_s2_max` | curvature | 0.800 | [0.755, 0.842] | +0.601 |
| `winding_path_len` | other | 0.204 | [0.159, 0.252] | -0.593 |
| `path_length_norm` | other | 0.205 | [0.162, 0.252] | -0.591 |
| `path_length_px` | other | 0.205 | [0.162, 0.252] | -0.591 |
| `kappa_hifrac_abs_s1` | curvature | 0.781 | [0.733, 0.824] | +0.561 |
| `kappa_hifrac_abs_s2_max` | other | 0.768 | [0.721, 0.813] | +0.536 |
| `kappa_entropy_s1_max` | other | 0.768 | [0.717, 0.815] | +0.536 |

### 2.2 真涡旋框 vs 同一张图的随机裁剪（更严格的对照）

| 特征 | 组 | AUC | 95% CI |
|---|---|---|---|
| `struct_continuity` | structure | 0.128 | [0.089, 0.176] |
| `topo_len_max_over_total` | topology | 0.128 | [0.089, 0.176] |
| `img_std` | brightness_control | 0.857 | [0.809, 0.895] |
| `topo_n_endpoints` | topology | 0.831 | [0.784, 0.875] |
| `struct_snr` | structure | 0.174 | [0.129, 0.221] |
| `kappa_entropy_s1_max` | other | 0.820 | [0.768, 0.867] |
| `topo_n_paths` | topology | 0.819 | [0.770, 0.864] |
| `img_p95` | brightness_control | 0.813 | [0.760, 0.857] |
| `kappa_entropy_s2_max` | curvature | 0.808 | [0.754, 0.855] |
| `struct_n_components` | structure | 0.808 | [0.756, 0.856] |
| `path_length_norm` | other | 0.222 | [0.168, 0.278] |
| `path_length_px` | other | 0.222 | [0.168, 0.278] |
| `winding_path_len` | other | 0.223 | [0.168, 0.278] |
| `kappa_scale_stability_max` | other | 0.777 | [0.722, 0.825] |
| `kappa_entropy_s3_max` | other | 0.772 | [0.714, 0.821] |

## 3. 亮度混淆控制

几何特征必须证明自己不是“亮度检测器”。下表给出各特征与亮度的 Spearman 相关，以及把负样本按亮度/结构覆盖率做倾向匹配后的 AUC。

| 特征 | corr(img_std) | corr(img_mean) | 未匹配 AUC | 匹配后 AUC |
|---|---|---|---|---|
| `img_std` | +1.000 | +0.810 | 0.842 | 0.521 |
| `img_mean` | +0.810 | +1.000 | 0.753 | 0.451 |
| `struct_coverage` | +0.042 | +0.024 | 0.504 | 0.508 |
| `struct_snr` | -0.272 | -0.191 | 0.182 | 0.197 |
| `winding_M2` | +0.152 | +0.121 | 0.661 | 0.622 |
| `kappa_hifrac_abs_s2` | +0.244 | +0.099 | 0.750 | 0.726 |
| `kappa_entropy_s2_max` | +0.390 | +0.191 | 0.800 | 0.777 |
| `winding_coverage` | +0.140 | +0.100 | 0.674 | 0.648 |
| `turning_per_length` | +0.157 | +0.028 | 0.686 | 0.656 |

匹配后的负样本 n=148（1:1 贪心匹配，img_std 与 struct_coverage 容差 12%）。**匹配后 AUC 的下降幅度就是亮度混淆的贡献。**

## 4. 仅几何特征的分类器（分组交叉验证）

分组键为图像 id：同一张图的多个裁剪不会同时出现在训练与验证折中。

| comparison | model | n | n_features | roc_auc | pr_auc | balanced_accuracy |
|---|---|---|---|---|---|---|
| gt_vs_all_negative | RandomForest | 504 | 102 | 0.9417 | 0.8706 | 0.8611 |
| gt_vs_all_negative | LogReg | 504 | 102 | 0.9357 | 0.8184 | 0.873 |
| gt_vs_all_negative | RBF_SVM | 504 | 102 | 0.934 | 0.8439 | 0.8685 |
| gt_vs_all_negative__brightness_only | RandomForest | 504 | 3 | 0.8491 | 0.6753 | 0.7653 |
| gt_vs_all_negative__brightness_only | LogReg | 504 | 3 | 0.8433 | 0.6579 | 0.7314 |
| gt_vs_all_negative__brightness_only | RBF_SVM | 504 | 3 | 0.8291 | 0.6438 | 0.7318 |
| gt_vs_matched_negative | RandomForest | 298 | 102 | 0.8697 | 0.8469 | 0.7573 |
| gt_vs_matched_negative | RBF_SVM | 298 | 102 | 0.8468 | 0.8352 | 0.7779 |
| gt_vs_matched_negative | LogReg | 298 | 102 | 0.7334 | 0.6834 | 0.7209 |
| gt_vs_matched_negative__brightness_only | RBF_SVM | 298 | 3 | 0.5627 | 0.5346 | 0.539 |
| gt_vs_matched_negative__brightness_only | RandomForest | 298 | 3 | 0.5614 | 0.5646 | 0.5492 |
| gt_vs_matched_negative__brightness_only | LogReg | 298 | 3 | 0.5603 | 0.5204 | 0.526 |
| gt_vs_neg_random | RandomForest | 354 | 102 | 0.9292 | 0.8851 | 0.8747 |
| gt_vs_neg_random | LogReg | 354 | 102 | 0.928 | 0.8722 | 0.8796 |
| gt_vs_neg_random | RBF_SVM | 354 | 102 | 0.9222 | 0.8759 | 0.8651 |
| gt_vs_neg_random__brightness_only | LogReg | 354 | 3 | 0.8337 | 0.738 | 0.7317 |
| gt_vs_neg_random__brightness_only | RBF_SVM | 354 | 3 | 0.8274 | 0.7418 | 0.7391 |
| gt_vs_neg_random__brightness_only | RandomForest | 354 | 3 | 0.8226 | 0.7411 | 0.7185 |
| gt_vs_within_random | RandomForest | 300 | 102 | 0.9426 | 0.9431 | 0.88 |
| gt_vs_within_random | LogReg | 300 | 102 | 0.9367 | 0.9099 | 0.8767 |
| gt_vs_within_random | RBF_SVM | 300 | 102 | 0.9312 | 0.926 | 0.8633 |
| gt_vs_within_random__brightness_only | RandomForest | 300 | 3 | 0.8767 | 0.8675 | 0.7667 |
| gt_vs_within_random__brightness_only | LogReg | 300 | 3 | 0.8577 | 0.8469 | 0.76 |
| gt_vs_within_random__brightness_only | RBF_SVM | 300 | 3 | 0.8519 | 0.8568 | 0.7467 |

`__brightness_only` 行是仅用 (img_mean, img_std, img_p95) 的对照：如果几何特征的 AUC 不能明显超过它，就说明几何没有提供独立于亮度的信息。

## 5. Gate 1 判定

- 几何特征最佳分组 CV AUC = **0.943**；仅亮度对照最佳 AUC = **0.877**。
- 结论：**通过**：几何特征的判别力高于仅亮度基线，说明它捕获了亮度以外的形态信息，可以进入融合阶段。

### 判定的限制

1. 负样本只有两种来源（同图随机裁剪、非涡旋整图随机裁剪），**没有人工确认的“强弯曲非涡旋弧/波状弧/交叉弧”子类标注**，因此 RQ1 只能回答“涡旋 vs 一般区域”，不能回答“涡旋 vs 强弯曲弧”。
2. 匹配负样本数量受可用负样本限制，匹配后仍有残余混淆。
3. 分类器的超参未做嵌套调优，绝对值可能偏乐观；比较的是相对关系。

## 6. Gate 1 判定的重要补充（来自 Phase 4b）

上文的 Gate 1 结论基于**区域级分类**（真框裁剪 vs 随机裁剪）。
后续的混淆控制实验（`Fusion_Experiment_Report.md` §7）显示：
在**同一批候选窗口**上，只用 5 维“中心距离 + 结构量”的平凡基线即可达到

- 图内排序 AUC 0.958（完整几何 0.956）
- Recall@5(IoU0.5) 0.500（完整几何 0.467）
- mean best IoU 0.517（完整几何 0.480）

因此 Gate 1 的“几何特征有判别力”**只能理解为“几何描述符能区分涡旋区域与普通区域”，
不能理解为“几何描述符识别了涡旋特有的形态”**。曲率/卷绕/拓扑这些涡旋专属描述符的
增量价值在本数据上**未被证实**（A1 消融中去掉 turning 甚至略升，见 `Ablation_Study.md`）。

要真正检验 C1，必须先获得“强弯曲非涡旋弧 / 波状弧 / 交叉弧”的人工负样本标注——
本工作区没有这类标注，因此这一检验**未执行**。
