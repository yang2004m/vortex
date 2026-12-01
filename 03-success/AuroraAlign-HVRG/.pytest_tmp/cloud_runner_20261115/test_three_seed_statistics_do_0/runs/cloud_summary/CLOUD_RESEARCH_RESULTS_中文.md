# 云端三种子运行结果

已实际完成三个种子、五个外层折的修正协议；门控可能按内层准入规则跳过。

## 图像微平均（先对每张图平均三个种子）

setting method  n_unique_positive_images  seeds  recall5_iou05  recall1_iou05  recall5_iou075  mean_best_iou  fpr
      A     H0                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H1                         5      3            1.0            1.0             0.0            0.5  0.0
      A    H10                         5      3            1.0            1.0             0.0            0.5  0.0
      A    H11                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H2                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H3                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H4                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H5                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H6                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H7                         5      3            1.0            1.0             0.0            0.6  0.0
      A     H8                         5      3            1.0            1.0             0.0            0.5  0.0
      A     H9                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H0                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H1                         5      3            1.0            1.0             0.0            0.5  0.0
      B    H10                         5      3            1.0            1.0             0.0            0.5  0.0
      B    H11                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H5                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H6                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H7                         5      3            1.0            1.0             0.0            0.6  0.0
      B     H8                         5      3            1.0            1.0             0.0            0.5  0.0
      B     H9                         5      3            1.0            1.0             0.0            0.5  0.0

## 配对差异（种子先在图内平均）

 a   b setting  mean  ci_low  ci_high  n_obs  n_groups                                                  seed_handling
H7  H0       B   0.1     0.1      0.1      5         5 paired differences averaged per image before resampling groups
H7  H6       B   0.1     0.1      0.1      5         5 paired differences averaged per image before resampling groups
H7  H8       B   0.1     0.1      0.1      5         5 paired differences averaged per image before resampling groups
H7  H9       B   0.1     0.1      0.1      5         5 paired differences averaged per image before resampling groups
H7 H10       B   0.1     0.1      0.1      5         5 paired differences averaged per image before resampling groups
H4  H3       A   0.0     0.0      0.0      5         5 paired differences averaged per image before resampling groups

全部描述仍非专家真值；缺失日期样本的事件独立性未核实。不能把自动格式合格率当作视觉准确率。性能结论应依据真实表格，不预设HVRG有效或无效。