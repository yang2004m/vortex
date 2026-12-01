# 候选对数据集审计

| 项目 | 值 |
|---|---|
| 图像 | 354 |
| Top-10 候选行 | 3540 |
| P4 边数 | 6372 |
| 平均边数 | 18.0 |
| 连通图数量 | 354/354 |
| 开发子集图像 | 60 |

Top-10 由 D8 checkpoint 评分；边构建不使用人工框。P4 = 连通骨架 + 分数接近边 + 空间分离边 + 重叠尺度边，固定 18 条。

## 知识维度

| 维度 | 文本数 | 形态类型 |
|---|---|---|
| local_return | 12 | hook_fold,hook,fold |
| hook_curl | 36 | curl,spiral |
| compact_curl | 17 | curl |
| visible_winding | 19 | spiral |
| arc_continuity | 48 | smooth_arc,spiral,curl |
| crossing_vs_winding | 12 | crossing |
| curvature_concentration | 29 | curl,hook_fold |
| diffuse_vs_structured | 27 | diffuse,smooth_arc |

所有维度引用原始 Text ID，未重写文本。