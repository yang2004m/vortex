# 全量图片 D8 框与热力图

对 `D:\success\data` 的全部 **15,763 张图**做了定性推理，输出到
`D:\success\data_inference`（服务器 `/root/AuroraAlign-ECPR/predictions/all_images`）。

## 规模

| 项目 | 值 |
|---|---:|
| 图片 | 15,763 |
| 输出 JPEG + JSON | 15,763 + 15,763 |
| 候选窗口 | 65/440×440 图；大图最多 445，均值 78.6 |
| 运行 | 142 分钟（两 worker；单 worker 142 分钟） |
| 输出体积 | 509 MB |
| 打包 | 397 MB zip |

## 方法

- 2B 官方嵌入：`Qwen3VLForEmbedding`，FP16，`Represent the user's input.`；
- D8：CDG E3 五个 fold checkpoint 平均分；
- 候选：medium 110/55 + large 176/88；
- 红框：NMS 后 top-5；热力图：候选中心加权高斯。

## 结果与限制

- 每个目录的示例见 `_contact_sheets/`；
- `predictions.csv` 含 top-5 框与分数；
- **没有逐图人工真值**，不能计算 R@5/FPR/mAP；
- 65 窗口比正式实验的 234 窗口粗；
- 大图窗口数更多，热力图分辨率随原图变化。

## 目录

```
data_inference/
├── 0/ 1/ 11/ Event/ 真实图片与人工框_150张_20261111/
├── Aurora-tscam调整后/
├── Yellow River Station All-sky imager aurora dataset/
├── _contact_sheets/
├── predictions.csv
└── README_FIRST.md
```
