# 极光涡旋识别与定位研究方案汇总

本仓库汇总极光涡旋识别、定位、知识检索和视觉语言模型的研究方案。各来源保留原有的相对布局，便于复核早期试验、消融设计与后续系统实现。

## 从哪里开始

- [按研究方向浏览方案](方案导览.md)
- [分区与方案索引](方案索引.md)
- [逐文件来源、处理状态和 SHA-256](文件索引.csv)
- [2026-12-03 混合补检与困难候选复核](experiments/2026-12-03/README.md)
- [2026-12-02 实验日志和复现实验入口](experiments/2026-12-02/README.md)
- [五视图文字检索与动态定位](04-test/test3/五视图文字检索动态定位/README.md)
- [五视图联合微调](04-test/test3/五视图联合微调五轮/README.md)
- [AuroraAlign](03-success/AuroraAlign/README.md) · [GeoAurora-VL-v2](03-success/GeoAurora-VL-v2/README.md)

## 来源概览

| 分区 | 历史内容 | 文件数 | 文件大小 |
|---|---|---:|---:|
| [01-desktop-classification](01-desktop-classification/) | 桌面端 classification，包含 PPCAM 复现与知识流程实验 | 3994 | 424.4 MiB |
| [02-classification](02-classification/) | 另一套 classification，包含领域文本、教师对照与证据定位 | 537 | 3.3 MiB |
| [03-success](03-success/) | AuroraAlign、AuroraEvidence、GeoAurora-VL、检索、蒸馏和定位变体 | 2761 | 135.2 MiB |
| [04-test](04-test/) | test1 至 test3 及迁移核验，包含五视图分类和动态提示实验 | 780 | 104.7 MiB |

## 资料与运行条件

收录方案、实验说明、README、源代码、配置及方案图件。保留跨分区的相同文件以维持相对引用。训练数据、权重、完整预测集、归档、环境副本、下载脚本和参考论文 PDF 通过各方案的上游来源取得。

部分历史脚本包含原运行环境的绝对路径。复现时需配置本机数据、模型目录及依赖。第三方实现沿用原许可证，发布前可依据源目录中的署名和许可证核对公开范围。
