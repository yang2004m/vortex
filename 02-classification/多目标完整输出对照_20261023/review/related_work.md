本轮是实用训练机制对照，不把常规增广/损失加权当顶会创新。

[Simple Copy-Paste, CVPR2021](https://arxiv.org/abs/2012.07177)研究对象粘贴增广，使用实例分割背景；本项目仅有框，采用带上下文的框区域移植，未复现其mask方法。

[Ultralytics官方增广说明](https://docs.ultralytics.com/guides/yolo-data-augmentation)列出Mosaic和Copy-Paste，不能把训练期组合当首创。

[Visual-RFT](https://arxiv.org/abs/2503.01785)已做视觉可验证奖励及检测IoU奖励，本轮为教师强制的token监督，不是RL/GRPO复现。

本轮假设：少量多目标图中“继续/结束”边界监督在普通平均CE里占比小；辅助项与有来源的多目标组合可否提高真实留出图的完整召回，尚需实证。本轮设计不能证明一般理论新颖性。
