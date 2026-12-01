# Reproducible_Code — AuroraAlign-SP (Phase 0)

快照：configs/、src/、experiments/、tests/、README.md、requirements.txt。

依赖：Python 3.10、torch 2.5.1+cu124、transformers 4.57.1、scikit-learn、scipy、
numpy、pandas、matplotlib、PyYAML。Qwen3-VL-Embedding-2B 权重见上游 AuroraAlign 的 configs/model.yaml。

注意：本项目**复用**上游 D:\success\AuroraAlign 的：
  - 冻结 embedding 缓存（文本 25 个码集、图像 region/candidate 向量）；
  - 45 个训练好的适配器 checkpoint（P2_dual / P2_text / P3_hard）；
  - 数据折划分与候选表。
运行前需要保证上游目录存在，或修改 configs/sp.yaml 的 paths.*。
