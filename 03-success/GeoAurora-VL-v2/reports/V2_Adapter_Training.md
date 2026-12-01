# V2 Adapter Training（轻量跨模态适配器）

冻结 Qwen3-VL-Embedding-2B，只训练轻量投影（残差 MLP）。模型选择只看**验证集**上的自由定位 Recall@5(IoU 0.3)，不看测试集。

## 1. 各配置的验证集表现

| 配置 | 可训练参数 | 训练耗时(s) | R@5@0.3 | R@5@0.5 | Pointing@1 | mean IoU@5 |
|---|---|---|---|---|---|---|
| E1_image_side | 1051393 | 6.5 | 0.944 | 0.322 | 0.511 | 0.456 |
| E2_dual_side | 2102785 | 11.7 | 0.944 | 0.400 | 0.711 | 0.483 |
| E3_dual_hard | 2102785 | 11.5 | 0.922 | 0.378 | 0.756 | 0.475 |
| E4_dual_hard_cons | 2102785 | 18.6 | 0.989 | 0.456 | 0.711 | 0.497 |
| E5_dual_hard_cons_geo | 2104834 | 21.0 | 0.967 | 0.444 | 0.589 | 0.492 |

## 2. 训练设置

- 优化器 AdamW，lr=1e-3（文本端 5e-4），weight decay 5e-4，梯度裁剪 1.0；
- 每个 batch 采样 ~24 张图像的所有区域（同图区域同批，避免泄漏）；
- 学到的 log-temperature 限制在 [e^-6, e^4]；
- 训练轮数 120，验证选择；随机种子 0/1/2（Phase 9 报告均值与离散度）。

## 3. 参数量与显存

- 图像端残差投影：2048→hidden→2048，hidden=256 → 约 1.05M 参数；
- 双端（图像+文本）合计约 2.10M 参数；几何头 2049 参数；
- 训练只在 2048 维向量上进行，不需要前向 Qwen 主干，峰值 Python 内存与 GPU 占用极小（见 `training_report.csv` 的 `peak_python_mem_mb`）。

## 4. 训练曲线

`results/phase3_training/val_curves.csv` 记录每个 epoch 的总损失、分类损失、一致性损失与几何损失；`reports/figures/V2_training_curves.png` 给出可视化。