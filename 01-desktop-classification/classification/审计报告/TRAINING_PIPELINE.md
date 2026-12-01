# PPCAM 真实训练流水线

## 1. 入口与配置

- [代码确认] 入口：`VIT/1225最新的train.py:173-266`。
- [代码确认] 数据根：`data/Aurora-tscam调整后`；训练/验证目录由 `ImageFolder` 读取。
- [代码确认] 模型：`deit_p2_base_patch16_224(pretrained=False, num_classes=2)`。
- [代码确认] 训练配置：seed=26、epochs=100、batch_size=8、lr=1e-4、weight_decay=0.05、AMP=True、workers=0。
- [代码确认] 模型固定参数：440×440、patch=22、1 channel、embed=512、depth=8、heads=8。

## 2. 数据预处理

```text
train: Resize(440,440) → Grayscale(1) → RandomHorizontalFlip(0.5)
       → ColorJitter(0.2,0.2,0.2,0.05) → ToTensor → Normalize([0.5],[0.5])
val:   Resize(440,440) → Grayscale(1) → ToTensor → Normalize([0.5],[0.5])
```

- [代码确认] train loader 使用 shuffle=True、drop_last=True；val loader 使用 shuffle=False、drop_last=False。
- [代码确认] 当前目录统计与日志一致：train `[1922,2458]` 共 4380，val `[460,635]` 共 1095。

## 3. 模型与损失调用链

```text
main
  → set_seed(26)
  → ImageFolder / DataLoader
  → deit_p2_base_patch16_224
  → p2 → Block2×8
  → Conv2d class map → GAP → logits
  → inverse-frequency class-weighted CrossEntropyLoss
  → AdamW
  → CosineAnnealingLR(T_max=100)
```

- [代码确认] 权重公式为 `total / (num_classes * class_count)`；日志记录 `[1.1394, 0.8910]`。
- [代码确认] 训练期间 `model.train()` 使 `Block2` 在返回 token 后立即结束；PSAM `new_weight` 不生成、不进入 CE loss。
- [代码确认] 验证期间 `model.eval()` 会让模型返回 `(logits, cams)`；训练脚本只取 `out[0]` 计算分类指标。

## 4. checkpoint 保存

- [代码确认] 仅当验证 accuracy 提升时保存字典：`model`、`epoch`、`best_acc`、`cfg`、`classes`、`class_weight`。
- [代码确认] 保存路径：`VIT/result/p2_440_22/model_best.pth`。
- [代码确认] 日志第 325—326 行记录 epoch 96 val acc=78.36% 并保存 best；最终 best=0.7835616438356164。
- [风险] 论文 Acc=87.36 与该日志最佳验证 Acc=78.36 不一致；epoch 100 train acc=87.32% 也不是 87.36%，不得反向猜测论文取了训练集数字。
- [需要人工确认] checkpoint 内部 `best_acc/epoch/cfg` 值未反序列化读取；本轮只做静态 archive/key/shape 审计。

## 5. 可追溯性限制

- [代码确认] checkpoint、训练脚本和日志文件时间均位于 2025-12-25/26，且日志保存路径与候选目录一致。
- [风险] 日志没有记录 Git commit 或源码哈希；项目对 `Deit.py` 的 Git 历史从 2026-07-16 初始备份才开始，无法密码学确认训练时源码与当前源码逐字相同。
- [代码确认] 静态 checkpoint 参数名与 shape 和当前模型完全匹配，提供了强结构证据，但不是运行时加载或论文指标来源证明。

