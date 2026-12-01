# A1 旧候选与 EXP-A1 训练差异审计

- 审计时间：2026-07-17 13:07:21（Asia/Singapore）
- 比较对象：旧 `VIT/result/p2_440_22/model_best.pth` 与 EXP-A1 A1 `Spatial+Channel Block2`
- 指标差异：78.3562% 对 63.5616%，相差 **14.7945 个百分点、162/1095 个验证样本**
- 审计方式：只读比较源码、配置、日志、manifest、checkpoint 容器元数据及 `state_dict` 键/shape
- 未执行：训练、模型构造、forward、定位评价、源码或 checkpoint 修改、Git 提交

## 技术结论

**没有发现一个已经确认、且足以单独解释 14.79 个百分点差距的超参数变化。** 两次 run 的数据根、4380/1095 划分计数、类别分布、模型几何、seed、epochs、batch size、AdamW、学习率、weight decay、加权交叉熵、cosine scheduler、AMP 和增强类型基本一致。

已确认的训练流程差异包括：

1. 旧 run 为 `drop_last=True`，每个 epoch 使用 4376/4380 张；EXP-A1 为 `drop_last=False`，每个 epoch 使用全部 4380 张。
2. 旧 run 使用 `DataLoader(shuffle=True)` 和全局随机状态生成采样/增强；EXP-A1 使用预生成的确定性 sampler 和逐样本增强 seed。即使二者都写 `seed=26`，**实际 batch 顺序与增强参数也不相同**。
3. EXP-A1 强制 `torch.use_deterministic_algorithms(True)`、cuDNN deterministic 和固定 CUBLAS workspace；旧脚本只设置 Python/NumPy/PyTorch seed，没有记录这些确定性开关。
4. EXP-A1 A1 记录了 25 次 AMP skipped optimizer step；旧 run 使用 GradScaler，但完全没有 skip、scale、非有限梯度或环境 telemetry，无法比较。EXP-A1 A0 同样有 24 次 skip 却达到 78.72%，因此 skip 次数本身不足以解释 A1 的低结果。

训练曲线显示，旧 A1 从约 52% train accuracy 持续优化到 87%，而新 A1 在约 66% 附近停滞。这更像是**A1 在不同随机/数值优化轨迹下出现的收敛差异或优化敏感性**，不是典型的验证集过拟合，也没有证据支持数据版本是首要原因。但旧 run 缺少初始权重哈希、源码快照、环境记录和数据 manifest，因此目前仍不能做唯一因果归因。

## 1. 数据基本相同，但旧 run 没有逐文件 manifest

| 项目 | 旧 `p2_440_22` | EXP-A1 A1 | 审计判断 |
|---|---|---|---|
| 数据根 | checkpoint `cfg.data_root`、训练脚本及旧审计均指向 `data/Aurora-tscam调整后`；checkpoint 中中文路径存在编码损坏 | `D:\Study\classification\data\Aurora-tscam调整后` | 指向同一目录，高置信一致 |
| train 数量 | 4380 | 4380 | 一致 |
| train 类别分布 | class 0=1922，class 1=2458 | class 0=1922，class 1=2458 | 一致 |
| val 数量 | 1095 | 1095 | 一致 |
| val 类别分布 | class 0=460，class 1=635 | class 0=460，class 1=635 | 一致 |
| ImageFolder 映射 | checkpoint `classes=['0','1']`，即 `0→0, 1→1` | manifest/config `{'0':0,'1':1}`；语义别名 `0=non_vortex, 1=vortex` | 一致 |
| train/val 成员 | 日志和 checkpoint 没有逐文件清单；目录路径与计数匹配当前调整后视图 | manifest 固定 5475 个相对路径和 SHA256，哈希 `521A5636...FB0A` | 成员高度可能一致，但旧 run 无法逐文件证明 |
| `loc_test`/`box.txt` | 旧训练脚本只构造 root 下 `train`、`val` 的 ImageFolder | 合同明确禁止且隔离；39 图与分类 manifest 无交集 | 均未用于分类训练或模型选择 |

### 1.1 90 张类别目录调整

未调整的 `Aurora-tscam` 分布是：train 1968/2412、val 492/603；调整后分布是：train 1922/2458、val 460/635。变化由 train `0→1` 52 张、train `1→0` 6 张、val `0→1` 32 张组成，共 90 张，没有 train↔val 移动。

旧日志、旧 checkpoint `class_weight` 和 EXP-A1 manifest 均精确对应调整后分布。因此可以确认：

- **90 张重标注的汇总效果在两次 run 中都已生效。**
- 两次 run 使用相同的 4380/1095 split 视图，而不是未调整版本。
- 但旧 run 没有保存文件级 manifest，所以不能用现有材料证明训练当时每个文件字节与 2026 年 EXP-A1 manifest 全部相同。

目录时间也支持数据成员未在两次 run 之间重排：调整后 class 目录最后修改时间为 2025-12-25 18:09–18:30，早于旧 checkpoint；但时间信息不能替代旧逐文件哈希。

## 2. 模型结构一致，旧初始化来源没有完整冻结

| 项目 | 旧 `p2_440_22` | EXP-A1 A1 | 判断 |
|---|---|---|---|
| 源工厂 | 现存入口调用 `deit_p2_base_patch16_224(pretrained=False, num_classes=2)` | 明确记录同一工厂与 `pretrained=false` | 名义一致 |
| 输入/patch | 440×440 灰度；patch 22 | 同左 | 一致 |
| embed/depth/heads | 512 / 8 / 8 | 512 / 8 / 8 | 一致 |
| Block2 | 8 层 Spatial+Channel，含 `Attention_chan2` 与 `norm3` | 同一当前源码的分类等价包装 | 分类路径一致 |
| 分类头 | `Conv2d(512,2,3,padding=1)` + GAP | 同左 | 一致 |
| state_dict | 152 keys | 152 keys | key 集一致 |
| 关键 shape | pos `[1,401,512]`；patch `[512,1,22,22]`；head `[2,512,3,3]` | 全部相同 | 结构完全兼容 |
| seed | checkpoint cfg 为 26 | 26 | 一致 |
| 旧权重输入 | 现存脚本显式 `pretrained=False`，未见 `torch.load` 作为初始化 | `input_checkpoint=null`，canonical 文件注明 random initialization | EXP 可确认；旧 run 只能间接支持 |

### 2.1 当前源码的初始化方式

当前 `VIT/models/Deit.py` 的构造过程是混合初始化：

- `cls_token`、`pos_embed`：`trunc_normal_(std=0.02)`；
- 卷积分类头：通过 `_init_weights` 使用 truncated normal，bias 为 0；
- LayerNorm：默认 weight=1、bias=0；
- patch embedding Conv2d 及未被全局 `apply(_init_weights)` 覆盖的 Linear：使用 PyTorch 模块默认初始化。

EXP-A1 在模型构造前重新设置 seed 26，并保存 canonical 初始 state 的哈希 `13789759...BDAF`；A1 从该 state `strict=True` 加载，没有旧 checkpoint。

旧脚本同样在构造模型前执行 `set_seed(26)`，且当前磁盘版本调用 `pretrained=False`。如果当时实际执行的源码、PyTorch/timm 版本和 RNG 状态与现存版本相同，则初始权重应来自同类 from-scratch 初始化。然而：

- 旧 checkpoint 没有 `pretrained` 字段、初始 state 哈希、源码哈希或依赖版本；
- 旧训练脚本最后修改时间 2025-12-25 22:02:23，位于旧 checkpoint 首次创建 21:38:34 与最后写入 23:39:40 之间；运行进程实际载入的脚本版本未保存；
- 旧 checkpoint 仅保存最终训练后的权重，不能由最终权重反推出是否曾加载其他初始化。

**因此旧 run 很可能是现存脚本所示的 from-scratch 训练，但旧 checkpoint 本身不能证明这一点。**

## 3. 训练配置逐项比较

| 配置 | 旧 `p2_440_22` | EXP-A1 A1 | 是否一致/影响 |
|---|---|---|---|
| epochs | 100 | 100 | 一致 |
| batch size | 8 | 8 | 一致 |
| train `drop_last` | **True** | **False** | 不同；旧每 epoch 丢 4 张，新覆盖全部 |
| optimizer | AdamW | AdamW | 一致 |
| learning rate | 1e-4 | 1e-4 | 一致 |
| betas | 脚本未传参，依赖 AdamW 默认值 | 显式 `[0.9,0.999]` | 在常用 PyTorch 默认下等价；旧历史运行库未冻结 |
| eps | 脚本未传参，依赖默认值 | 显式 `1e-8` | 同上 |
| weight decay | 0.05 | 0.05 | 一致 |
| class weights | `[1.13943803,0.89096826]` | `[1.13943809,0.89096827]` | 浮点表示差异，无实质变化 |
| loss | `nn.CrossEntropyLoss(weight=...)` | 手工记录 numerator/denominator 的 weighted CE | 数学定义与 PyTorch weighted mean 一致 |
| scheduler | CosineAnnealingLR，T_max=100 | 同左，eta_min=0 | 一致 |
| warmup | 无 | 0 epoch | 一致 |
| AMP | True | True | 一致 |
| GradScaler | 默认构造参数，未记录 scale 历史 | 显式默认等价值并记录 scale/skip | 算法名义一致，历史运行时默认值和过程不可追溯 |
| gradient clipping | 无 | 无 | 一致 |
| train shuffle | `shuffle=True`，PyTorch RandomSampler | 冻结的 100-epoch sampler | **实际顺序不同** |
| num_workers | 0 | 0 | 一致 |
| pin_memory | False | False | 一致 |
| train transforms | Resize、Grayscale、flip 0.5、ColorJitter 0.2/0.2/0.2/0.05、ToTensor、Normalize | 同一操作与参数 | 类型一致；逐样本随机参数不同 |
| validation transforms | Resize、Grayscale、ToTensor、Normalize | 同左 | 一致 |
| Normalize | mean/std `[0.5]/[0.5]` | 同左 | 一致 |
| best 规则 | `va_acc > best_acc`，同值不覆盖 | validation correct count 更大，同值保留较早 epoch | 因 val 固定 1095 张，等价 |

旧 `drop_last=True` 每 epoch 训练 547 个 batch、4376 张；EXP-A1 为 548 个 batch、4380 张。100 epochs 的总曝光数相差 400，仅约占新 run 总训练样本曝光的 0.091%。该差异真实存在，但从量级上不能单独解释 14.79 个百分点。

更重要的是随机过程：旧 run 的 `RandomSampler` 由 PyTorch RNG 生成排列，增强操作按取样顺序消耗全局 RNG；EXP-A1 的顺序由 SHA256 派生 seed 后用 Python `random.Random` 预生成，每个样本/epoch又有独立 SHA256 派生增强 seed。因此相同的数字 seed 26 **不代表相同训练轨迹**。

## 4. 旧 A1 持续收敛，新 A1 明显欠优化

| run/epoch | train loss | train accuracy | val loss | val accuracy | 说明 |
|---|---:|---:|---:|---:|---|
| 旧 / 1 | 0.7289 | 51.67% | 0.6782 | 56.26% | 初期主要预测 class 1 |
| 旧 / 60 | 0.4667 | 76.37% | 0.5474 | 70.41% | 持续改善 |
| 旧 / 80 | 0.3553 | 83.32% | 0.5146 | 76.89% | 已明显收敛 |
| 旧 / 96（best） | 0.2972 | 86.97% | 0.5235 | **78.3562%** | 858/1095 正确 |
| 旧 / 100 | 0.2906 | 87.32% | 0.5263 | 78.17% | 完成 100 epochs，exit code 0 |
| EXP A1 / 1 | 0.7183 | 51.58% | 0.7360 | 57.72% | class 1 recall 99.37%，初期偏多数类 |
| EXP A1 / 60 | 0.5959 | 62.85% | 0.6239 | 57.63% | 改善幅度有限 |
| EXP A1 / 80（best） | 0.5743 | 65.84% | 0.6176 | **63.5616%** | 696/1095 正确 |
| EXP A1 / 100 | 0.5654 | 66.48% | 0.6080 | 61.83% | 完成 100 epochs，但训练性能仍低 |

### 4.1 类别行为

- 旧 run 在 epoch 1 将 966/1095 张预测为 class 1，存在明显早期多数类偏置；随后恢复。best epoch 96 的混淆计数为 TN=388、FP=72、FN=165、TP=470，class 0/1 recall 约 84.35%/74.02%，不是类别塌缩。
- EXP-A1 A1 best 的混淆矩阵为 `[[265,195],[204,431]]`，两类都有大量命中，不是完全塌缩；final 变为 `[[366,94],[324,311]]`，对 class 1 的 recall 降至 48.98%，显示后期类别偏置发生变化。
- 新 A1 的 train accuracy 只有 66.48%，而不是 train 很高、val 很低，因此其主要问题是**训练优化停滞/欠拟合**，不是经典过拟合。
- 同一 EXP-A1 管线中的 A0 在 epoch 96 达到 78.72% val accuracy、final train accuracy 90.09%。这说明数据、评估代码和公共 optimizer 管线并非整体失效；异常更集中于 A1 通道分支与本次优化轨迹的交互。但这仍不是通道注意力必然有害的因果证明。

### 4.2 AMP 与过程可追溯性

EXP-A1 A1 在 100 epochs 中记录 25 次非有限梯度导致的 GradScaler skipped step，最终 scale 为 2048；没有非有限 logits/loss，也没有超过连续 skip 阈值。A0 记录 24 次 skip 却正常收敛，故 skip 数量不足以解释差异，但 A1 较低的最终 scale 表明其数值动态更敏感。

旧 run 只记录 `device: cuda`，不记录 GPU、CUDA、cuDNN、torch、torchvision、timm、AMP scale、skipped step、非有限梯度或 deterministic 状态。日志未出现 `NaN` 或程序异常，且最终 exit code 为 0；但“未记录”不能解释为“从未发生 AMP skip”。

## 5. checkpoint 与日志归属：高置信，但非密码学闭环

| 项目 | 旧候选 | EXP-A1 A1 best |
|---|---|---|
| checkpoint SHA256 | `F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5` | `1A8F5EB8C392146620FCF4C82BA3FBB31326DE3C64C39113EADE7533BA59DEEE` |
| 文件大小 | 136,440,785 bytes | 136,437,393 bytes |
| checkpoint 时间 | 创建 2025-12-25 21:38:34；最后写入 23:39:40 | 创建/写入 2026-07-17 04:26:15–16 |
| checkpoint epoch | `epoch=95`，即一基 epoch 96 | `epoch_one_based=80` |
| checkpoint 指标 | `best_acc=0.7835616438356164` | validation accuracy `0.6356164383561644` |
| state_dict | 152 keys | 152 keys |
| shape | 所有 key shape 与 EXP A1 相同 | 同左 |
| 运行 provenance | 无 run id、源码哈希、数据 manifest、环境 | 有 run id、配置/源码/数据/初始化/schedule 哈希 |
| 日志 | `VIT/result/p2_440_22/trainlog.txt`，创建 2025-12-26 15:08:04，最后写入 15:10:00 | `epoch_metrics.csv`，100 行；另有 run/checkpoint manifest |

旧日志与 checkpoint 的归属不只是“时间接近”或“结构兼容”：

- 日志 epoch 96 明确输出保存到该 checkpoint 路径；
- 日志 best accuracy 的完整值与 checkpoint `best_acc` 完全相同；
- 日志 epoch 96 对应 checkpoint 的 zero-based `epoch=95`；
- 数据计数、classes、class weights、训练配置和输出路径全部吻合。

因此可给出**高置信归属判断**：现有 78.36 日志极可能就是该 checkpoint 的训练记录。仍不能称为严格证明，因为日志是在 checkpoint 完成后约 15 小时才创建/整理，二者没有共同 run id、互相记录的 SHA256 或原子 manifest；旧源码也没有在运行时冻结。

## 6. 八项最终回答

### 6.1 是否发现足以解释 78.36% 与 63.56% 的训练配置变化

**没有发现单一、已确认且足以独立解释差距的配置变化。** `drop_last` 与随机/确定性实现确实不同，其中随机采样和增强序列会使优化轨迹完全不同；但现有两次单 seed 运行不足以量化各自贡献。

### 6.2 旧 run 和 EXP-A1 是否使用相同数据

**同一数据根、同一 split 规模、同一调整后类别分布和同一类别映射，高置信相同；无法证明逐文件字节完全相同。** 旧 run 没有保存 manifest，故不应写成已完成文件级闭环。

### 6.3 旧 run 是否存在预训练或初始化不明问题

**存在初始化溯源不完整问题。** 现存脚本显示 `pretrained=False`，且没有发现旧权重加载语句，因此 from-scratch 是最符合现存证据的解释；但旧 checkpoint 自身不能证明这一点，实际初始 state、运行时源码和依赖版本均未保存。

### 6.4 差异更可能来自什么

**当前最受证据支持的是随机采样/增强与确定性数值路径改变后，A1 出现不同优化轨迹；同时保留旧运行时源码、初始化和环境无法追溯的可能。** 数据版本不是首要解释，因为根目录和调整后计数完全吻合。最终仍无法唯一判断。

### 6.5 是否建议使用历史训练方案重新公平训练 V0/V1

**如果目标是形成论文正式结构消融，建议重新训练，但应先把“历史兼容方案”完整重建并冻结，再让 V0/V1 共享同一初始化、sampler、增强、AMP 和选择规则。** 不建议直接把无法冻结的旧 checkpoint 与新 A1 横向比较，也不建议未经预注册就自动复刻旧脚本。

### 6.6 最少需要几次训练

- 只恢复一次最小配对公平性检查：最低 2 次，即 V0/V1 各 1 次、同一 seed；它仍只能是诊断。
- 若要处理本次已暴露的 A1 随机敏感性并写入论文正式表：**至少 6 次，即 3 个匹配 seed × 2 个 arm，并报告 mean±std。**

本报告不授权或准备这些训练。

### 6.7 是否保留现有 EXP-A1

**应保留。** 它具有完整的源码、配置、数据、初始化、schedule、环境和 checkpoint provenance，是有效的单 seed legacy split 诊断记录，不应删除、覆盖或重写其结果。

### 6.8 当前是否适合写入论文正式消融表

**不适合。** 原因包括：只有一个 seed；A1 收敛异常且旧/新差异尚未归因；legacy train/val 存在严重同源/近时间帧泄漏；验证集同时用于模型选择和报告；旧 run 缺失正式 provenance。现有结果最多可写入内部诊断或补充审计，不应作为正式性能结论。

## 7. 证据边界与最小后续材料

若以后要把原因从“无法唯一判断”提升为可验证结论，最少需要：

1. 冻结一份明确的历史兼容训练配置，包括 `drop_last`、RandomSampler/增强 RNG、deterministic 开关和 GradScaler 行为；
2. 保存每个 arm 的初始 state 哈希、逐 epoch sampler/augmentation 摘要和 AMP skip/scale；
3. 使用同一 versioned 数据 manifest 与同一环境；
4. 采用匹配的多 seed V0/V1 配对设计。

这些仅为审计建议；本轮没有创建训练配置、没有准备重训，也没有启动 EXP-B1 或 EXP-C1。
