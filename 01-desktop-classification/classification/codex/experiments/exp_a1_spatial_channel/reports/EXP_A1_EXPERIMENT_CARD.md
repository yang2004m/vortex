# EXP-A1 实验卡：Spatial-only vs Spatial+Channel 分类消融

## 0. 当前状态与适用范围

- 审计日期：2026-07-16
- 状态：**方案已完成，只读审计已完成；训练未开始**
- 实验性质：在固定遗留分类划分上进行的正式、可追溯、配对结构消融；不是论文旧结果复现，也不包含定位评价。
- 当前未创建模型副本、训练入口、配置或测试；未实例化/加载模型，未创建 optimizer，未执行 forward、smoke test 或任何 epoch。
- 当前只新增本实验卡；没有修改 `VIT`、`data`、原 checkpoint、`pilot_39` 或 Git 历史。
- 开跑仍有两个前置决定：用户选择预算方案 A 或 B，并明确接受“固定划分存在同采集帧泄漏风险，因此结果只能解释为该遗留划分上的内部配对比较”。

> 结论先行：现有 `Deit.py::Block` 不是 Spatial-only，`VIT.py::Block` 又改变了残差拓扑，均不能直接作为 A0。真正公平的 A0 必须从当前 `Block2` 分类计算路径派生，仅删除 patch-token 通道注意力分支及其专属 `norm3`，保留所有其余计算。

---

## 1. 实验名称、目的与唯一变量

**实验名称**

`EXP-A1 / SPATIAL-ONLY VS SPATIAL+CHANNEL CLASSIFICATION ABLATION`

**目的**

在相同数据、初始化、优化、增强、训练顺序、评价和环境下，比较：

- A0：Spatial-only
- A1：Spatial+Channel

验证启用通道注意力分支后，极光涡旋二分类验证指标是否发生稳定变化。

**唯一允许变化变量**

`enable_channel_attention ∈ {false, true}`。

通道分支专属的 `norm3` 与 `Attention_chan2` 随分支一起存在或移除；它们不属于共享主干。除此之外，模型计算、数据、初始化、训练和评价均不得变化。

参数量随通道分支增加是该变量的直接后果，但也是解释风险：本实验能回答“启用整个通道注意力分支是否有收益”，不能把差异完全拆解为注意力归纳偏置与额外容量各自的贡献。

---

## 2. 真实模型调用链与代码证据

### 2.1 当前训练和分类调用链

```text
VIT/1225最新的train.py::main
  → 硬编码 CFG（无 argparse、无命令行覆盖）
  → build_transforms
  → ImageFolder(data/Aurora-tscam调整后/train|val)
  → DataLoader
  → VIT/models/__init__.py 导出的 deit_p2_base_patch16_224
  → VIT/models/Deit.py::deit_p2_base_patch16_224
  → p2 → p2Former
  → PatchEmbed(440/22 → 20×20=400 patches)
  → cls token + 400 patch tokens
  → 8 × Block2
  → final LayerNorm
  → 丢弃 cls token，400 patch tokens 重排为 [B,512,20,20]
  → Conv2d(512→2,k=3,p=1)
  → AdaptiveAvgPool2d(1)
  → [B,2] logits
```

关键源代码位置：

- 训练入口和数据构造：`VIT/1225最新的train.py:173-226`
- 当前工厂配置：`VIT/models/Deit.py:617-620`
- `p2Former` 实际构造 `Block2`：`VIT/models/Deit.py:395-401`
- `p2` 的 patch 分类头与 logits：`VIT/models/Deit.py:454-460,469-507`

源文件冻结哈希：

- `VIT/1225最新的train.py`：`346A9A729EAF749B8CCD7537024746162F487C74D14889FABAF53D56576EFE7B`
- `VIT/models/Deit.py`：`92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE`

### 2.2 为什么不能直接比较现有 Block 与 Block2

`Deit.py::Block` 仍注册并执行 `Attention_chan`：

- `Block` 构造通道模块：`Deit.py:239-240`
- 生效代码把包含 cls token 的完整 `x1` 送入通道注意力：`Deit.py:254-256`

`Block2` 则：

- 使用另一个类 `Attention_chan2`；
- 只对 400 个 patch tokens 执行通道注意力，cls token 旁路；
- 推理分支返回通道重构后的 PSA，而 `Block` 最终返回原始空间 attention；
- 两者的返回 shape 和定位计算也不同。

因此 `Block vs Block2` 同时改变通道模块实现、cls-token 参与策略、PSA 重构和返回接口，不能作为单变量消融。

### 2.3 为什么不能直接采用 VIT.py 的纯空间 Block

`VIT/models/VIT.py::Block` 确实不含通道注意力，但其标准残差是：

```text
x = x + DropPath(SpatialAttention(norm1(x)))
```

当前 `Block2` 的公共残差路径是：

```text
x1 = x + SpatialAttention(norm1(x))
x  = x + DropPath(x2)
```

关闭通道后，当前路径中的 `x2=x1`，在 `DropPath=Identity` 时等价于 `2x + SpatialOutput`，并不等于 `VIT.py::Block` 的 `x + SpatialOutput`。此外两者的工厂配置、分类头、初始化调用和返回 API 也不同。因此 `VIT.py::Block` 只能作为“纯空间概念参考”，不能直接成为本实验 A0。

---

## 3. A0/A1 的冻结实现定义

设输入某一 block 的 token 为 `x`，空间注意力输出为 `S`：

```text
S  = SpatialAttention(norm1(x))
x1 = x + S
```

### A1：Spatial+Channel（当前 Block2 分类计算）

```text
ct, t = split_cls_and_patches(x1)
C     = Attention_chan2(norm3(t))
x2    = concat(ct, t + C)
y     = x + DropPath(x2)
z     = y + DropPath(MLP(norm2(y)))
```

### A0：Spatial-only（真正的单变量派生版）

```text
x2 = x1
y  = x + DropPath(x2)
z  = y + DropPath(MLP(norm2(y)))
```

A0 不得改成标准 ViT 残差；它必须保留当前 `Block2` 的非标准公共残差。A0 仅不注册/不调用 `norm3` 和 `Attention_chan2`。

正式实现将位于独立实验目录，通过最小包装复用原工厂生成的 patch embedding、位置编码、空间 attention、MLP、final norm 和 Conv+GAP 分类头；绝不编辑 `VIT/models/Deit.py`。A1 包装器的 feature/logits 计算必须与当前 `Block2` 数学等价。分类入口统一返回 logits，不执行仅服务定位的 PSA 重构，避免把定位开销混入分类延迟。

### 3.1 两组必须一致的结构参数

| 项目 | A0 | A1 |
|---|---:|---:|
| 输入通道/尺寸 | 1 / 440×440 | 1 / 440×440 |
| patch size / patch grid | 22 / 20×20 | 22 / 20×20 |
| token 数 | 401 | 401 |
| embed_dim | 512 | 512 |
| depth | 8 | 8 |
| spatial heads / head_dim | 8 / 64 | 8 / 64 |
| spatial Q/K/V 与 qkv_bias | 完全相同 / True | 完全相同 / True |
| MLP ratio / hidden dim | 4 / 2048 | 4 / 2048 |
| drop / attention drop / drop path | 0 / 0 / 0 | 0 / 0 / 0 |
| final norm | LayerNorm(eps=1e-6) | LayerNorm(eps=1e-6) |
| 分类头 | Conv2d(512→2,k3,p1)+GAP | 同左 |
| 通道 Q/K/V | 不存在 | 当前 `Attention_chan2` |

### 3.2 参数量

静态源代码计算如下；正式实现前必须用“只实例化、不 forward”的单元测试复核：

| 组别 | 总参数量 | state_dict tensor keys |
|---|---:|---:|
| A0 Spatial-only | 25,683,458 | 104 |
| A1 Spatial+Channel | 34,096,642 | 152 |
| A1−A0 | 8,413,184（+32.76% 相对 A0；占 A1 的 24.67%） | 48 |

每个 block 唯一删除 6 个通道专属 tensor：`norm3.weight/bias`、`attn_chan.qkv.weight/bias`、`attn_chan.proj.weight/bias`。8 个 block 共删除 48 个 keys。

### 3.3 预训练与初始化

- `pretrained=False`；两组从头训练。
- 不加载 `p2_440_22/model_best.pth` 或任何旧 checkpoint。
- 当前工厂的 `pretrained=True` 指向尺寸/patch/通道/embed 均不匹配的 DeiT Base 权重，不纳入本实验。
- 不能只“分别设置同一个 seed 后构造 A0/A1”，因为删除模块会改变 RNG 消耗顺序。
- 每个 seed 先构造一份完整 A1 canonical 初始化；A0 从同一份 canonical 状态移除 48 个通道专属 keys。全部 104 个共享 tensor 必须逐键 shape、dtype、SHA256 和 bitwise value 一致；否则训练不得开始。

---

## 4. 数据审计与数据合同

固定根目录：

`D:\Study\classification\data\Aurora-tscam调整后`

### 4.1 数量和类别

| split | 类别 0 | 类别 1 | 合计 |
|---|---:|---:|---:|
| train | 1,922（43.88%） | 2,458（56.12%） | 4,380 |
| val | 460（42.01%） | 635（57.99%） | 1,095 |
| 合计 | 2,382 | 3,093 | 5,475 |

- 全部 5,475 个数据文件为 `.jpg`，目录中无额外非图像文件。
- `ImageFolder` 的真实映射为 `{'0': 0, '1': 1}`。
- 当前代码把类别 1 当正类；项目既有语义约定为 `0=non-vortex`、`1=vortex`。但目录名本身只编码数字，因此正式输出须同时保存目录原名、编号和该外部语义说明，不能把语义说成由文件夹独立证明。
- 对 5,475 张图逐文件计算 SHA256：train/val 跨 split 共享 hash 为 0，跨 split 完整文件名交集为 0；train 内和 val 内也均无精确 SHA 重复组。
- `data/Aurora/loc_test` 的 39 张图与分类池在完整文件名、SHA256、规范帧 ID 上交集均为 0；当前训练入口不引用 `loc_test` 或 `box.txt`。它们不得进入训练、验证或模型选择。

### 4.2 重要阻塞性解释风险：采集帧泄漏

“无 SHA256 重复”不等于划分独立。去除文件名前缀 `c_/h_/m_/r_` 后：

- train 有 1,217 个规范采集帧 ID，val 有 774 个；
- 773 个规范 ID 同时出现在 train 和 val；
- 影响 1,091/1,095（99.63%）张 val 图和 2,409/4,380（55.00%）张 train 图；
- 唯一未同秒共享 ID 的 4 张 val 图，与 train 中最近帧也仅相差 20 秒；
- 35 个共享 ID 的跨 split 类别集合冲突；另有 train 内 36 个、val 内 6 个规范 ID 自身跨越类别 0/1。

这里高置信确认的是“同秒或 20 秒内的采集时间关系”，尚未进行视觉近重复相似度实验。本轮不能重划分，因此：

1. A0/A1 可在完全相同的固定遗留划分上做内部配对比较；
2. 验证 Accuracy/F1 不能解释成独立采集帧泛化性能；
3. 架构差值也可能受到两种模型利用同源信息能力不同的影响；
4. 若要形成可发表的独立泛化结论，需另行授权按规范采集 ID 分组的数据划分实验，不能在 EXP-A1 中暗改。

### 4.3 开跑前数据合同

预检必须重新生成并保存只读 manifest，验证：

- 目录绝对路径、4 个类别子目录计数与上述值完全一致；
- class mapping 完全一致；
- 5,475 个相对路径、文件大小和 SHA256 与预检 manifest 一致；
- 跨 split 精确 SHA 重复仍为 0；
- 任何 `loc_test`/`box.txt` 路径均未进入样本列表；
- 不执行重新随机划分、不移动或写入任何数据文件。

数据质量审计的作用是把上述条件变为自动化开跑门槛，而不是仅记录目录总数。

---

## 5. 冻结训练配置

以下是对当前脚本核验后，为 EXP-A1 显式冻结的公共配置。A0/A1 完全相同。

| 项目 | EXP-A1 冻结值 | 当前脚本审计说明 |
|---|---|---|
| epochs | 100 | 相同；无 early stopping |
| batch size | 8 | 相同 |
| train drop_last | **False** | 当前脚本为 True，每 epoch 随机漏 4 张；EXP-A1 明确改为 False，使 4,380 张每 epoch 均被消费。两组统一，非实验变量 |
| train/val batches | 548 / 137 | train 最后一批 4 张；val 不丢样本 |
| optimizer | AdamW | 显式 `betas=(0.9,0.999), eps=1e-8, amsgrad=False`；所有参数同一组 |
| learning rate | 1e-4 | 相同 |
| weight decay | 0.05 | 相同；bias/LayerNorm 不做额外豁免，以保持旧优化定义 |
| scheduler | CosineAnnealingLR | `T_max=100, eta_min=0, last_epoch=-1`；无 warmup |
| scheduler 时序 | 每个 epoch 验证后 step | 日志同时记录“本 epoch实际使用 LR”和 step 后 LR，避免旧日志口径混淆 |
| loss | weighted CrossEntropyLoss | 类权重由 train 固定计数计算：`[1.1394380853, 0.8909682669]` |
| gradient accumulation | 1 | 无累积 |
| gradient clipping | 无 | 不新增 |
| AMP | 训练开启 | `autocast + GradScaler`；验证/正式指标和延迟用 FP32 |
| train shuffle | True | 使用独立、可复现的 sampler generator |
| val shuffle | False | 固定字典序 manifest |
| num_workers | 0 | 与当前 Windows 脚本一致 |
| pin_memory | False | 与当前脚本一致 |
| 初始化 | 当前工厂随机初始化 | 但采用每 seed 的 A1 canonical 配对初始化 |
| 预训练/旧 checkpoint | 均不使用 | `pretrained=False` |
| 模型选择 | 最高 validation accuracy | 仅严格提升时更新；相同准确率保留最早 epoch |
| final epoch | 固定 epoch 100 | 同时保存 final 指标，不用定位指标选择模型 |

### 5.1 数据增强与输入

训练：

```text
Resize(440×440, bilinear，PIL antialias行为显式记录)
→ Grayscale(1)
→ RandomHorizontalFlip(p=0.5)
→ ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
→ ToTensor
→ Normalize(mean=[0.5], std=[0.5])
```

验证：

```text
Resize(440×440, 同一插值定义)
→ Grayscale(1)
→ ToTensor
→ Normalize([0.5],[0.5])
```

每个 seed 将预先冻结每 epoch 的样本顺序，并用 `(seed, epoch, relative_path)` 派生每张图的增强 RNG；A0/A1 的样本顺序、翻转结果和 ColorJitter 参数必须逐样本一致。不得依赖模型构造是否多消费随机数来间接控制增强。

### 5.2 确定性与环境控制

- 方案 A seeds：`[26]`
- 方案 B seeds：`[26, 42, 3407]`
- 每个 seed 的 A0/A1 使用相同 canonical 初始化、sampler 和增强清单。
- 固定 Python、NumPy、PyTorch、CUDA seeds；设置 `PYTHONHASHSEED`。
- 设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.backends.cudnn.deterministic=True`、`benchmark=False`、`torch.use_deterministic_algorithms(True)`。
- 若某个算子不能在严格确定性模式运行，必须停止，不得静默关闭确定性。
- 同一台 GPU 串行运行；记录温度/驱动不可控因素和实际 arm 顺序。方案 B 使用预定交错顺序降低固定先后偏差。
- 每轮保存 source/config/data/init/environment SHA 和运行前后 Git 状态。

已核验的当前环境基线：

- Windows 10 build 26100
- Python 3.7.13
- PyTorch 1.10.0+cu113
- torchvision 0.11.0+cu113
- timm 0.6.13
- NumPy 1.21.5，Pillow 9.3.0
- CUDA runtime 11.3
- NVIDIA GeForce RTX 3080 Ti 12 GiB，driver 591.86

当前普通 shell 直接 import 此环境会遇到 NumPy/MKL DLL 搜索失败；既有 pilot 已证明通过先配置 conda DLL 搜索目录可正常工作。正式代码必须在导入 NumPy/Torch 前完成独立 runtime bootstrap，并记录实际加载路径；不得下载、升级或修改环境来绕过问题。

---

## 6. 两个预算方案（本轮不代用户选择）

| 方案 | A0 | A1 | 配对 seeds | 总训练次数 | 汇总方式 |
|---|---:|---:|---|---:|---|
| A：最小正式验证 | 1 | 1 | 26 | 2 | 报告单 seed 指标和 `A1−A0`，不能估计跨 seed 方差 |
| B：多种子正式结果 | 3 | 3 | 26, 42, 3407 | 6 | 每个指标报告 mean±sample std（ddof=1）及逐 seed 配对差值 |

- 方案 A 训练次数：2；方案 B 训练次数：6。
- “完整推理次数”按训练后的分类评价计：每个训练 run 对 best checkpoint 和 final checkpoint 各完整评价一次，因此方案 A 为 4 次 val 分类评价，方案 B 为 12 次；训练过程中的每 epoch val 不计入这里的独立最终评价次数。
- 两个方案均为 0 次定位推理、0 次对 39 张 `loc_test` 的评价。
- 用户尚未选择 A 或 B；不得自动采用 B，也不得在 A 完成后自动追加 B。

---

## 7. 正式指标与统一口径

模型选择只使用 1,095 张固定 validation 的 Accuracy；39 张定位集完全不参与。

每个 arm/seed 至少输出：

1. overall Accuracy；
2. class 1（vortex/positive）的 Precision、Recall、F1；
3. macro Precision、Recall、F1；
4. 两类各自的 precision、recall、F1、support；
5. confusion matrix，固定行=true、列=pred，类别顺序 `[0,1]`；
6. best epoch、best validation accuracy 及该 epoch 全部指标；
7. epoch 100 的 train/validation loss、accuracy 和全部正式指标；
8. 每 epoch 的 train/val loss、accuracy、LR 曲线 CSV 和 PNG；
9. best 与 final 的逐样本预测 CSV：relative_path、SHA256、true/pred id、数字目录名、语义别名、logits、softmax probability、correct；
10. 总参数量、可训练参数量、state_dict keys 和分模块参数量；
11. best/final checkpoint 的文件大小和 SHA256；
12. 单图分类推理延迟。

指标边界：分母为 0 时定义该 precision/recall/F1 为 0，并在报告中标记，不依赖库的隐式 warning 行为。

单图延迟固定为：best checkpoint、batch=1、`[1,1,440,440]`、模型 logits-only、`eval + inference_mode`、FP32、GPU 上预热 50 次、计时 200 次、每次前后 `cuda.synchronize()`；排除图片解码、预处理和 host-to-device 传输，报告 mean/median/p95。两组在同一会话和 GPU 上交错测量。

方案 B 对主要指标同时报告每 seed 的 `A1−A0`、三 seed 均值与 sample std；n=3 不做未经预注册的显著性宣称。

---

## 8. 计划创建的文件（当前尚未创建）

所有文件只能位于：

`D:\Study\classification\codex\experiments\exp_a1_spatial_channel\`

计划结构：

```text
code/
  runtime_bootstrap.py
  model_ablation.py
  dataset_contract.py
  metrics.py
  run_tests.py
  run_exp_a1.py
configs/
  exp_a1_common.json
  scheme_a.json
  scheme_b.json
tests/
  test_model_structure.py
  test_block2_equivalence.py
  test_paired_initialization.py
  test_dataset_contract.py
  test_deterministic_sampling.py
  test_metrics.py
  test_output_safety.py
reports/
  EXP_A1_EXPERIMENT_CARD.md
  EXP_A1_RESULT_<timestamp>.md              # 仅获准运行后
outputs/
  <scheme>_<timestamp>/
    run_manifest.json
    environment.json
    git_status_before.txt
    git_status_after.txt
    source_hashes_before.json
    source_hashes_after.json
    dataset_manifest.csv
    dataset_contract_report.json
    initialization_pairing_report.json
    test_report.txt
    aggregate/
    spatial_only/seed_<seed>/
    spatial_channel/seed_<seed>/
temporary/
  <scheme>_<timestamp>/                     # 仅原子写入临时文件
```

每个 arm/seed 输出目录至少包含：`resolved_config.json`、`run_status.json`、`epoch_metrics.csv`、`train.log`、best/final metrics JSON、best/final predictions CSV、confusion matrix CSV/PNG、curves CSV/PNG、parameter_report.json、latency.json、checkpoint manifest 和两个 checkpoint。

本轮实际新增/修改的唯一文件：

- `reports/EXP_A1_EXPERIMENT_CARD.md`

原始 `VIT/models/Deit.py`、原训练脚本、数据、既有 checkpoint 和 `pilot_39` 不得改动。

---

## 9. 单元测试与预检门槛

训练前全部测试必须通过：

1. A1 block 包装器与当前 `Block2` 在相同参数、相同输入下输出 logits feature 等价；
2. A0/A1 除 48 个通道专属 keys 外，全部结构参数和张量完全一致；
3. 参数量严格为 A0 `25,683,458`、A1 `34,096,642`；
4. 两组输入、patch/token、depth/heads/MLP/head 配置完全相同；
5. A0 forward 图中不存在 `norm3/attn_chan` 调用，A1 恰有 8 个；
6. paired initialization 的 104 个共享 tensor bitwise 相同；
7. 固定 seed 下两组 sampler 顺序和逐样本增强参数完全一致；
8. 数据计数、class mapping、逐文件 hash、split 隔离和 loc_test 排除全部通过；
9. confusion matrix、binary/macro/per-class P/R/F1 在人工小例上精确正确；
10. 输出只允许写入本实验的新时间戳目录，遇到已存在目录必须拒绝覆盖；
11. 确定性设置成功，不允许 fallback；
12. source/data 运行前后 hash 一致。

这些测试中的 synthetic tensor forward 只会在用户选择预算并再次授权开跑后执行；本轮没有执行。

---

## 10. 完整拟运行命令

以下命令是计划值，目前未执行。`<SCHEME>` 必须由用户明确选择为 `scheme_a` 或 `scheme_b`。

### 10.1 全部单元测试（runtime bootstrap 后运行）

```powershell
& 'D:\anaconda\envs\torch\python.exe' -B 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\code\run_tests.py' --tests-dir 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\tests'
```

### 10.2 数据、源码、结构和输出路径预检

```powershell
& 'D:\anaconda\envs\torch\python.exe' -B 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\code\run_exp_a1.py' --config 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\configs\<SCHEME>.json' --stage preflight
```

### 10.3 正式训练与统一评价

```powershell
& 'D:\anaconda\envs\torch\python.exe' -B 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\code\run_exp_a1.py' --config 'D:\Study\classification\codex\experiments\exp_a1_spatial_channel\configs\<SCHEME>.json' --stage train-evaluate
```

脚本将为所选方案创建唯一 `outputs/<scheme>_<timestamp>/`。如果目录已存在则停止，不得覆盖。方案 A 只运行 seed 26 的 A0/A1；方案 B 只运行三个预注册 seed 的 6 个 run。

---

## 11. checkpoint 命名与追溯

每个 run 只保存 best 和 final，不保存每个 epoch：

```text
exp_a1_a0_spatial_only_seed0026_best.pth
exp_a1_a0_spatial_only_seed0026_final.pth
exp_a1_a1_spatial_channel_seed0026_best.pth
exp_a1_a1_spatial_channel_seed0026_final.pth
```

其他 seed 替换四位 seed。checkpoint 内必须包含：model state、arm、seed、epoch、best/final 指标、冻结 config、class mapping、class weights、source/config/data/init hashes 和环境摘要；不含旧 checkpoint 权重。写入采用本实验 `temporary/<timestamp>` 下的临时文件和原子替换，只更新本次新目录内的 best，不覆盖任何既有运行。

---

## 12. 时间、GPU 和磁盘预算

历史 A1 日志的 100 个 epoch：median 52.3 s/epoch、mean 52.579 s/epoch，epoch 合计 87.63 min。该日志未记录 GPU/软件版本，且 EXP-A1 会增加严格记录并把 train `drop_last` 改为 False，因此只能作预算依据。

- 单次训练预计：约 1.5–2.0 小时；异常情况下按 3 小时停止门槛检查。
- 方案 A：2 次训练，预计 3–4 GPU-hours；含预检、最终评价和报告约 3.5–4.5 小时墙钟时间。
- 方案 B：6 次训练，预计 9–12 GPU-hours；串行墙钟约 10–13 小时。

FP32 state_dict 理论体积：A0 约 98 MiB，A1 约 130 MiB；每 run 保存 best+final：

- 方案 A 正式输出预计约 0.5–0.7 GiB；建议预留至少 1 GiB；
- 方案 B 正式输出预计约 1.5–2.0 GiB；建议预留至少 2.5 GiB；
- 原子保存的临时峰值额外约 0.15 GiB。

审计时 D 盘可用空间约 114.7 GiB，容量不是当前阻塞项。不得为了腾空间删除任何既有实验输出。

---

## 13. 主要风险

| 风险 | 严重度 | 控制方式 |
|---|---|---|
| train/val 同秒或 20 秒内采集帧高度重合 | 高 | 固定披露；仅解释为 legacy split 内部配对比较；发表前另做按采集 ID 分组实验 |
| 35 个跨 split 规范 ID 类别集合冲突，split 内也有同 ID 异标签 | 高 | manifest 明示；本实验不暗改标签；限制结论 |
| A1 比 A0 多 8.41M 参数 | 中高 | 报告参数量；结论限定为“启用分支”的总体效应，不声称纯归纳偏置效应 |
| 同 seed 独立构造仍会产生共享初始化差异 | 高 | A1 canonical 初始化后裁剪 A0；逐张量 bitwise gate |
| 当前脚本随机增强/CUDA 不完全确定 | 高 | 独立 sampler/增强清单和严格 deterministic flags；失败即停 |
| Python 环境 DLL 搜索失败 | 中高 | 独立 runtime bootstrap；不改环境、不下载；导入失败即停 |
| 旧源码与旧日志版本不可冻结 | 中 | 新实验保存所有源码/config hash；不把旧 checkpoint 当初始化或正式结果 |
| 当前 loss 日志聚合口径不严格 | 中 | 新 evaluator 按逐样本 loss numerator/denominator 统一聚合并测试 |
| validation 兼作模型选择和结果报告，无独立分类 test | 中高 | 明确称 validation 指标；不宣称独立 test 性能 |
| A0/A1 训练时长不同、GPU 状态漂移 | 中 | 同机串行、记录顺序和 GPU 环境；方案 B 预定交错顺序 |

---

## 14. 停止条件

满足任一项立即停止，不自行修参数或重跑：

1. 用户未明确选择方案 A/B；
2. 任一输出路径准备写到本实验目录之外，或拟用时间戳目录已存在；
3. `VIT/models/Deit.py`、原训练脚本或数据 hash 与预检不一致；
4. Git 出现除用户已知 6 个 tracked 移动状态之外的未知 tracked 修改；
5. 数据计数/class mapping 不符、跨 split 精确 SHA 重复不再为 0，或 loc_test 进入样本清单；
6. A0/A1 存在除通道分支 48 keys 外的结构差异；
7. 参数量不等于预注册值，或共享初始化任一 tensor 不 bitwise 相同；
8. A1 包装器与当前 Block2 分类 feature/logits 不等价；
9. 任一单元测试或 deterministic 配置失败；
10. CUDA OOM、NaN/Inf、数据解码错误、磁盘不足或环境改变；
11. 某 run 中断或未满 100 epoch；只记录失败状态，不自动改变参数续跑；
12. 程序准备加载旧 checkpoint、重新划分数据、训练定位集或自动启动后续实验。

已知的规范帧时间重合不会被悄悄“修复”；若用户接受固定 legacy split，它是结论限制而非运行中才发现的意外。

---

## 15. 成功标准

成功不以 A1 必须优于 A0 或达到某个准确率为条件。必须同时满足：

1. 所选方案的 2 或 6 个 run 均按冻结配置完成 100 epoch；
2. 全部模型/初始化/数据/指标/输出安全测试通过；
3. 两组每个 paired seed 的共享初始化、样本顺序和增强参数一致；
4. 4,380/1,095 固定 split 完整使用，39 张 loc_test 始终隔离；
5. best、final、曲线、逐样本预测、混淆矩阵、参数量、checkpoint size/hash 和延迟均完整；
6. 方案 B 正确输出逐 seed 结果、paired delta 和 mean±sample std；方案 A 明确不报告跨 seed 方差；
7. 所有写入均位于唯一的新实验输出目录，原始源代码、数据和既有结果运行前后 hash 不变；
8. 报告明确保留采集帧泄漏、无独立 test 集和参数容量差异三项限制；
9. 完成后停止，不自动定位评价、不自动开始后续结构消融、不提交 Git。

---

## 16. 21 项实验前汇报清单

| # | 项目 | 结论 |
|---:|---|---|
| 1 | 实验名称 | EXP-A1 / Spatial-only vs Spatial+Channel Classification Ablation |
| 2 | 实验性质 | 固定 legacy split 的正式配对分类消融；非定位、非旧论文复现 |
| 3 | 对照/实验组 | A0 Spatial-only / A1 Spatial+Channel |
| 4 | 唯一变量 | 是否启用 patch-token `Attention_chan2` 分支及其专属 norm3 |
| 5 | 模型调用链 | 440×440灰度→22 patch→400 patches→8 blocks→Conv2d head→GAP logits |
| 6 | 参数量 | A0 25,683,458；A1 34,096,642 |
| 7 | 预训练 | 否；不加载任何旧 checkpoint |
| 8 | 数据量/分布 | train 4380=(1922,2458)；val 1095=(460,635)；精确 SHA 重复 0 |
| 9 | 训练超参数 | 见第5节，所有隐式默认已显式化 |
| 10 | 方案训练次数 | A=2；B=6；等待用户选择 |
| 11 | 随机种子 | A=[26]；B=[26,42,3407]，每 seed 配对 |
| 12 | 完整命令 | 见第10节，当前未执行 |
| 13 | 单次预计时间 | 1.5–2.0 h |
| 14 | 总 GPU 时间 | A 3–4 GPU-h；B 9–12 GPU-h |
| 15 | 磁盘占用 | A 0.5–0.7 GiB；B 1.5–2.0 GiB |
| 16 | 新增/修改文件 | 当前仅本实验卡；计划文件见第8节，均在独立目录 |
| 17 | checkpoint 命名 | `exp_a1_<a0|a1>_<arm>_seed####_<best|final>.pth` |
| 18 | 输出目录 | `codex/experiments/exp_a1_spatial_channel/outputs/<scheme>_<timestamp>/` |
| 19 | 风险 | 采集帧泄漏、异标签、容量差、初始化与确定性、无独立 test |
| 20 | 停止条件 | 见第14节；任何 gate 失败即停 |
| 21 | 成功标准 | 完成预注册 runs 和全套可追溯输出，不以 A1 获胜为标准 |

当前尚未开始运行。请回复“确认开始该实验”后再执行。
