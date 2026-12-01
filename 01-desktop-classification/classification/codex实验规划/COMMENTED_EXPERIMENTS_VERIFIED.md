# COMMENTED_EXPERIMENTS_VERIFIED.md
## PPCAM 被注释实验方案 — 第二轮严格核实

**核实日期**: 2026-07-16
**核实范围**: `VIT/models/Deit.py`, `TS-CAM/lib/models/deit.py`, `VIT/1225最新的train.py`, `VIT/eval_loc.py`, `可以使用到论文里的结果/models_vit_tscam_和vis相关.py`

---

## 零、Block 与 Block2 的真实定义（先解决冲突）

### VIT/models/Deit.py 中的定义

#### Block (Deit.py:224-268)

| 属性 | 值 |
|------|-----|
| 空间注意力 | `Attention` ✅ |
| 通道注意力 | `Attention_chan` ✅ |
| 通道注意力 cls 分离 | **否** — 第254行 `self.attn_chan(self.norm3(x1))` 传入全部 token（含 cls） |
| 通道注意力 cls 分离（注释路径）| **是** — 第250-252行注释掉了仅 patch 的版本 |
| **训练时返回值** | `x`（token 特征） |
| **推理时返回值** | `weights`（原始空间注意力图）⚠️ PSAM 计算了 new_weight 但丢弃 |
| PSAM 是否参与推理输出 | **否** — `new_weight` 在 267 行被注释掉，268 行返回 `weights` |

#### Block2 (Deit.py:271-317)

| 属性 | 值 |
|------|-----|
| 空间注意力 | `Attention` ✅ |
| 通道注意力 | `Attention_chan2` ✅ |
| 通道注意力 cls 分离 | **是** — 第299行 `self.attn_chan(self.norm3(t))` 仅 patch token |
| **训练时返回值** | `x`（token 特征） |
| **推理时返回值** | `new_weight`（PSAM 计算后的注意力图，head-averaged [B,1,N,N]）|
| PSAM 是否参与推理输出 | **是** — `q2=q@weights2`, `k2=k@weights2`, 重建注意力 |

#### Block 与 Block2 的差异（3个变量同时变化）

| 差异点 | Block | Block2 |
|--------|-------|--------|
| 通道注意力实现 | `Attention_chan` | `Attention_chan2` |
| cls token 是否参与通道注意力 | 参与 | 不参与 |
| 推理返回值 | 空间注意力 weights | PSAM 输出 new_weight |

> ⚠️ **关键结论**: Block 与 Block2 同时改变了 3 个变量，不能作为单变量消融实验！

### TS-CAM/lib/models/deit.py 中的定义（独立副本）

#### Block2 (TS-CAM 版本, 第757-803行) — "没有psam" 版本

| 属性 | 值 |
|------|-----|
| 空间注意力 | `Attention` ✅ |
| 通道注意力 | `Attention_chan2` ✅ |
| 通道注意力 cls 分离 | **是** |
| **推理时返回值** | `weights`（原始空间注意力）⚠️ 不含 PSAM |
| PSAM q@weights2 计算 | **不存在** |

#### Block2 (TS-CAM 注释版本, 第285-331行) — "p2模型 小论文代码"

| 属性 | 值 |
|------|-----|
| 推理时返回值 | `new_weight`（PSAM 输出）✅ |

---

## 一、PSAM 的真实执行阶段

### 在 VIT/models/Deit.py 中

| 阶段 | PSAM 是否执行 | 详情 |
|------|-------------|------|
| **训练时** | ❌ 不执行 | Block2.forward() 第306-307行：`if self.training: return x` — 不计算 q@weights2 |
| **推理时** | ✅ 执行但不使用 | Block2 计算 `q2@weights2` 并返回 `new_weight`，但 `p2.forward()` 第522行 `cams=feature_map` 丢弃了 PSA map |
| **PSA map 是否参与反向传播** | ❌ 不参与 | PSAM 在 `if not self.training` 分支中，推理时无梯度 |
| **训练时是否生成 PSA map** | ❌ 否 | 训练时 Block2 只返回 x |
| **推理时是否生成 PSA map** | ✅ 生成但丢弃 | `cam` 变量计算了但未返回 |

### 论文 "PSAM 不参与分类" 的代码验证

```
训练时：Block2 返回 x → 经过 Conv2d head → GAP → logits → CE loss
        PSAM (q@weights2) 完全不在训练路径中
推理时：PSAM 被计算，用于生成注意力图（但当前代码丢弃了它）

结论：论文表述与代码一致。PSAM 不参与分类训练。
但是：论文声称 PPCAM = PSA × SAF，而代码返回的是 SAF only。
```

---

## 二、当前 PPCAM 实际使用的定位图（关键发现）

### 调用链追踪

```
VIT/1225最新的train.py
  → model = deit_p2_base_patch16_224(...)
    → p2(img_size=440, patch_size=22, in_chans=1, embed_dim=512, depth=8, num_heads=8)
      → p2Former.__init__() : self.blocks = [Block2 × 8]  (每层 Block2 使用 Attention_chan2)
      → p2.forward(x):
          1. forward_features(x):
             - 训练: blk(x) → 只返回 x
             - 推理: blk(x) → 返回 (x, new_weight)  ← PSAM 输出
             - 收集 attn_weights = [new_weight_l0, ..., new_weight_l7]
          2. x_patch → reshape → Conv2d head → GAP → logits
          3. feature_map = x_patch.detach().clone()  ← SAF map
          4. cam = Σ(attn_weights)[:,0,1:]  ← PSA map（来自 PSAM）
          5. cams = feature_map  ← ⚠️ 使用 SAF only
          6. return (logits, nn.ReLU()(cams))  ← 返回 SAF map
```

### 最终定位图 = SAF map only

```
实际返回值: nn.ReLU()(feature_map)  ← Conv2d 输出的语义感知特征图
论文公式:   PPCAM = SAF ⊙ PSA      ← 声称是逐元素乘积
```

> 🚨 **重大风险 #1**: 论文公式 PPCAM = PSA × SAF 与当前代码不一致。
> 代码第521行 `# cams = cams * feature_map` 被注释，第522行 `cams = feature_map` 生效。

### TS-CAM 旧版代码中的实现（注释版本, 第1-542行）

```python
# TS-CAM/lib/models/deit.py 第535行（注释块内）:
cam = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
cams = cam * feature_map  # ← 这才是 PSA × SAF！
return x_logits, nn.ReLU()(cams)
```

> **重大发现**: TS-CAM 目录下的旧版 PPCAM 代码（已全注释）使用了 `cam * feature_map`。
> 如果论文 Table I 的 P=76.03, R=83.46, F1=79.51 是用旧版代码跑的，
> 则数据来源于 PSA×SAF，而非当前代码的 SAF only。

---

## 三、Attention_chan vs Attention_chan2 维度核实

### 输入输出维度

| | Attention_chan | Attention_chan2 |
|------|---------------|-----------------|
| 输入 x | [B, N, C] | [B, N, C] |
| q, k, v | [B, heads, N, head_dim] | [B, heads, N, head_dim] |
| attn | `(qᵀ @ k) * scale` → [B, heads, head_dim, head_dim] | 同 |
| weights2 | `attn.transpose(-2,-1)` → [B, heads, head_dim, head_dim] | `attn` → [B, heads, head_dim, head_dim] |
| 权重形状差异 | transpose 后的矩阵 | 原始矩阵 |
| x 输出 | [B, N, C] | [B, N, C] |

### 互换兼容性分析

| 检查项 | 结论 |
|--------|------|
| 形状是否兼容 | ✅ 两者 weights2 都是 [B, heads, head_dim, head_dim] |
| 直接互换是否报错 | ✅ 不报错（维度完全兼容）|
| 互换后 PSAM 结果是否相同 | ❌ 不同（weights2 互为转置，q@weights2 结果不同）|
| 是否只改变一个变量 | ✅ 只改变 weights2 矩阵方向 |
| 是否需要重新训练 | ✅ 需要 — 通道注意力层的 weights2 影响训练时的 token 特征更新 |

---

## 四、逐项实验候选核实

### A. 纯空间注意力 vs 空间+通道注意力

| 项目 | 内容 |
|------|------|
| 对照组 | Block2（空间+通道交替注意力） |
| 实验组 | VIT.py 中的 Block（纯空间，无通道注意力） |
| 唯一变化变量 | 是否有通道注意力层 |
| 公平消融 | ✅ 是 |
| 需要重新训练 | ✅ 是 |
| 预计训练次数 | 1 次（Block2对照组已有）|
| 已有 checkpoint | Block2: `VIT/result/p2_440_22/model_best.pth`; Block: `VIT/result/调整前/VIT/model_best.pth` |
| 当前代码可直接运行 | 需要修改 p2Former 的 blocks 初始化 |
| 适合正文 | ✅ 核心方法论消融 |

### B. cls token 参与 vs 不参与通道注意力

| 项目 | 内容 |
|------|------|
| 对照组 | Block2（cls 不参与通道注意力）|
| 实验组 | 修改 Block2 使 cls 参与通道注意力 |
| 唯一变化变量 | 通道注意力的输入是否含 cls |
| 公平消融 | ✅ 是 |
| 需要重新训练 | ✅ 是 |
| 预计训练次数 | 1 次 |
| 已有 checkpoint | ❌ 无 |
| 当前代码可直接运行 | 需要修改 Block2.forward() 的通道注意力输入 |
| 适合正文 | ✅ PSAM 设计核心消融 |
| 注意 | 需要保持 Block2 的其他部分不变（仍用 Attention_chan2，仍返回 new_weight） |

### C. Attention_chan vs Attention_chan2

| 项目 | 内容 |
|------|------|
| 对照组 | Block2 + Attention_chan2（当前）|
| 实验组 | Block2 + Attention_chan（改通道注意力实现）|
| 唯一变化变量 | weights2 是否转置 |
| 公平消融 | ✅ 是 |
| 需要重新训练 | ✅ 是 |
| 预计训练次数 | 1 次 |
| 已有 checkpoint | ❌ 无（Block 用了 Attention_chan 但还有其他变量混杂）|
| 适合正文 | 适合补充材料 |

### D. SAF only、PSA only、PSA×SAF、attention×feature 四种定位图

| 项目 | 内容 |
|------|------|
| 对照组 | SAF only（当前代码）|
| 实验组A | PSA only: `return ReLU(cam)` |
| 实验组B | PSA×SAF: `return ReLU(cam * feature_map)` |
| 实验组C | attn×feature: `return ReLU(cam * feature_map)` 但 cam 为空间注意力 |
| 唯一变化变量 | 最终返回的定位图来源 |
| 公平消融 | ✅ 是 |
| 需要重新训练 | ❌ 不需要（仅改推理时返回值）|
| 已有 checkpoint | `VIT/result/p2_440_22/model_best.pth` 可直接用 |
| 当前代码可直接运行 | 仅需取消/改注释后做推理 |
| 适合正文 | ✅ 核心设计选择消融 |
| ⚠️ 注意 | 如果论文 Table I 数据是用 TS-CAM 旧版 PSA×SAF 跑的，则需要用 PSA×SAF 重新验证数据一致性 |

### E. CNN+ViT vs patch embedding ViT

| 项目 | 内容 |
|------|------|
| 对照组 | PatchEmbed ViT（当前）|
| 实验组 | ResNet backbone + ViT encoder |
| 唯一变量 | 特征提取方式 |
| 公平消融 | ⚠️ 参数总量和预训练不一致，不是严格单变量 |
| 需要重新训练 | ✅ 是 |
| 代码完整度 | ⚠️ ResNet backbone 相关代码被注释且不完整 |
| 已有 checkpoint | ❌ 无 |
| 适合正文 | 不适合（变量混杂 + 代码未完成）|

### F. 正弦位置编码 vs 可学习位置编码

| 项目 | 内容 |
|------|------|
| 对照组 | 可学习 pos_embed（当前）|
| 实验组 | PositionEmbeddingSine |
| 唯一变量 | 位置编码方式 |
| 公平消融 | ⚠️ 正弦编码 `not_mask = torch.ones((18,18))` 硬编码了 grid 大小，440/22=20 不匹配 |
| 需要修改代码 | ✅ 需要修正 grid 大小 |
| 适合正文 | 适合补充材料 |

### G. 标准 ViT 参数 vs 极光定制参数

| 项目 | 内容 |
|------|------|
| 对照组 | img_size=440, patch=22, in_chans=1, embed=512, depth=8, heads=8 |
| 实验组 | img_size=224, patch=16, in_chans=3, embed=768, depth=12, heads=12 |
| 变化变量 | 输入尺寸、通道数、嵌入维度、层数、头数 — **5个变量同时变化** |
| 公平消融 | ❌ 不是单变量消融 |
| 适合正文 | 不适合作为消融实验 |

### H. Sigmoid vs raw logits

| 变化变量 | 输出层激活函数 |
| 需要重新训练 | ✅ 影响 loss 计算 |
| 适合正文 | 不适合（训练策略细节，非方法论消融）|

### I. Linear head vs Conv2d head

| 项目 | 内容 |
|------|------|
| 对照组 | Conv2d head（p2 当前使用）|
| 实验组 | Linear head（p2Former 使用）|
| 唯一变量 | 分类头类型 |
| 公平消融 | ✅ |
| 需要重新训练 | ✅ 是 |
| 现有 checkpoint | Linear: `VIT/result/调整前/VIT/model_best.pth` |
| 适合正文 | 适合补充材料 |

### J. 灰度 vs RGB 输入

| 变化变量 | 输入通道数 |
| 公平消融 | ⚠️ 灰度丧失颜色信息，不是公平对比 |
| 适合正文 | 适合补充材料（解释为什么用灰度）|

### K. Weighted CE vs Plain CE

| 变化变量 | 损失函数 |
| 需要重新训练 | ✅ |
| 公平消融 | ✅ |
| 适合正文 | 不适合（训练策略细节）|

### L. Circle mask on/off

| 需要重新训练 | ❌ 不需要 |
| 公平消融 | ✅ |
| 适合正文 | 适合补充材料（极光图像特有）|

### M. 不同 top_ratio

| 需要重新训练 | ❌ 不需要 |
| 已有 checkpoint | 可直接用 |
| 适合正文 | ❌ 阈值扫描应放补充材料 |

### N. CAM vs Grad-CAM

| 需要重新训练 | ❌ 不需要 |
| 适用范围 | 仅 ResNet baseline，不适用于 ViT/PPCAM |
| 适合正文 | 不适合（仅外部 baseline）|

---

## 五、优先级重分类

### P0：核心方法消融，投稿前必须

| 实验 | 需要重训 | 已有 ckpt | 代码改动 |
|------|---------|----------|---------|
| D1: SAF only vs PSA×SAF（验证论文公式）| ❌ 不需要 | ✅ p2_440_22 | 改一行注释 |
| D2: PSA×SAF vs PSA only vs SAF only | ❌ 不需要 | ✅ p2_440_22 | 改返回值 |
| A: 纯空间 vs 空间+通道注意力 | ✅ 需要 | Block2: ✅, Block: ✅ 调整前/VIT | 改 blocks 初始化 |
| B: cls token 是否参与通道注意力 | ✅ 需要 | 对照组: ✅ | 改 Block2.forward() |

### P1：低成本推理或评价实验，1天内完成

| 实验 | 需要重训 |
|------|---------|
| L: circle mask on/off | ❌ |
| M: 不同 top_ratio | ❌ |
| I: Linear vs Conv2d head（已有 ckpt）| ❌ |

### P2：有时间再做

| 实验 |
|------|
| C: Attention_chan vs Attention_chan2 |
| F: 正弦位置编码（需先修 bug）|
| J: 灰度 vs RGB |
| K: weighted CE vs plain CE |

### 不建议运行

| 实验 | 原因 |
|------|------|
| E: CNN+ViT hybrid | 代码不完整，变量混杂 |
| G: 标准 ViT vs 定制参数 | 5 变量同时变化 |
| H: Sigmoid vs raw logits | 训练策略细节 |
| N: CAM vs Grad-CAM | 仅适用于 ResNet，不相关 |
