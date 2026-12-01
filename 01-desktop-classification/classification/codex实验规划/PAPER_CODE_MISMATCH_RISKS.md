# PAPER_CODE_MISMATCH_RISKS.md
## PPCAM 论文与代码一致性问题

**核实日期**: 2026-07-16
**核实文件**: `VIT/models/Deit.py`, `TS-CAM/lib/models/deit.py`, `VIT/1225最新的train.py`

---

## 🚨 风险 #1（高）：论文公式 PPCAM = PSA × SAF 与当前代码不一致

### 论文声称

> Eq. (2): The final PPCAM is obtained by element-wise multiplication between the SAF map and the PSA map.

### 当前代码（VIT/models/Deit.py:498-527）

```python
def forward(self, x, return_cam=False):
    ...
    cam = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)  # PSA map
    # cams = cam * feature_map   ← 第521行：PSA×SAF 被注释
    cams = feature_map           ← 第522行：SAF only（当前生效）
    return x_logits, nn.ReLU()(cams)
```

**结论**: 当前代码返回 SAF map only，NOT PSA × SAF。

### 但旧版代码中存在正确的实现

`TS-CAM/lib/models/deit.py` 第1-542行（全注释的 "p2模型 小论文代码"）中：
```python
# line 534-535 (注释块内):
cam = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
cams = cam * feature_map  # ← PSA × SAF 正确实现
return x_logits, nn.ReLU()(cams)
```

### 影响分析

| 如果论文数据来自… | 结论 |
|------------------|------|
| 旧版 TS-CAM 代码 (PSA×SAF) | 数据有效，但当前 VIT 代码与论文不一致 |
| 当前 VIT 代码 (SAF only) | 代码一致，但论文公式 Eq.(2) 描述错误 |

> ⚠️ **关键**: Table I 中的 P=76.03, R=83.46, F1=79.51 必须重新验证是用哪个代码版本生成的。
> 验证方法：用 `VIT/result/p2_440_22/model_best.pth` 分别以 SAF only 和 PSA×SAF 模式跑推理，
> 对比哪个输出与论文数字一致。

---

## 🚨 风险 #2（中）：Block vs Block2 的 "纯空间注意力" 注释有误导

### 代码注释

```python
# Deit.py:387-392
# ##只有空间注意力
# self.blocks = nn.ModuleList([
#     Block(
#         dim=embed_dim, ...
#     for i in range(depth)])
```

### 实际情况

`Block` (Deit.py:224-268) **不是纯空间注意力**。它在 `__init__` 中实例化了 `self.attn_chan = Attention_chan(...)` 并在 `forward` 中调用了它。Block 同样是空间+通道注意力。

真正的"纯空间注意力"在 `VIT/models/VIT.py:132-150` 的 `Block` 类中。

---

## 🚨 风险 #3（中）：当前 checkpoint 训练时分类精度低

### 训练日志证据

`VIT/result/p2_440_22/trainlog.txt`:
```
Epoch 001: val acc=56.26%
Epoch 100: val acc=78.17%  (best=78.36%)
```

但论文报告 `Acc=87.36%`。差距约 9 个百分点。

### 可能原因

1. 当前 checkpoint 可能不是论文数据所用的版本
2. 论文的 87.36% 可能是训练集上的 accuracy 而非验证集
3. 论文可能使用了不同的模型配置或训练策略

> ⚠️ 建议: 确认论文 Table I 的 Acc=87.36 来自哪个 checkpoint。

---

## 🚨 风险 #4（低）：TS-CAM 的两个 deit.py 版本定义不一致

| 文件 | Block2 eval 返回值 | TSCAM CAM 计算 | 状态 |
|------|-------------------|---------------|------|
| `VIT/models/Deit.py` | new_weight (PSAM) | SAF only | 当前使用 |
| `TS-CAM/lib/models/deit.py` (1-542行) | new_weight (PSAM) | PSA×SAF | 全注释 |
| `TS-CAM/lib/models/deit.py` (543-1088行) | weights (空间, 无PSAM) | cam×feature (但cam是空间attn) | 当前使用 |

三个版本存在三种不同的 CAM 计算逻辑。论文数据来自哪个版本需要逐版本验证。

---

## 风险 #5（低）："没有psam" checkpoint 的实际含义

`TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_没有psam/` 使用的是 TS-CAM 版 Block2（第757-803行），该 Block2 在推理时返回**空间注意力 weights** 而非 PSAM new_weight。

这意味着 "没有psam" 实验 = 移除 PSAM 的 q@weights2 机制，但仍保留交替空间+通道注意力结构。

论文 Table II 的 "PSAM ×" vs "PSAM √" 对应关系：
- PSAM ×: `没有psam` checkpoint — 空间+通道注意力仍存在，但无 q@weights2
- PSAM √: `p2` checkpoint — 空间+通道注意力 + q@weights2 (但从 Block2 返回 new_weight)

> 注意: 如果 "没有psam" 的 Block2 也返回了 `weights`（空间注意力），而 p2 返回 `new_weight`（PSAM），且两者最终在 TSCAM.forward() 中都通过 `cam * feature_map` 计算... 那将 mixing 两个变量。
> 但在 VIT/Deit.py 中，p2.forward() 当前用的是 `cams = feature_map`，完全绕过了 attn_weights。

---

## 建议行动

1. 用 `VIT/result/p2_440_22/model_best.pth` 分别跑 PSA×SAF 和 SAF only 推理，确认论文数据与哪个一致
2. 统一代码库：删除 TS-CAM 中的旧 PPCAM 代码或迁移到 VIT 目录
3. 确保最终提交的代码与论文公式一致
4. 确认 Acc=87.36 的数据来源
