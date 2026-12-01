# PPCAM_CODE_STRUCTURE.md

## 版本信息

- 文档版本：v2.0
- 更新日期：2026-07-16
- 用途：供 Claude、Codex 和人工复核 PPCAM 代码结构、论文映射与实验边界
- 适用项目：`D:\Study\classification`
- 当前 Git 工作分支：`ppcam-experiment-expansion`

> 本文档以实际代码核实结果为准。凡与旧注释、旧文件名或论文表述冲突之处，必须继续追溯，不得依靠猜测补齐。

---

## 1. 当前已确认的核心事实

### 1.1 PPCAM 主代码位置

当前候选 PPCAM 主实现位于：

```text
VIT/models/Deit.py
```

当前候选训练入口位于：

```text
VIT/1225最新的train.py
```

模型工厂和主要类包括：

```text
deit_p2_base_patch16_224
p2
p2Former
Block2
Attention
Attention_chan2
```

当前训练配置候选为：

```text
img_size=440
patch_size=22
in_chans=1
embed_dim=512
depth=8
num_heads=8
```

以上配置仍须由 Codex 按真实调用链再次确认，不能只根据函数名称判断。

---

## 2. 已核实的模型调用关系

当前候选调用链：

```text
VIT/1225最新的train.py
  → deit_p2_base_patch16_224(...)
  → p2(...)
  → p2Former(...)
  → Block2 × depth
  → Attention（空间注意力）
  → Attention_chan2（通道注意力）
```

`Block2` 的已确认特征：

1. 先执行空间注意力；
2. 将 `cls token` 与 `patch token` 分离；
3. 仅对 `patch token` 执行通道注意力；
4. 训练阶段仅返回 token 特征；
5. 推理阶段额外计算并返回 PSAM 的 `new_weight`。

---

## 3. Block 与 Block2 的真实区别

### 3.1 `VIT/models/Deit.py` 中的 Block 不是纯空间注意力

`Block` 同样包含：

- 空间注意力 `Attention`
- 通道注意力 `Attention_chan`

因此不能把：

```text
Block vs Block2
```

直接解释为：

```text
纯空间注意力 vs 空间+通道注意力
```

### 3.2 Block 与 Block2 同时改变三个变量

| 项目 | Block | Block2 |
|---|---|---|
| 通道注意力实现 | `Attention_chan` | `Attention_chan2` |
| cls token 是否参与通道注意力 | 参与 | 不参与 |
| 推理 attention 返回值 | 原始空间 attention | PSAM `new_weight` |

因此，直接比较二者不是严格单变量消融。

### 3.3 真正的纯空间注意力候选

真正的纯空间注意力 `Block` 位于：

```text
VIT/models/VIT.py
```

后续若做“纯空间 vs 空间+通道”实验，必须在统一训练入口和统一分类头下构造干净变体，不能直接把旧 checkpoint 当作正式公平消融，除非所有训练条件已经核实一致。

---

## 4. PSAM 的真实执行阶段

### 4.1 训练阶段

当前 `Block2` 在训练阶段：

```text
只返回 token 特征
不计算或不使用 PSAM 的 q @ weights2 推理分支
PSAM 不参与分类损失和反向传播
```

因此 PSAM 是定位推理机制，不是独立训练分支。

### 4.2 推理阶段

当前 `Block2` 在推理阶段生成：

```text
new_weight
```

该结果可作为 PSA map 的来源。

### 4.3 实验含义

“开启 PSAM”和“关闭 PSAM”原则上应优先使用同一个训练 checkpoint，通过推理 attention 来源进行严格单变量比较，而不是默认分别重新训练两个模型。

---

## 5. SAF、PSA 与 PPCAM 的当前代码状态

### 5.1 SAF map

当前 `p2.forward()` 中的 `feature_map` 来自 patch 特征经过卷积分类头后的语义特征图，可视为 SAF map。

### 5.2 PSA map

当前 `p2.forward()` 会根据各层 `Block2` 返回的 `new_weight` 汇总生成 `cam`，可视为 PSA map。

### 5.3 当前实际返回值

当前 `VIT/models/Deit.py` 的有效逻辑为：

```python
cams = feature_map
```

因此当前代码实际用于定位的是：

```text
SAF only
```

### 5.4 论文公式与当前代码不一致

论文方法描述为：

```text
PPCAM = PSA ⊙ SAF
```

但当前代码没有执行该乘法。

旧版注释代码中存在：

```python
cams = cam * feature_map
```

但旧版代码是否对应论文正式结果，必须通过 checkpoint、日志、评价脚本和指标追溯确认。

### 5.5 当前命名规则

在来源未确认前，不得把当前 `SAF only` 输出直接称为“完整 PPCAM”。

建议暂时使用：

```text
Current SAF-only implementation
PSA×SAF candidate implementation
Paper-defined PPCAM
```

---

## 6. 已发现的 checkpoint 与结果风险

### 6.1 当前候选 checkpoint

```text
VIT/result/p2_440_22/model_best.pth
```

用途暂定为：

```text
当前 Spatial+Channel 主干候选 checkpoint
```

不能直接称为论文最终 PPCAM checkpoint。

### 6.2 分类准确率冲突

当前对应日志候选显示最佳验证准确率约：

```text
78.36%
```

论文报告：

```text
87.36%
```

因此可能存在：

- checkpoint 版本不一致；
- 数据划分不一致；
- 评价口径不一致；
- 训练配置不一致；
- 论文数字来源记录缺失。

### 6.3 旧权重只能作为候选证据

下列旧权重可以用于追溯，但在配置完全核实前不能直接作为正式公平消融：

```text
VIT/result/调整前/VIT/model_best.pth
VIT/result/调整前/p2/model_best.pth
TS-CAM/.../deit_tscam_base_patch16_224_没有psam/
TS-CAM/.../deit_tscam_base_patch16_224_p2/
```

---

## 7. 定位评价流程风险

必须重点核实：

1. `VIT/eval_loc.py` 是否写死加载 CATR；
2. 实际使用的模型 import；
3. 输入预处理是否与训练一致；
4. attention map 是否做 min-max 归一化；
5. 使用 absolute threshold 还是 top_ratio；
6. circle mask 是否开启；
7. 连通域与最小面积过滤；
8. 多预测框和多真实框是否一对一匹配；
9. IoU 阈值；
10. TP、FP、FN 是框级还是图像级；
11. Precision、Recall、F1 的实现；
12. 论文旧结果对应哪一份评价脚本。

任何一个评价环节变化都可能导致定位指标明显变化。

---

## 8. Baseline 目录

当前已知 baseline：

```text
TS-CAM/
CATR/
BackgroundCAM/
```

另有根目录下的 ResNet/CAM 相关训练与评价脚本。

现有 baseline 必须在统一评价协议下重新核实。不得直接拼接不同脚本输出的指标作为公平对比。

---

## 9. 数据目录候选

已知数据目录候选：

```text
data/Aurora-tscam调整后/train
data/Aurora-tscam调整后/val
data/Aurora/loc_test
data/Aurora/box.txt
```

必须检查：

- 样本数量；
- 正负类别数量；
- 文件名重复；
- 文件哈希重复；
- 空文件或损坏图像；
- 连续时间相邻帧跨 train、val、loc_test；
- `box.txt` 与图片一一对应关系；
- 标注坐标格式。

当前阶段不得重新划分数据。

---

## 10. 已核实的注释实验结论

### 10.1 值得优先考虑

- SAF only vs PSA×SAF：不重训，优先用于论文—代码一致性诊断；
- 纯空间 vs 空间+通道：需要干净变体和统一重训；
- cls token 参与 vs 不参与通道注意力：需要重训，属于核心设计消融；
- PSA、SAF、原始空间 attention×SAF、PSA×SAF：同 checkpoint 推理消融。

### 10.2 暂不优先

- Attention_chan vs Attention_chan2：可放补充材料；
- 正弦位置编码：现有实现存在 grid 硬编码风险；
- 灰度 vs RGB：训练策略/输入选择，不是核心方法创新；
- weighted CE vs plain CE：训练策略；
- Linear vs Conv2d head：需核实是否真为单变量；
- circle mask、top_ratio：后处理与敏感性分析。

### 10.3 不建议作为正式核心消融

- CNN+ViT：代码不完整且变量混杂；
- 标准 ViT vs 极光定制参数：同时改变多个变量；
- Sigmoid vs raw logits：训练配置，不属于 PPCAM 核心创新；
- CAM vs Grad-CAM：主要适用于外部 ResNet baseline。

---

## 11. Codex 工作边界

Codex 在未得到用户明确确认前不得：

- 启动正式训练；
- 启动完整推理；
- 下载新 baseline；
- 修改核心网络；
- 取消注释并直接运行；
- 覆盖 checkpoint、日志或旧结果；
- 修改数据划分；
- 执行 `git reset --hard`、`git clean`、危险 checkout/restore；
- 自动进入下一组实验。

Codex 可以：

- 只读审计；
- 生成报告；
- 设计独立实验适配层；
- 生成拟运行命令；
- 统计只读信息；
- 准备实验说明文件。

---

## 12. 结论标记规范

所有报告中的结论必须标记为以下四类之一：

```text
[代码确认]
[文件名或注释推测]
[需要人工确认]
[风险]
```

不得把文件名、注释内容或旧论文表格当作已经由代码证实的事实。

---

## 13. 当前推荐流程

```text
阶段0：恢复论文结果来源与统一评价协议
  → P0-1 SAF only vs PSA×SAF 诊断
  → P0-2 checkpoint与旧结果追溯
  → P0-3 统一定位评价入口

阶段1：主干结构消融
  → 纯空间
  → 空间+通道
  → cls token参与/不参与

阶段2：定位图消融
  → SAF
  → 原始空间 attention×SAF
  → PSA
  → PSA×SAF
  → Add（可选）

阶段3：阈值与circle mask

阶段4：统一重评baseline并选择新增baseline

阶段5：复杂度、定性结果和失败案例
```
