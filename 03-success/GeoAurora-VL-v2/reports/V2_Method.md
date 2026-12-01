# GeoAurora-VL v2 — 方法说明：几何正则化的局部跨模态对齐

版本 v2.0（2026-11-13）。本文档描述**实际实现**的架构、损失与推理协议；
所有数值见 `V2_Comparison.md`、`V2_Reliability.md`、`V2_Ablation.md` 与 `V2_Adapter_Training.md`。

---

## 1. 目标与设定

**数据高效**：只有 150 个人工确认框、204 张非涡旋整图；冻结 Qwen3-VL-Embedding-2B，
不训练主干，不采集新数据。

**任务**：在完整 440×440 ASI 图像中输出涡旋框，并判断图像中是否存在涡旋。
**核心假设**：专业形态文本与局部图像区域之间的对齐关系，可以用极少量参数在嵌入空间里"局部修正"，
从而在不重训主干的前提下提升区域级图文匹配与自由定位。

**与 v1 的区别**：v1 是"语义分数 + 几何分数"的手工融合，几何与语义各自独立；
v2 学习一个**共享的跨模态向量空间**，几何只作为**训练期的正则项**（不是推理期的加项），
因此推理完全由适配后的图文匹配驱动，不使用位置、亮度或结构密度作为检测依据。

---

## 2. 训练数据（Phase 2）

| 角色 | 来源 | 数量 | 标签 |
|---|---|---|---|
| positive | 人工框 × 4 档上下文（1.0/1.25/1.5/2.0） | 600 | 涡旋 |
| negative | 204 张非涡旋整图的随机裁剪 | 204 | 非涡旋（可靠） |
| ignore | 150 张涡旋图像的随机裁剪 | 150 | **不参与训练** |

- 困难负样本（Phase 4）：在**可靠负样本**中按原始语义分数取前 50%（102 个），训练时权重 ×2；
- 未核验区域即使语义分数很高也**只记录**，不进入损失（`high_sim_unverified` 标记）；
- 划分：事件级（观测日期）60/20/20，同一图像的所有上下文共享同一 split；
- 几何监督：AGSE 的卷绕连贯度 `winding_M2 = coverage²·|W|`，仅当 `q_g ≥ 0.20` 时参与损失。

---

## 3. 模型结构（Phase 3）

冻结编码器给出 $z\in\mathbb{R}^{2048}$（图像区域）与 $t\in\mathbb{R}^{2048}$（形态文本），均 L2 归一化。

**残差投影器**（图像端与文本端各一个，双端时）

$$
\tilde{x}=x+W_2\,\mathrm{GELU}\big(\mathrm{LN}(W_1x)\big),\qquad
x'=\frac{\tilde{x}}{\|\tilde{x}\|_2}
$$

其中 $W_1\in\mathbb{R}^{256\times2048}$、$W_2\in\mathbb{R}^{2048\times256}$，dropout 0.1。
单端可训练参数 1,051,393；双端 2,102,785；几何头额外 2,049。

**打分**（两种实现，消融 A1 比较）

$$
s^{+}(z)=\mathrm{logsumexp}_{j\in T_V}\frac{\langle z',t'_j\rangle}{\tau},\qquad
s^{-}(z)=\mathrm{logsumexp}_{j\in T_N}\frac{\langle z',t'_j\rangle}{\tau}
$$

或原型形式 $s^{+}=\langle z',\bar{t}'_V\rangle$、$s^{-}=\langle z',\bar{t}'_N\rangle$。
$\tau$ 可学习，限制在 $[e^{-6},e^{4}]$。

**区域分数** $S(z)=s^{+}(z)-s^{-}(z)$；推理时只用 $S$，不含任何几何/位置/亮度加项。

---

## 4. 损失函数（Phase 3–6）

**(a) 跨模态分类**

$$
\mathcal L_{\mathrm{cls}}=\frac{1}{\sum_i w_i}\sum_i w_i\,
\mathrm{CE}\Big(\big[s^{-}(z_i),\,s^{+}(z_i)\big],\,y_i\Big)
$$

$w_i=2$ 当且仅当样本是可靠困难负样本（Phase 4）。

**(b) 空间一致性**（Phase 5）

对同一区域的两个形态保持视图 $(v_a,v_b)$（水平翻转、±90° 旋转、gamma 1.25）：

$$
\mathcal L_{\mathrm{con}}=\tfrac12\Big[\big(1-\langle h_a,h_b\rangle\big)
+\mathrm{KL}\big(p_a\,\|\,p_b\big)\Big],\qquad
p=\mathrm{softmax}\big([s^{-},s^{+}]\big)
$$

视图经过同一投影器，但**不**改变文本端。变换选择保证卷绕形态不被破坏（无裁剪/遮挡/弹性形变）。

**(c) 几何正则**（Phase 6）

$$
\mathcal L_{\mathrm{geo}}=\frac{\sum_i q^i_g\,\big(\hat g_i-g_i\big)^2}{\sum_i q^i_g}
+\mathbb E_{(i,j)\in\mathcal P}\Big[\max\big(0,\;m-\mathrm{sign}(g_i-g_j)(s^{+}_i-s^{+}_j)\big)\Big]
$$

其中 $g=\text{winding\_M2}$（标准化）、$\hat g$ 为线性几何头输出、
$\mathcal P$ 为几何目标差异 $|g_i-g_j|\ge m$ 且两者 $q_g>0$ 的正样本对，$m=0.15$。

**总损失**

$$
\mathcal L=\mathcal L_{\mathrm{cls}}+\lambda_c\mathcal L_{\mathrm{con}}+\lambda_g\mathcal L_{\mathrm{geo}},
\quad \lambda_c=0.5,\ \lambda_g=0.3
$$

---

## 5. 训练设置

| 项目 | 值 |
|---|---|
| 优化器 | AdamW，图像/文本端 lr 1e-3 / 5e-4，weight decay 5e-4 |
| batch | 每步约 24 张图像的全部区域（同图区域同批） |
| epochs | 120（验证集选择） |
| 梯度裁剪 | 1.0 |
| 随机种子 | 0 / 1 / 2（Phase 9 报告均值、标准差与置信区间） |
| 训练耗时 | 6–21 s / 次（CPU，取决于配置），见 `V2_Adapter_Training.md` |
| 峰值内存 | Python 侧 < 200 MB；不加载 Qwen 主干（embedding 全部来自缓存） |

---

## 6. 自由定位（Phase 7）

1. 候选：冻结多尺度滑窗（64/110/176，50% 重叠，圆形视场掩码过滤纯黑区域），
   每图约 230 个；**测试阶段不使用真实框**；
2. 对每个候选计算 $S(z)$（适配后跨模态分数）；
3. 每图按分数排序 → NMS（IoU 0.3）→ Top-5；
4. 阈值：在**验证集**上按图像级 F1 选择，用于判断"该图是否存在涡旋"；
5. 局部框搜索（Phase 8 最后一行）：对每图 Top-3 候选做平移 ±6 px、缩放 0.9/1.0/1.1 的
   27 个变体，用**同一个跨模态分数**选择最优变体，再重新排序 + NMS；
6. 输出的每个框附带匹配文本 ID（取 $\arg\max_j \langle z',t'_j\rangle$，$j\in T_V$）。

**拒检**：在 41 张测试非涡旋图像上统计图像级 FPR（阈值来自验证集）。

---

## 7. 评价协议

- 指标：Recall@1 / Recall@5 @ IoU 0.3 / 0.5 / 0.75、Mean Best IoU@5、Pointing@1、图像级 FPR；
- **AP50 不计算**：`annotation_complete` 未知、每图单框，实例级 AP 不可信（沿用 v1 的规则，
  评价代码在 `annotation_complete=False` 时拒绝输出）；
- 所有方法共用同一候选集合与同一测试图像，因此差异只能来自打分；
- 事件级 5 折交叉验证：每折 test 一折、val 一折、train 三折，每图恰好被测试一次，
  3 个种子重复训练，报告跨折均值 ± 标准差与 bootstrap 95% CI。

---

## 8. 复现

```powershell
$env:PYTHONPATH = "D:\success\GeoAurora-VL-v2\src;D:\success\GeoAurora-VL\src"
& D:\success\.venv\Scripts\python.exe run_all.py            # 全部阶段（可断点续跑）
& D:\success\.venv\Scripts\python.exe -m pytest tests -q    # 8 个 v2 单测 + v1 评价测试
```

配置：`config/v2.yaml`；每次运行的日志：`reports/<stage>.log`。
