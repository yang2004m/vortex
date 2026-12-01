# GeoAurora-VL：几何约束的全天空极光涡旋跨模态定位方法

版本 v1.0（2026-11-13）。本文件描述**实际实现**的方法、数学定义、模块与超参数；
所有数值结果见 `Fusion_Experiment_Report.md`、`Proposal_Refinement_Report.md`、
`Ablation_Study.md`、`Research_Conclusions.md`。

---

## 1. 问题设定

给定一张 ASI 全天空灰度图像 $I\in\mathbb{R}^{H\times W}$（本数据 $440\times440$）与一组极光形态文本
$\{t_j\}$，输出若干个涡旋候选区域 $B_k$、每区域的置信分数、匹配文本与支撑几何特征。

约束：
- 推理阶段**不使用**任何真实框；
- 阈值与超参数**只在验证集**选择；
- 文本库固定、模型冻结（本阶段不做微调）。

---

## 2. 总体结构

```
ASI image ──► FOV mask ──► 预处理 P0–P3
   │                             │
   │                             ├──► 结构提取（Frangi / top-hat）──► 骨架 ──► 路径
   │                             │                                   │
   │                             │                                   ├─ 曲率 κ(s)、转角 Δθ
   │                             │                                   ├─ 局部卷绕 W(c), 角度覆盖率
   │                             │                                   └─ 拓扑（端点/分叉/连通性）
   │                             ▼
   │                       Geometry scorer  S_geo(P) = f_geo(g(P))
   │
   └──► crop P ──► Qwen3-VL-Embedding（冻结）──► S_sem(P) = cos(E(P), c_V) − cos(E(P), c_N)
                                              │
                     S_fusion = α·Ẑ_sem + (1−α)·Ẑ_geo  或  (1−λq_g)Ẑ_sem + λq_g·Ẑ_geo
                                              │
                                   NMS(IoU 0.3) + Top-K ──► GABR 边界修正 ──► 输出框
```

---

## 3. 预处理（P0–P4）

对每个候选裁剪（或整图），按 `config/geometry.yaml` 生成：

| 变体 | 定义 | 关键参数 |
|---|---|---|
| P0_raw | 分位数稳健归一化 | p1–p99 |
| P1_clahe | CLAHE 后归一化 | clipLimit=2.0, tile=8×8 |
| P2_bgsuppress | 减去大尺度高斯背景后归一化 | σ=12 px |
| P3_denoise | 中值滤波后归一化 | k=3 |
| P4_fov | 归一化 × 圆形视场掩码 | 阈值 = p99 的 2% |

主配置为 **P2_bgsuppress**；P0/P1/P3 用于稳定性与预处理消融。所有变体都乘以视场掩码，
视场掩码由 `binary_closing + 连通域 + 填洞` 得到（阈值可复现，见 `src/common.py::circular_fov_mask`）。

> 没有相机定标文件，因此**不做**任何物理坐标/投影校正；本文件不声称完成真实几何定标。

---

## 4. 极光弧结构提取（AGSE-A）

### 4.1 线状结构响应

- **路线 A（Hessian）**：Frangi 血管性响应
  $v=\max_{\sigma\in\{1.5,3\}}\mathcal{V}_\sigma(I)$，`black_ridges=False`；
- **路线 B（形态学）**：多尺度 top-hat
  $v=\max_{\sigma}\big(I-\text{open}_{\text{disk}(4\sigma)}(I)\big)$；
- 备用：Sato 响应（实现于 `skeleton_extractor.line_response`）。

两条路线独立，其骨架一致率进入可靠性评分（见 §6）。

### 4.2 二值化与骨架

阈值取有效视场内响应的第 92 百分位（`threshold_mode=percentile`），
再做 `binary_closing(disk(2))`、去除面积 < 25 px 的连通域，`skimage.morphology.skeletonize` 细化，
最后按路径长度剪除短于 12 px 的毛刺（`prune_length=12`）。

### 4.3 骨架图与路径

8-邻接像素图 $G=(V,E)$，节点度 $d(v)$：
端点 $d=1$、分叉点 $d\ge3$；从端点/分叉出发沿度为 2 的链追踪得到有序路径
$\Gamma_m=\{(y_i,x_i)\}_{i=1}^{n_m}$。

**尺度归一化**：所有候选裁剪先补成正方形再重采样到 $96\times96$ 工作分辨率，
曲率与长度同时以工作尺寸归一化，从而不同尺度候选之间可比。

---

## 5. 几何描述符

### 5.1 曲率

对按弧长重采样的路径 $\Gamma(s)=(x(s),y(s))$，用高斯平滑（σ=1,2,3 px）后做有限差分：

$$\kappa(s)=\frac{x'y''-y'x''}{\left(x'^2+y'^2\right)^{3/2}}$$

输出（每平滑尺度分别统计，取路径长度加权）：平均/最大/标准差 $|\kappa|$、
相对高曲率比例、**绝对高曲率比例** $\frac{1}{n}\#\{|\kappa|\cdot S>0.8\}$（$S$ 为裁剪尺寸，
即局部曲率半径小于约 1.25 倍裁剪宽度的点占比）、曲率熵
$-\sum w_i\log w_i/\log n$（$w_i=|\kappa_i|/\sum|\kappa|$，衡量高曲率是集中还是分散）、
以及跨平滑尺度的稳定性 $\mathrm{CV}(\overline{|\kappa|}_\sigma)$。

### 5.2 累积转角

切线方向 $\theta_i=\operatorname{atan2}(\Delta y_i,\Delta x_i)$，相邻增量
$\Delta\theta_i=\operatorname{wrap}(\theta_{i+1}-\theta_i)$，输出：

- 总绝对转角 $\sum_i|\Delta\theta_i|$（弯曲总量）
- 净转角 $\left|\sum_i\Delta\theta_i\right|$（方向抵消后的残余弯曲）
- 单位长度转角 $\sum_i|\Delta\theta_i|/n$（紧不紧）
- 转角集中度（最大 20% 步长贡献的份额）
- 转角符号一致性 $|\overline{\operatorname{sign}(\Delta\theta_i)}|$

> 明确区分 $\sum|\Delta\theta_i|$ 与 $|\sum\Delta\theta_i|$：前者是“绕了多少”，后者是“净转了多久”。

### 5.3 局部卷绕

对候选中心 $c$ 与路径 $\Gamma$：

$$\phi_i(c)=\operatorname{atan2}(y_i-c_y,\,x_i-c_x),\qquad
\tilde\phi_i=\operatorname{unwrap}(\phi_i),\qquad
W(c)=\frac{\tilde\phi_n-\tilde\phi_1}{2\pi}$$

同时计算**角度覆盖率**

$$\mathrm{cov}(c)=\frac{1}{24}\#\{\text{被占据的角度扇区}\}$$

这是把“曲线绕过某点”与“曲线经过某点附近”区分开的关键量：单条弧从凹侧看的 $|W|$ 也能到 0.5，
但角度覆盖率只有约 0.5；真正绕过的结构覆盖率接近 1。

中心搜索在候选框内部 5×5 网格上进行（不使用真实框），只在**中心到骨架中位距离 ≥ 0.12×裁剪尺寸**
的位置评估（避免中心落在曲线上导致的角度奇点）。最终取 $|W|$ 最大的一对 $(\text{path},c)$，
并输出 $|W|$、覆盖率、覆盖率加权卷绕 $\mathrm{cov}^2|W|$、半径-角度 Spearman 相关
（螺旋臂的半径应随累积角单调变化）、卷绕臂长度比、卷绕中心稳定性等。

### 5.4 拓扑与连通性

路径数、端点数、分叉点数、主路径长度、主路径/总长度比、分支长度变异系数、
骨架密度、掩码密度、结构伸长率、外接框填充率、**交叉弧候选数**
（分叉点处有 ≥4 条路径端点相邻，用于区分“单条弧卷绕”与“多条弧交叉的视觉假螺旋”）。

### 5.5 几何可靠性 $q_g$

$$q_g=\prod_{k}\phi_k\in[0,1]$$

| 因子 | 定义 |
|---|---|
| coverage | 结构覆盖率落在 [1%,35%] 内为 1，越界线性衰减 |
| snr | $(\overline{v}_{\text{mask}}/\overline{v}_{\text{out}}-1)/(1.5-1)$ 截断 |
| continuity | 主路径长度/骨架总长度，除以 0.25 截断 |
| stab_len, stab_kappa | 两个预处理变体 × 两个阈值下，骨架长度与 $\overline{|\kappa|}$ 的 $1/(1+3\mathrm{CV})$ |
| edge | 骨架像素落在裁剪边界 3 px 内的比例，$1-\text{frac}$ |
| route | Frangi 与 top-hat 骨架的 2 px 一致率，$(a-0.2)/0.6$ 截断 |

无法计算的因子记为 0 并写入 `q_g_reason`，**不使用常数伪装置信度**。

---

## 6. 语义分支（冻结）

沿用上一阶段的 Qwen3-VL-Embedding-2B（官方推理脚本，float16，`max_pixels=1843200`，
指令 `Represent the user's input.`）。图像向量 $E(P)$ 与文本向量 L2 归一化后：

$$S_{\text{sem}}(P)=\cos\big(E(P),c_V\big)-\cos\big(E(P),c_N\big),\qquad
c_V=\operatorname{Normalize}\Big(\tfrac{1}{|T_V|}\sum_{t\in T_V}E(t)\Big)$$

$c_N$ 同理。默认文本库为 `T1_balanced`（v0.1 形态文本，正负各 24 条）；消融中还比较
T0/T2/T3。语义分支与几何分支的分数都做**图内稳健标准化**

$$\hat S=\frac{S-\operatorname{median}_{\text{image}}(S)}{\mathrm{IQR}_{\text{image}}(S)}$$

这一变换在图内单调，因此不改变单分支的排序，只是让两个分支可以相加。

---

## 7. 融合（GSCR）

### 7.1 线性融合

$$S_{\text{fusion}}(P)=\alpha\hat S_{\text{sem}}(P)+(1-\alpha)\hat S_{\text{geo}}(P),\qquad
\alpha\in\{0,0.25,0.5,0.75,1\}$$

### 7.2 可靠性感知融合

$$S_{\text{fusion}}(P)=\big(1-\lambda q_g(P)\big)\hat S_{\text{sem}}(P)+\lambda q_g(P)\hat S_{\text{geo}}(P),
\qquad \lambda\in\{0,0.25,0.5,0.75,1\}$$

α 与 λ 均在**验证集**上按 Recall@5(IoU 0.3) 选择，测试集只评价一次。

### 7.3 几何打分器

在**训练集**候选窗口上训练 L2 逻辑回归（`C=0.5`, `class_weight=balanced`, 特征标准化），
标签规则：

| 标签 | 条件 |
|---|---|
| 正 | 与人工框 IoU ≥ 0.5 |
| 负 | 窗口来自**非涡旋整图**（图像级负标签） |
| 忽略 | 涡旋图像中 IoU < 0.5 的窗口 |

弱标签变体额外把涡旋图像中 IoU < 0.1 的窗口当作负样本，用于检验“是否需要图内负样本”。

> **泄漏审计**：融合代码最初把标签列（`y_strict`, `is_positive`, `iou_gt`…）误纳入特征矩阵，
> 造成 AUC=1.0 的假象。审计复算发现后改为**白名单特征 + 断言**，修正后几何分支的图内排序
> AUC 从 1.000 降至 0.956。所有报告中的数字均为修正后结果。

---

## 8. 几何引导候选生成（GGPG）

1. 整图 P2 预处理 + FOV 掩码；
2. Frangi 骨架（全分辨率）；
3. 12×12 网格上的卷绕响应 $W_{\max}(c)$（向量化计算）；
4. 响应局部极大 + 最小间距 NMS → 卷绕中心；
5. 以中心为圆心、半径 $r=\mathrm{clip}(0.16\min(H,W),30,0.28\min(H,W))$ 收集骨架点，
   加上中心周围的核区，得到外接框；
6. 两个扩展系数（1.0、1.35）；
7. 按 score $=W\cdot \mathrm{cov}\cdot \mathrm{SNR}$ 排序并做 IoU>0.6 去重，最多 120 个/图。

实测：61.5 个/图、0.30 s/图、共 12,907 个候选。

---

## 9. 几何边界修正（GABR）

对候选框 $B$：

1. 取 $1.3\times$ 上下文裁剪并提取骨架；
2. 保留落在 $B$ 内的骨架点；
3. 结构外接框 + 5% 核边距；
4. 候选族：原框、结构框 × {0.8, 0.9, 1.0, 1.1, 1.25}；
5. 打分

$$s(B')=2\cdot\text{contain}(B')-1.5\cdot\text{border}(B')-0.5\left|\log\frac{|B'|}{|B|}\right|-0.01\cdot\|\Delta\text{center}\|$$

其中 $\text{contain}$ 为框内保留的结构点比例，$\text{border}$ 为落在框边界 2 px 内的结构点比例；
6. 迁移距离超过 12 px 的候选被拒绝（防止灾难性漂移）。

全程不使用真实框；该判据优化的是“结构完整性”，不是“与人工框的 IoU”。

---

## 10. 评价协议

- **固定候选比较（A 部分）**：所有方法使用同一候选窗口集合，只比较打分与排序；
- **端到端比较（B 部分）**：各方法使用自己的候选生成与修正，比较完整系统；
- 指标：Recall@1/3/5 @ IoU 0.3/0.5/0.75、Pointing@1、mean/median best IoU@5、
  图内排序 AUC、Proposal Oracle IoU、Proposal Recall@K（随机预算）、候选数、耗时；
- 实例级 AP 与 mAP **不计算**：标注不完整（`annotation_complete` 未知、每图单框），
  `instance_ap()` 在 `annotation_complete=False` 时返回 NaN 并给出原因；
- 统计：按观测日期组做事件级 bootstrap；配对比较用 McNemar / 配对 bootstrap。

---

## 11. 复现

```powershell
$env:PYTHONPATH = "D:\success\GeoAurora-VL\src"
& D:\success\.venv\Scripts\python.exe run_all.py          # 全部阶段（可断点续跑）
& D:\success\.venv\Scripts\python.exe -m pytest tests -q  # 评价代码单元测试
```

依赖见 `Reproducible_Code/requirements.txt`；配置见 `config/*.yaml`；
每次运行的日志在 `reports/<stage>.log`。
