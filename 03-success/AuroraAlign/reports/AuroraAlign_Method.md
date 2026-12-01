# AuroraAlign — Method

**AuroraAlign: Data-Efficient Local Vision-Language Alignment for Auroral Vortex Localization in All-Sky Images**

## 1. 问题设定

输入：一张 440×440 的全天空 ASI 灰度图（圆形视场，视场外为黑）。
输出：(i) 涡旋目标框；(ii) 区域置信分数；(iii) 与区域内最匹配的形态文本；(iv) 图像级“有无涡旋”判定。
约束：冻结 Qwen3-VL-Embedding-2B，仅训练轻量适配器与一个微型框回归头；不引入新数据；测试时不得使用真实框。

## 2. 架构

```
冻结编码器            f_I(P_i) = z_i ∈ R^2048 ,   f_T(T_j) = t_j ∈ R^2048
图像适配器            ẑ_i = L2( z_i + γ_I · W2 σ(W1 z_i) )        W1: 2048→256, W2: 256→2048
文本适配器（可选）    t̂_j = L2( t_j + γ_T · V2 σ(V1 t_j) )
类别分数              s⁺(ẑ) = logsumexp_j ⟨ẑ, t̂_j⟩/τ ,  j ∈ 正类文本库
                      s⁻(ẑ) = logsumexp_j ⟨ẑ, t̂_j⟩/τ ,  j ∈ 负类文本库
区域分数              S(ẑ) = s⁺(ẑ) − s⁻(ẑ)
图像分数              S_img = mean( top-3 S )
框精化（Phase 5）     Δb = h( ẑ_i , t̂_match , S , b_i )        h: 2 层 MLP, 128 隐藏
```
`logsumexp` 而非单一原型：一个涡旋可以同时匹配 “spiral winding” 与 “localized curl”，把所有非对应文本当作硬负例在这类形态上并不成立。

## 3. 损失

```
L_align = CE( [s⁻, s⁺] ; y )                            加权：可靠困难负样本 ×2
L_hard  = mean max(0, m − s(P⁺,T⁺) + s(P⁻,T⁺))          m = 0.1
L_pres  = mean || ẑ − z ||²                             表示保持（可选）
L_cons  = mean || p(view) − p(view′) ||²                形态保持视图一致性
L_box   = SmoothL1(Δb, Δb*) + GIoU(b + Δb, b*)          仅正候选（IoU ≥ 0.3）
L = L_align + λ_h L_hard + λ_p L_pres + λ_c L_cons
```
## 4. 可训练参数量（实测）

| 配置 | 可训练参数 |
|---|---|
| P2_frozen | 0 |
| P2_visual | 2048 |
| P2_image | 1051394 |
| P2_dual | 2102787 |
| P2_dual_preserve | 2102787 |
| P2_text | 1051394 |

对照：冻结 Qwen 主干 ≈ 2 B 参数，**完全不更新**；适配器 1.05–2.10 M（0.05%–0.1%）；框回归头 ≈ 0.30 M。

## 5. 训练协议

- 优化器 AdamW，lr 1e-3（文本端 5e-4），weight decay 5e-4，梯度裁剪 1.0；
- 每个 batch 采样 24 个日期组（同事件区域同批，避免同图泄漏）；
- 120 epoch 上限，按**内层验证事件**的 R@5(IoU0.3) 早停；
- 3 个随机种子；5 折外层事件级 CV；阈值只用内层验证选。

## 6. 表示诊断（冻结嵌入）

| 正区域 | 负区域 | 正-正余弦 | 负-负余弦 | 正-负余弦 | 有效秩 |
|---|---|---|---|---|---|
| 150.0 | 204.0 | 0.8147 | 0.7408 | 0.699 | 204.84 |

## 7. 复现

```powershell
$env:PYTHONPATH = 'D:\success\AuroraAlign\src;D:\success\GeoAurora-VL-v2\src'
& D:\success\.venv\Scripts\python.exe experiments\run_all.py
& D:\success\.venv\Scripts\python.exe -m pytest tests -q
```