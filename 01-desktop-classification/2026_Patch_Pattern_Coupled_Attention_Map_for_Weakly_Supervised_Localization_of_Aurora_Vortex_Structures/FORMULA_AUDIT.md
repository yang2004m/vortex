# FORMULA AUDIT — PPCAM Word → LaTeX

审计日期：2026-07-13  
权威来源：

- `D:\Study\PPCAM_1.06.docx`
- `D:\Study\PPCAM_Supplementary Information (1).docx`

## 1. 审计边界

主论文含 57 个独立 WMF 数学对象，补充材料含 8 个，共 65 个。本轮没有对提取出的 WMF 做格式转换，也没有根据上下文补写公式；显示公式和关键行内符号均通过 WPS 直接查看原 Word 内嵌对象后转录。

“视觉核对”仅表示已在原 Word 页面中直接看清并与 LaTeX 逐项比较，不表示对公式的数学正确性作出推断。Word 原文自身存在的符号或维度矛盾均原样保留，并列为“需作者确认”。

## 2. 编号策略

Word 的显示公式编号为 (1)–(10)、(13)–(17)，不存在 (11) 和 (12)。`main.tex` 在公式 (10) 后、公式 (13) 前保留：

```latex
\setcounter{equation}{12}
```

全部显示公式继续使用普通 `equation` 环境自动编号，未使用手工 `\tag`。

## 3. 显示公式逐项审计

| 编号 | LaTeX label | Word 中确认的关键内容 | 语法/结构检查 | 状态 |
|---|---|---|---|---|
| (1) | `eq:saf_map` | `M_SAF = Conv_{3×3}(reshape([z_0,z_1,…,z_N]))`, `M_SAF∈R^{H'×W'×C}` | 下标、方括号、卷积核、输出维度和括号配对 | 视觉核对通过 |
| (2) | `eq:ppcam` | `M_PPCAM = M_SAF ⊙ M_PSA[:, :, unsqueeze]` | `\odot`、切片方括号和下标配对 | 视觉一致；`unsqueeze` 语义需作者确认 |
| (3) | `eq:class_activation` | `A_c = α_c · M_PPCAM^c` | 上下标、乘号和变量配对 | 视觉一致；正文 `δ_c` 与公式 `α_c` 不一致，需作者确认 |
| (4) | `eq:token_embeddings` | `Z^(l)=[z_0^(l),z_1^(l),…,z_N^(l)]∈R^{(1+N)×D}` | token 顺序、层号和维度配对 | 视觉核对通过 |
| (5) | `eq:spatial_attention` | `Z̃^(l)=MSA_spatial(LN(Z^(l)))` | 波浪号、LN、函数嵌套和层号配对 | 视觉核对通过 |
| (6) | `eq:split_tokens` | `Z̃^(l)=[z̃_0^(l),X^(l)]∈R^{(1+N)×D}` | 拼接、层号和维度配对 | 视觉核对通过 |
| (7) | `eq:channel_attention` | `X̃^(l)=MSA_channel(X^(l))` | 波浪号、下标和函数括号配对 | 视觉核对通过 |
| (8) | `eq:recombine` | `Y^(l)=[z̃_0^(l),X̃^(l)]∈R^{(1+N)×D}` | 拼接、波浪号和维度配对 | 视觉核对通过 |
| (9) | `eq:ffn` | `Z^(l+1)=FFN(Y^(l)+Z^(l))` | 层号、残差加法和括号配对 | 视觉核对通过 |
| (10) | `eq:pattern_selective_qk` | `Q_PS^(l)=Q_s^(l)A_c^(l)`, `K_PS^(l)=A_c^(l)(K_s^(l))^T` | 下标、转置和两个等式配对 | 视觉一致；正文称 element-wise multiplication，但公式写矩阵乘法，需作者确认 |
| (13) | `eq:psa_attention` | `A_PS^(l)=Softmax((Q_PS^(l)·(K_PS^(l))^T)/√d)` | Softmax、转置、分母、根号和括号配对 | 视觉一致；与前述维度不兼容，需作者确认 |
| (14) | `eq:aggregate_psa` | `M_PSA=Σ_{l=1}^L M_PSA^(l)` | 求和上下限和层号配对 | 视觉核对通过 |
| (15) | `eq:precision` | `P_Loc=TP/(TP+FP),` | 下标、分子、分母和末尾逗号配对 | 视觉核对通过 |
| (16) | `eq:recall` | `R_Loc=TP/(TP+FN),` | 下标、分子、分母和末尾逗号配对 | 视觉核对通过 |
| (17) | `eq:f1` | `F1=2P_LocR_Loc/(P_Loc+R_Loc),` | 邻接乘法、分母和末尾逗号配对 | 视觉核对通过 |

公式 (6) 后的 `X^(l)=[z̃_1^(l),…,z̃_N^(l)]∈R^{N×D}` 是 Word 中的行内数学对象，不另占显示公式编号。

## 4. 关键行内对象

本轮已直接确认并恢复以下容易影响公式含义的行内对象：

- 初始 token 集合：`Z={z_0,z_1,…,z_N}∈R^{(1+N)×D}`；
- class token：`z_0`；patch tokens：`z_1,…,z_N`；embedding dimension：`D`；
- 公式 (1) 后的类别数：`C`；
- class index：`c∈{1,…,C}`；
- 公式 (3) 前正文中的 activation weight：`δ_c`；
- `Q_s^(l),K_s^(l)∈R^{(1+N)×d}`；
- `A_c^(l)∈R^{d×d}`；
- 层级 PSA map：`M_PSA^(l)∈R^{H×W}`，这里的 `H`、`W`在 Word 中不带 prime；
- 固定阈值：`t=0.2`；
- 表头符号：`P_Loc`、`R_Loc`、`F1`；
- 补充材料：`M_PSA`、`M_SAF^1`、`M_SAF^2`、`M_PPCAM`；
- Table S1 行名：`M_PSA`、`M_SAF`、`PPCAM`。

Fig. S1 对应 PNG 论文插图，不是数学 WMF。

## 5. 源文中必须保留的矛盾

### 5.1 公式 (3) 的权重符号

公式前正文写 `δ_c`，公式 (3) 写 `α_c`。两者在 Word 中确实不同；LaTeX 忠实保留，未擅自统一。

### 5.2 公式 (10) 的运算描述

正文明确写 “element-wise multiplication”，但公式 (10) 使用普通矩阵乘法形式，没有 `⊙`。LaTeX 同时忠实保留正文和公式。

### 5.3 公式 (13) 的维度

Word 给出：

- `Q_s,K_s∈R^{(1+N)×d}`；
- `A_c∈R^{d×d}`；
- 因而 `Q_PS=Q_sA_c` 为 `(1+N)×d`；
- `K_PS=A_cK_s^T` 为 `d×(1+N)`。

公式 (13) 又写 `Q_PS(K_PS)^T`。按标准矩阵乘法，`(1+N)×d` 与 `(1+N)×d` 不能直接相乘。这是 Word 源公式本身的维度矛盾，未删除转置、未调整乘法顺序、未猜测修正。

## 6. 仍需作者人工确认

1. 公式 (2)：`M_PSA[:, :, unsqueeze]` 的切片/扩维语义是否为作者最终想表达的形式。
2. 公式 (3)：正文 `δ_c` 与公式 `α_c` 是否应统一。
3. 公式 (10)：正文的 “element-wise multiplication” 与公式中的矩阵乘法是否应统一。
4. 公式 (13)：是否需要修改 `K_PS` 的定义、转置方向或注意力乘法顺序以消除维度冲突。

除上述作者层面的语义/数学一致性问题外，15 个显示公式均已按 Word 可见内容逐式转录并通过 LaTeX 静态语法检查。
