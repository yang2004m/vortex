# CONVERSION REPORT — PPCAM Word → Elsevier LaTeX

审计修复日期：2026-07-13 至 2026-07-14  
网络使用：无  
处理方式：对现有转换结果做增量审计和局部修复，未删除后重新生成整篇论文

## 1. 权威来源与安全状态

本轮以用户最后指定的两个 Word 文件为准：

- `D:\Study\PPCAM_1.06.docx`
- `D:\Study\PPCAM_Supplementary Information (1).docx`

它们与 `D:\Study\Elsevier` 下的同名文件逐字节相同：

| 文件 | SHA-256 |
|---|---|
| `PPCAM_1.06.docx` | `EEE9CC4555F819E40C2F492DA96BB13BAE86798A0CC6DE6740E56A8D0AECAC16` |
| `PPCAM_Supplementary Information (1).docx` | `BDCF40096283B8AF4555C053ADC0F0BF70F5F5B86A438E065186D30AB2D7E3B6` |

两个 Word 原件和原始 `elsarticle` 文件夹均只读检查，未修改。正式修复前已保存可逐字节回滚的普通文件快照；未创建 ZIP。

## 2. 根文件与模板

| 项目 | 结果 |
|---|---|
| 文档类 | `\documentclass[preprint,12pt]{elsarticle}` |
| 主论文根文件 | `main.tex` |
| 补充材料根文件 | `supplementary.tex` |
| 参考文献机制 | BibTeX + `elsarticle-num.bst` |
| 数据库 | `references.bib` |

`main.tex` 和 `supplementary.tex` 各自仅含一组 `\documentclass`、`\begin{document}`、`\end{document}`，静态结构上均为独立根文件。

## 3. 内容统计与 Word 对照

| 项目 | 结果 |
|---|---:|
| 主论文一级章节 | 4 |
| 主论文二级章节 | 6 |
| 主论文显示公式 | 15 |
| 主论文图片 | 5 |
| 主论文表格 | 2 |
| BibTeX 条目 | 14 |
| 补充材料图片 | 1 |
| 补充材料表格 | 1 |
| 主论文 WMF 数学对象 | 57 |
| 补充材料 WMF 数学对象 | 8 |
| 被当作论文插图使用的 WMF | 0 |

已确认：

- 标题与 Word 完全一致；
- 作者顺序为 Qian Wang、Zhenpei Liu、Haonan Fang；
- 通讯作者、单位、邮箱、基金和致谢与 Word 一致；
- 摘要和四个关键词完整；
- 一级章节为 Introduction、Method、Experiments、Conclusion and Discussion；
- 六个二级章节与 Word 一致；
- 未对正文做润色或内容改写，仅恢复 Word 中可直接确认的数学对象、变量和表格方法名。

## 4. 本轮公式修复

现有转换中的公式不是单纯排版差异，而是曾按上下文重建，导致符号和结构偏离 Word。本轮通过 WPS 直接查看原 Word 内嵌数学对象，做了以下局部恢复：

- 初始 token 从 `[z_cls,Z_p]` 恢复为 `{z_0,z_1,…,z_N}∈R^{(1+N)×D}`；
- 公式 (1) 恢复 `M_SAF`、完整 token 输入及 `H'×W'×C` 输出维度；
- 公式 (2) 恢复 `M_PSA[:, :, unsqueeze]`；
- 公式 (3) 恢复 `A_c=α_c·M_PPCAM^c`，并保留正文中的 `δ_c`；
- 公式 (4)–(9) 恢复 `z_0`/`X`/`Y` 变量体系、LN、层号和矩阵维度；
- 公式 (10) 恢复 `Q_s`、`K_s`、`A_c`、转置和原乘法顺序；
- 公式 (13) 恢复 `A_PS`、Softmax、转置和 `√d`；
- 公式 (14) 恢复对 `M_PSA^(l)` 的层求和；
- 恢复行内 `M_PSA^(l)∈R^{H×W}` 和固定阈值 `t=0.2`；
- 公式 (17) 按 Word 使用邻接乘法，不额外插入 `×`。

编号严格保留为 (1)–(10)、(13)–(17)。公式 (10) 后、公式 (13) 前使用：

```latex
\setcounter{equation}{12}
```

没有虚构 (11)、(12)，没有为全部公式使用手工 `\tag`。

## 5. Word 源公式中的人工确认项

以下并非 LaTeX 转录错误，而是 Word 本身存在的语义或维度不一致；本轮忠实保留，未猜测修正：

1. 公式 (2) 的 `M_PSA[:, :, unsqueeze]`：字面形式已核对，具体扩维语义需作者确认。
2. 公式 (3)：正文写 activation weight `δ_c`，公式使用 `α_c`。
3. 公式 (10)：正文称 element-wise multiplication，公式实际写普通矩阵乘法。
4. 公式 (13)：按前述 `Q_s`、`K_s`、`A_c` 和公式 (10) 的维度推导，`Q_PS(K_PS)^T` 不能进行标准矩阵乘法。

完整逐式记录见 `FORMULA_AUDIT.md`。

## 6. 图片和交叉引用

主论文五幅图按 Word 顺序对应：

1. PPCAM overall framework；
2. Patch-Pattern Transformer；
3. PSAM architecture；
4. visual comparison；
5. PSAM ablation。

五个主图路径和一个补充图路径均存在，均为有效 PNG；caption、label 和正文 `\ref` 已静态检查。没有把公式 WMF 当作论文插图。

## 7. 表格

- Table I 的 CAM、B-CAM、TS-CAM、CATR、`PPCAM (Ours)` 五行方法名、数值和两位小数均与 Word 一致；
- Table II 的 `\times`、`\surd` 及两行数值与 Word 一致；
- Table S1 的 `M_PSA`、`M_SAF`、PPCAM 三行数值与 Word 一致；
- 数学表头 `P_Loc`、`R_Loc` 和 F1 均非空；
- 表格列数与每行单元格数静态匹配。

## 8. 补充材料

`supplementary.tex` 为独立根文件，并包含：

- Fig. S1；
- Table S1；
- `\renewcommand{\thefigure}{S\arabic{figure}}`；
- `\renewcommand{\thetable}{S\arabic{table}}`；
- Word 中的 `M_PSA`、`M_SAF^1`、`M_SAF^2`、`M_PPCAM`。

补充材料中原先误写成 `F_SAF^{non-vortex}`、`F_SAF^{vortex}` 的两个符号已恢复为 Word 的 `M_SAF^1`、`M_SAF^2`。

## 9. 引用与参考文献

`references.bib` 未修改，SHA-256 仍为：

`5301A979F2D19A17C361161037D3314DDE4FB38CE7E11206A5EB56A73798F8B4`

静态检查结果：

- 14 条 BibTeX 条目；
- 无重复 key；
- 所有正文 cite key 均存在；
- 无未引用条目；
- 正文首次引用顺序与 Word 的 [1]–[14] 对应；
- 未联网补充 DOI、URL、作者、卷期或页码。

## 10. LaTeX 静态检查

已通过：

- 两个根文件花括号配对；
- `begin/end` 环境正确嵌套；
- label 唯一，全部 `ref/eqref` 有目标；
- 六个图片路径存在；
- 未发现 `TODO`、`FIXME`、`PLACEHOLDER`、`??`、`[?]`、`Undefined control sequence`；
- 未发现 IEEEtran、IEEEkeywords、IEEEPARstart、手工 Roman 章节或稿件编号占位符；
- 15 个显示公式的 LaTeX 括号、上下标、转置、Softmax、求和、分母和根号语法配对。

用户指定的 `D:\Study\Elsevier\preflight_ppcam.py` 实际不存在，因此无法原样运行该文件。已使用工作区内的等价严格检查器重新生成 `PREFLIGHT_REPORT.md`，结果为：

- FAIL: 0
- WARN: 3

三个 WARN 分别是：指定检查器缺失、本机无 LaTeX 编译器、Word 源公式仍有四个作者确认项。

## 11. 编译验证

本机未发现 `latexmk`、`pdflatex`、`bibtex` 或 `tectonic`，因此没有把静态检查误称为本地编译。最终文件已同步到用户登录的 Overleaf 项目，并使用 Overleaf 的 pdfLaTeX（TeX Live 2025）分别独立编译：

| 根文件 | 页数 | Errors | Warnings | Info |
|---|---:|---:|---:|---:|
| `main.tex` | 15 | 0 | 0 | 3 |
| `supplementary.tex` | 2 | 0 | 0 | 0 |

主论文的三条 Info 均为非致命 `Overfull \hbox`：4.20305 pt（第 91--93 行）、4.08156 pt（第 118--119 行）和 2.18468 pt（第 255--256 行）；未发现 error、warning、undefined reference/citation 或严重溢出。为允许两个较长行内公式自然断行，加入了不改变可见数学内容的 `\allowbreak`。补充材料 Fig. S1 增加 `height=0.75\textheight,keepaspectratio`，消除了原先的 `Float too large for page` 警告，未裁剪或替换图片。

独立验证补充材料后，Overleaf 的 Main document 已恢复为 `main.tex`。

## 12. 回滚

修复前快照保存在：

`C:\Users\NINGMEI\Documents\Codex\2026-07-13\ppcam-elsevier-latex-d-study-elsevier\work\before_formula_repair_20260713_234458`

其中 `main.tex`、`supplementary.tex`、三个审计报告及 `references.bib` 均有 SHA-256 清单，可在用户不满意时逐字节恢复。
