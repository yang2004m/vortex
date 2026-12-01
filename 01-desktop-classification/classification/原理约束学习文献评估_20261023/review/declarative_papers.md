# 声明式与可微规则框架核对（2026-10-23）

这四篇支持“共享一个建模/求解/学习框架，再按任务提供原理规格”，不支持“同一组预训练权重只改输入输出就普遍有效”。**架构复用、规则解释器复用、参数数值变化、重新训练、冻结权重跨新任务**是五个不同命题。本评估未训练模型。

| 工作 | 真正复用的部分 | 任务改变时仍须改变 | 对本项目最直接的限制 |
|---|---|---|---|
| [OptNet, ICML 2017](https://proceedings.mlr.press/v70/amos17a.html) | QP层、KKT梯度、批求解器 | 变量/目标/约束/参数化、数据与网络训练 | 凸QP形式；局部微分条件；原始稠密求解代价 |
| [Differentiable Convex Optimization Layers, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/9ce3c52fc54362e22053399d3181c638-Abstract.html) | DPP编译器、ASA形式与微分锥求解 | 领域优化规格及其DPP重写、参数来源、训练目标 | 属于合规凸程序；论文假定唯一锥解；奇异处启发梯度 |
| [Deep Declarative Networks, TPAMI 2022](https://researchportalplus.anu.edu.au/en/publications/deep-declarative-networks/) | 声明式节点及隐式微分方法 | 目标、约束、求解器、特征和损失 | 局部正则性；非凸问题的求解与解分支仍需处理 |
| [Scallop, PLDI 2023](https://www.cis.upenn.edu/~jianih/res/papers/pldi23_scallop.pdf) | 关系模型、Datalog语言、可微推理引擎 | 语义事实/关系、程序规则、感知器、provenance和训练 | 符号接口错误、近似推理与复杂度；非统一冻结权重 |

## 核心原文依据

- OptNet §3.2的定理要求Q正定、A满行秩；§3.3明确讨论稠密三次求解代价、稀疏性与调参；§4.4用9,000题训练4×4数独并在1,000题测试。它的表达能力定理并不等于跨任务泛化定理。[原始全文](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf)
- CVXPYLayers §4把规格编译为仿射映射—求解器—仿射恢复。§3假设锥程序有唯一解；§4.3不可微/不可逆时使用最小二乘启发量；DPP比普通凸性更严格，有时需重写。[原始全文](https://proceedings.neurips.cc/paper_files/paper/2019/file/9ce3c52fc54362e22053399d3181c638-Paper.pdf)
- DDN 预印本§IV导数依赖局部二阶可微、非奇异性/约束满秩；§IV-G讨论非光滑、多解和奇异Hessian。允许非凸不等于自动全局求解。**正式期刊版题名为 Deep Declarative Networks，2022，44(8):3988–4004；2019预印本才带 A New Hope**，DOI中的2021不能直接充当卷期年。[作者机构记录](https://researchportalplus.anu.edu.au/en/publications/deep-declarative-networks/)，[所读预印本](https://arxiv.org/html/1909.04866v2)
- Scallop §1明确把神经感知器输出的符号事实送入逻辑程序；§4.5–4.6要选择provenance与top-k，WMC存在#P-complete代价；§6.6报告神经关系预测是主要错误源。八任务展示了框架广度，没有展示一套冻结权重零样本解所有任务。[作者全文](https://www.cis.upenn.edu/~jianih/res/papers/pldi23_scallop.pdf)

## 对论文潜力的判断（本评估推论）

“网络/引擎固定，按任务写特征与原理约束”这个宽泛主张已有直接先例，不能单独作为充分创新点。若原理足以决定输出，还必须加入直接规则程序/传统求解器基线，否则不能判断学习模块是否必要。

更可评估的研究问题是：在预先限定的问题族中，新增一种能减少任务专用设计的规格接口、规则冲突/误差处理、混合离散连续求解方法，或真正通过**未见任务/未见规则**检验的迁移机制。具体方向的新颖性仍需专门检索，不能仅据这四篇断言空白。

评价应分别报告预测误差、规则违反率、样本效率、运行开销、规则错误/不完整时的表现，并清楚标明新任务是否重训、微调、选择超参数或换感知器。约束满足与预测准确是两个指标，单任务留出样本测试与跨任务零样本测试是两种证据。

## 审计说明

- 只以官方会议页面、作者全文/预印本、作者机构元数据作为事实依据。
- 已完整阅读OptNet §3方法和§3.3限制、CVXPYLayers §3–5方法及其限制条件；DDN方法基于arXiv v2，未冒充最终TPAMI全文阅读。
- JSON保留每篇读取深度、精确证据位置与原始URL。cross_validated均为false：本子任务没有执行OpenAlex与AnySearch双源匹配，不能把多个网页核对冒称双引擎交叉验证。

