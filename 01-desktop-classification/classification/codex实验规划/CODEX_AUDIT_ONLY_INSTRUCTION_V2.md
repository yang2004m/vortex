# CODEX_AUDIT_ONLY_INSTRUCTION_V2.md

请先阅读项目根目录中的以下文件：

```text
PPCAM_CODE_STRUCTURE.md
PPCAM_EXPERIMENT_PLAN.md
COMMENTED_EXPERIMENTS_VERIFIED.md
EXPERIMENT_CANDIDATE_MATRIX.csv
PAPER_CODE_MISMATCH_RISKS.md
```

当前阶段仅进行只读审计与实验准备，不运行任何正式实验。

---

## 一、禁止事项

禁止：

- 启动训练；
- 启动完整定位推理；
- 加载模型做 smoke test；
- 下载模型、数据集或大型依赖；
- 修改核心网络；
- 取消注释并直接运行；
- 删除、移动或覆盖原文件；
- 覆盖 checkpoint、日志、预测框或实验结果；
- 修改数据划分；
- 执行 `git reset --hard`；
- 执行 `git clean`；
- 执行危险的 checkout/restore；
- 自动开始下一组实验。

允许：

- 读取代码；
- 搜索调用链；
- 读取小型日志和配置；
- 统计文件数量、路径、大小和哈希；
- 生成 Markdown/CSV 审计报告；
- 生成拟运行命令；
- 设计独立实验适配层；
- 查看 `git status`、`git diff`、`git log`。

---

## 二、先核实 Git 状态

执行只读检查：

```powershell
git branch --show-current
git status
git log --oneline -5
```

确认当前分支：

```text
ppcam-experiment-expansion
```

若工作区不干净，先报告变化，不得擅自提交或撤销。

---

## 三、核实 PPCAM 真实代码结构

必须通过实际调用链确认：

1. PPCAM 主模型是否为 `VIT/models/Deit.py`；
2. 训练入口是否为 `VIT/1225最新的train.py`；
3. `deit_p2_base_patch16_224 → p2 → p2Former → Block2` 的调用关系；
4. 当前实际使用的模型参数；
5. `Attention`、`Attention_chan2`、PSAM、SAF 的真实张量流；
6. 训练阶段与推理阶段的分支；
7. 当前 `p2.forward()` 最终返回的是 SAF only 还是其他 map；
8. 论文公式 `PSA ⊙ SAF` 与当前代码是否一致。

每项结论标记：

```text
[代码确认]
[文件名或注释推测]
[需要人工确认]
[风险]
```

---

## 四、核实 Block、Block2 与纯空间变体

确认：

1. `VIT/models/Deit.py` 中 `Block` 是否包含通道注意力；
2. `Block` 与 `Block2` 同时改变哪些变量；
3. 真正的纯空间 `Block` 是否位于 `VIT/models/VIT.py`；
4. 旧 `调整前/VIT/model_best.pth` 是否与当前 A0 设计完全同配置；
5. 能否通过独立变体实现严格单变量的 Spatial-only vs Spatial+Channel。

不得直接把 `Block vs Block2` 标记为公平消融。

---

## 五、核实 checkpoint 与论文结果来源

重点候选：

```text
VIT/result/p2_440_22/model_best.pth
VIT/result/调整前/VIT/model_best.pth
VIT/result/调整前/p2/model_best.pth
TS-CAM相关p2与没有psam目录
```

记录：

- 完整路径；
- 文件大小；
- SHA256；
- state_dict 结构信息（只读静态检查优先）；
- 对应日志；
- 最佳验证准确率；
- 训练配置；
- 是否与当前模型参数匹配；
- 是否存在论文 `Acc=87.36` 的直接证据。

不要仅根据目录名认定 checkpoint 含义。

---

## 六、核实定位评价协议

检查：

1. `VIT/eval_loc.py` 是否写死 CATR；
2. 真实 PPCAM 评价入口；
3. 模型 import；
4. 输入尺寸、通道和 Normalize；
5. map 归一化；
6. absolute threshold 或 top_ratio；
7. circle mask 与 margin；
8. 连通域与面积过滤；
9. 预测框生成；
10. IoU 阈值；
11. 多框一对一匹配；
12. TP、FP、FN 统计层级；
13. Precision、Recall、F1 计算；
14. 旧论文结果最可能使用的脚本。

若没有可靠的统一评价入口，标记为阻塞项。

---

## 七、核实数据清单与泄漏风险

只读统计：

- train、val、loc_test 数量；
- 正负样本数量；
- `box.txt` 格式与匹配；
- 空文件；
- 损坏文件；
- 同名文件；
- 文件哈希重复；
- 时间相邻帧跨 split；
- 定位验证集是否存在。

不得重新划分数据。

---

## 八、追溯论文旧数字

追溯：

```text
完整PPCAM：
Acc=87.36
P=76.03
R=83.46
F1=79.51

无PSAM：
Acc=87.36
P=71.09
R=76.42
F1=73.66

PSA only：
P=44.32
R=71.56
F1=54.74

SAF only：
P=23.44
R=27.78
F1=12.71
```

搜索：

- 日志；
- checkpoint；
- CSV/TXT；
- 预测框；
- attention map；
- 输出目录；
- 命令记录；
- 评价脚本。

任何找不到原始证据的数字标记：

```text
缺少可追溯记录
```

不得根据论文表格反向推断。

---

## 九、生成审计文件

在项目根目录生成或更新：

```text
CODE_STRUCTURE_AUDIT.md
VERIFIED_CODE_PAPER_MAPPING.md
TRAINING_PIPELINE.md
LOCALIZATION_PIPELINE.md
BASELINE_MANIFEST.md
DATASET_MANIFEST.csv
RESULT_TRACEABILITY.csv
EXPERIMENT_READINESS.md
```

其中 `EXPERIMENT_READINESS.md` 必须回答：

1. P0-1 是否具备运行条件；
2. 当前候选 checkpoint 是否可加载；
3. 当前是否有可靠的 PPCAM 定位评价入口；
4. 两种 map 是否可以在不改原模型文件的情况下导出；
5. 哪些参数仍未确认；
6. 运行 P0-1 前还需解决哪些阻塞项。

---

## 十、只准备 P0-1 方案

在不创建 Python 实验代码、不运行模型的前提下，生成：

```text
P0_1_MAP_FUSION_EXPERIMENT_SPEC.md
```

实验只包括：

```text
SAF only
PSA × SAF
```

不要合并：

- PSA only；
- add；
- spatial attention × SAF；
- threshold扫描；
- circle mask对比；
- 主干训练。

方案必须包含：

- 实验目的；
- 诊断性质；
- 对照组和实验组；
- 唯一变化变量；
- checkpoint 路径、大小、SHA256；
- 对应日志；
- 数据与标注路径；
- 评价协议；
- 拟实现的独立适配层；
- smoke test 命令；
- 完整推理命令；
- 输出目录；
- 预计耗时与磁盘；
- 风险；
- 结果解释规则。

最后必须写：

```text
当前尚未开始运行。请回复“确认开始该实验”后再执行。
```

完成后停止，不得运行实验。

---

## 十一、最终汇报

请汇报：

1. PPCAM 真实模型与训练入口；
2. 完整训练调用链；
3. 完整定位调用链；
4. 当前实际定位图；
5. 论文公式与代码是否一致；
6. 最重要的五个风险；
7. 哪些旧结果可以追溯；
8. 哪些旧结果缺少证据；
9. 当前是否具备运行 P0-1 的条件；
10. 下一步建议。

不得自动执行下一步。
