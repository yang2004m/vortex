# PPCAM_EXPERIMENT_PLAN.md

## 版本信息

- 文档版本：v2.0
- 更新日期：2026-07-16
- 当前项目：`D:\Study\classification`
- 当前工作分支：`ppcam-experiment-expansion`

---

## 当前默认执行范围：精简投稿方案

除非用户以后明确要求切换到"完整强化方案"，当前只规划以下四组任务：

### 必做任务1：论文—代码一致性诊断

比较：

- SAF only
- PSA × SAF

性质：

- 诊断实验；
- 不重新训练；
- 使用同一个 checkpoint；
- 用于确认当前代码输出与论文公式不一致的问题；
- 不能直接视为正式论文消融结果。

### 必做任务2：主干结构核心消融

比较：

- Spatial-only
- Spatial + Channel

要求：

- 严格单变量；
- 统一输入尺寸、patch size、embed dim、depth、heads、分类头、数据划分和训练配置；
- 不得直接使用 Deit.py 中的 Block 与 Block2 作为公平对比；
- 正式训练数量原则上控制为2个模型：Spatial-only 和 Spatial+Channel。

### 必做任务3：定位图消融

使用同一个 Spatial+Channel checkpoint 比较：

- SAF only
- Spatial Attention × SAF
- PSA only
- PSA × SAF

性质：

- 同权重推理对比；
- 不重新训练；
- 合并为一张定位图消融表；
- 不拆分成多个独立训练实验。

### 必做任务4：现有方法统一评价

统一评价：

- CAM/ResNet
- B-CAM
- TS-CAM
- CATR
- PPCAM

要求：

- 使用统一数据集、IoU、匹配规则和指标实现；
- 优先复用现有 checkpoint；
- 不默认重新训练所有 baseline；
- 新增外部 baseline 暂不纳入必做范围。

### 可选任务

以下任务暂缓，只有用户单独确认后才能准备或执行：

- cls token 参与/不参与通道注意力；
- Attention_chan 与 Attention_chan2；
- circle mask on/off；
- 大规模阈值敏感性；
- 位置编码；
- weighted CE vs plain CE；
- 灰度 vs RGB；
- 新增 Transformer WSOL baseline；
- 新增 CLIP/VLM baseline；
- 大规模失败案例分析。

### 当前训练预算

默认必做训练：

- Spatial+Channel 正式基线：1次；
- Spatial-only 对照：1次。

默认共：

2次完整训练。

可选第3次训练：

- cls token 参与通道注意力。

任何超过2次的正式训练，都必须重新向用户说明必要性，并等待单独确认。

---

## 1. 实验前强制确认规则

任何正式训练、完整推理、长时任务、下载新 baseline、修改核心网络、批量评价或覆盖式操作开始前，必须先向用户说明“准备跑什么实验”。

每组实验必须单独汇报：

1. 实验名称；
2. 实验目的；
3. 对照组；
4. 实验组；
5. 唯一变化变量；
6. 是否需要重训；
7. 训练或推理次数；
8. 随机种子；
9. 数据划分；
10. checkpoint；
11. 评价指标；
12. 完整命令；
13. 预计耗时；
14. 预计磁盘占用；
15. 修改或新增的文件；
16. 输出目录；
17. 主要风险。

汇报结尾必须写：

```text
当前尚未开始运行。请回复“确认开始该实验”后再执行。
```

只有用户明确回复：

```text
确认开始该实验
```

才允许执行当前这一组实验。

一次确认只授权当前组，不授权下一组。

---

## 2. 全局安全规则

禁止：

- 覆盖旧 checkpoint；
- 覆盖旧日志、旧预测框或旧可视化；
- 删除或移动数据集；
- 修改原始数据划分；
- 在 test set 上反复选择阈值；
- 把多个变化变量混入同一消融；
- 未确认就自动连续运行多组；
- 执行 `git reset --hard`；
- 执行 `git clean`；
- 执行危险的批量 checkout/restore；
- 直接修改后不记录 Git diff；
- 根据可视化主观挑选最好结果。

正式实验输出必须进入新目录，并记录：

```text
配置
命令
Git提交号
环境
checkpoint哈希
数据清单
逐图结果
汇总结果
```

---

## 3. 阶段0：论文结果来源与评价协议恢复

这一阶段优先于所有正式消融。

### P0-0：只读代码、数据与结果审计

不训练，不运行完整推理。

输出建议：

```text
CODE_STRUCTURE_AUDIT.md
VERIFIED_CODE_PAPER_MAPPING.md
TRAINING_PIPELINE.md
LOCALIZATION_PIPELINE.md
BASELINE_MANIFEST.md
DATASET_MANIFEST.csv
RESULT_TRACEABILITY.csv
```

### P0-1：SAF only vs PSA×SAF 诊断实验

#### 目的

确定同一个候选 checkpoint、同一评价协议下：

```text
SAF only
PSA × SAF
```

哪一种更接近论文定位指标，并检查当前代码与论文公式之间的版本漂移。

#### 性质

这是诊断实验，不是最终正式消融。

#### 是否重训

```text
不重训
```

#### 唯一变化变量

最终用于定位的 map 组合方式。

#### 固定不变

- checkpoint；
- 数据集；
- 预处理；
- map 归一化；
- threshold/top_ratio；
- circle mask；
- 连通域；
- 最小面积；
- IoU；
- 多框匹配；
- 指标计算。

#### 运行顺序

```text
先每种模式3张图smoke test
再每种模式完整定位集1次
```

#### 解释约束

当前候选 checkpoint 的日志准确率与论文 Acc 不一致，因此即使某种 map 更接近论文定位指标，也不能单独证明它就是论文最终代码来源。

### P0-2：checkpoint与论文数字追溯

目标数字：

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

必须追溯：

- checkpoint；
- 日志；
- 数据划分；
- 评价脚本；
- 阈值；
- circle mask；
- 预测框；
- attention map；
- 指标汇总文件。

无法追溯时必须标记：

```text
缺少可追溯原始记录
```

不得根据论文趋势补写。

### P0-3：统一定位评价入口

在用户确认后，建立独立实验适配层，不反复修改原始模型文件。

建议：

```text
VIT/experiments/map_fusion/
```

候选参数：

```text
--cam-mode saf
--cam-mode spatial
--cam-mode spatial_x_saf
--cam-mode psa
--cam-mode psa_x_saf
--cam-mode add
```

要求：

- 保持 checkpoint 参数名称兼容；
- 不覆盖原始 `VIT/models/Deit.py`；
- 输出新目录；
- 记录配置与哈希；
- 支持 smoke test；
- 支持逐图预测框与指标导出。

---

> 以下阶段保留为完整强化方案的候选池，不代表默认全部执行。当前优先级以"当前默认执行范围：精简投稿方案"为准。未经用户重新确认，不得因本文后续列出了某项实验而自动准备或运行。

## 4. 阶段1：主干结构核心消融

建议建立正文表：

```text
Attention Backbone Ablation
```

### A0：纯空间注意力

目标：

```text
Spatial-only
```

要求：

- 使用真正的纯空间 Block；
- 与 A1 使用相同输入尺寸、patch size、embed dim、depth、heads；
- 使用相同分类头；
- 使用相同数据划分；
- 使用相同 loss、optimizer、scheduler、epoch、seed；
- 不直接把旧 checkpoint 当作正式结果，除非配置完全核实一致。

是否重训：

```text
是
```

### A1：空间+通道注意力正式基线

目标：

```text
Spatial + Channel
cls token不进入通道注意力
Attention_chan2
```

考虑到当前候选 checkpoint 与论文 Acc 不一致，建议统一配置重新训练，建立新的可追溯正式基线。

是否重训：

```text
是
```

### A2：cls token参与通道注意力

唯一变化：

```text
通道注意力输入是否包含cls token
```

必须保持：

- 仍使用 Attention_chan2；
- 仍使用相同 PSAM 推理逻辑；
- 仍使用相同训练配置；
- 仍使用相同分类头和数据划分。

是否重训：

```text
是
```

### 主干训练预算

必做训练：

```text
T1：A1 Spatial+Channel正式基线
T2：A0 Spatial-only
T3：A2 cls token参与Channel Attention
```

预计：

```text
3次完整训练
```

可选补充训练：

```text
Attention_chan vs Attention_chan2
关键配置重复训练
```

总训练预算控制在：

```text
3—5次完整训练
```

---

## 5. 阶段2：PSAM与定位图消融

本阶段优先复用 A1 的同一个 checkpoint，不重新训练。

建议正文表：

```text
Localization Map Ablation
```

### M0：SAF only

```text
定位图 = SAF
```

### M1：原始空间 attention × SAF

```text
定位图 = Spatial Attention ⊙ SAF
```

作用：

```text
无PSAM对照
```

### M2：PSA only

```text
定位图 = PSA
```

### M3：PSA × SAF

```text
定位图 = PSA ⊙ SAF
```

作用：

```text
论文定义的完整PPCAM候选
```

### M4：PSA + SAF（可选）

```text
定位图 = PSA + SAF
```

仅作为融合方式补充对比，不作为核心方法。

### 本阶段解释规则

M0—M4 使用同一个分类 checkpoint，因此分类准确率应相同。

论文表中应明确：

```text
Same classification checkpoint; only localization map differs.
```

不得让读者误以为每种 map 都重新训练了分类模型。

---

## 6. 阶段3：阈值与圆形视场

### 6.1 阈值敏感性

候选阈值：

```text
0.10
0.15
0.20
0.25
0.30
```

但必须先确认使用的是：

```text
absolute threshold
```

还是：

```text
top_ratio
```

二者不得混用。

正确流程：

```text
在validation localization set扫描
→ 选定阈值
→ 固定后在test set只运行一次
```

### 6.2 Circle mask

比较：

```text
circle mask off
circle mask on
```

该实验属于极光全天空圆形视场的后处理设置，不作为 PPCAM 核心结构创新。

建议放补充材料。

---

## 7. 阶段4：Baseline统一评价

现有 baseline：

```text
CAM/ResNet
B-CAM
TS-CAM
CATR
```

要求：

- 使用同一定位测试集；
- 使用同一预处理原则；
- 使用统一 IoU 和匹配规则；
- 阈值选择规则一致；
- 输出相同格式的逐图结果和汇总指标。

顺序：

```text
先统一重评现有baseline
再评估是否新增baseline
```

新增 baseline 候选方向：

```text
1个较新的Transformer WSOL方法
1个CLIP/VLM类WSOL方法
```

下载或适配新 baseline 前，必须先提交候选报告并等待用户选择与确认。

---

## 8. 阶段5：复杂度与定性分析

最终模型固定后再进行。

指标：

```text
参数量
FLOPs
单图延迟
FPS
峰值显存
模型文件大小
```

定性结果：

```text
代表性成功案例
6—10个失败案例
```

失败案例候选分类：

```text
弱亮度涡旋
尺度极小
多涡旋
边缘区域
强背景弧干扰
非涡旋弯曲结构误检
定位框过大
定位框碎片化
```

---

## 9. 不建议优先运行的实验

### 不建议作为核心消融

- CNN+ViT hybrid：代码不完整、变量混杂；
- 标准 ViT vs 极光定制参数：同时改变多项配置；
- Sigmoid vs raw logits：训练策略；
- CAM vs Grad-CAM：主要针对外部 ResNet baseline；
- 灰度 vs RGB：输入策略，不是 PPCAM 核心创新；
- weighted CE vs plain CE：训练策略；
- 位置编码：现有实现需先修 grid 问题。

### 可放补充材料

- Attention_chan vs Attention_chan2；
- Linear head vs Conv2d head；
- threshold敏感性；
- circle mask；
-位置编码；
-损失函数；
-更多失败案例。

---

## 10. 实验输出规范

每组实验使用独立目录：

```text
experiments/<experiment_name>/outputs/<timestamp>/
```

至少保存：

```text
config.json
environment.txt
git_commit.txt
checkpoint_sha256.txt
command.txt
summary.csv
per_image_metrics.csv
predicted_boxes.csv
README.md
```

大量图片和权重必须被 `.gitignore` 排除。

任何输出目录存在时不得静默覆盖，应：

```text
创建新时间戳目录
或明确停止并请求确认
```

---

## 11. 结果解释纪律

不得：

- 只报告最好阈值；
- 只展示成功案例；
- 因为某组可视化更好看就认定其更优；
- 用不同 checkpoint 比较定位 map；
- 将多变量版本差异写成单变量消融；
- 把无法追溯的旧数字表述为已复现；
- 在 test set 上反复调参。

必须：

- 报告失败与不一致；
- 保存逐图结果；
- 标记版本和哈希；
- 对无法追溯的数据明确说明；
- 区分诊断实验、正式消融和补充实验。

---

## 12. 每组实验前的固定汇报模板

```text
【准备运行的实验】

实验名称：
实验目的：
实验性质：诊断 / 正式消融 / 补充实验
对照组：
实验组：
唯一变化变量：
是否需要重训：
训练次数：
完整推理次数：
随机种子：
数据划分：
使用checkpoint：
评价指标：
完整命令：
预计耗时：
预计磁盘占用：
将修改或新增的文件：
输出目录：
主要风险：

当前尚未开始运行。请回复“确认开始该实验”后再执行。
```
