# PPCAM_CLAUDE_HANDOFF.md — Claude 会话交接文档

## 版本信息

- 创建日期：2026-07-16
- 本会话性质：只读搜索 + 只读审计 + 候选整理（未执行任何训练/推理/代码修改）
- Git 分支：`ppcam-experiment-expansion`
- Git 用户：peige

---

## 一、本会话完成的任务

### 任务A：PPCAM 原始材料恢复搜索（第一轮 + 第二轮）

**目标**：在 D:\ 和 F:\ 搜索 PPCAM 论文原始实验材料。

**完成内容**：
1. 在 D:\Study（排除 classification/.git/data/审计报告）、F:\Aurora_data、F:\compare_result、F:\experient_results、F:\the_final_fold 等目录进行了两轮只读搜索
2. 找到了约150张定位集候选（F:\new_val_datas\ 126张）、603验证集候选（F:\train_data(real)\m_*.jpg）、5475训练集（3处独立确认）、完整多框标注（1_box.txt 1236行）
3. 未找到论文87.36%对应的checkpoint（当前最佳为p2_440_22 = 78.36%）
4. 未找到Table I/II独立原始结果CSV

### 任务B：数据集目录结构审计

**目标**：审计 D:\Study\classification\data\ 中所有极光数据集。

**完成内容**：
1. 为7个数据目录生成了结构清单（文件数、分辨率、划分、标签、标注）
2. 通过文件名比对和SHA256采样确认了目录间的精确重复关系
3. 搜索了25条代码/日志中的数据集路径引用
4. 建立了13个checkpoint与数据集的映射关系
5. 确认Aurora-tscam = Aurora-Vortex-Classification-Dataset = ZIP（三者SHA256完全相同）
6. 确认Aurora-tscam调整后仅在90个样本的类别标签上不同
7. 确认项目使用4380/1095划分，非论文声称的5475/603

### 任务C：box.txt 标注文件溯源

**目标**：追溯 box.txt 的来源和生成方式。

**完成内容**：
1. 通过数学分析发现坐标值全为 K/23 分数模式，证明是程序化坐标转换产物（非人工标注）
2. 确认项目中无任何脚本创建或写入 box.txt
3. 发现所有评价脚本只读取首框（parts[1:5]），多框标注被静默忽略
4. 对比了1_box.txt（1236行，人工标注，整数/0.5精度坐标）与box.txt（39行，程序化K/23坐标）

### 任务D：定位集扩展候选整理（仅初始化，未完成）

**完成内容**：
- 创建了输出目录结构 `定位集重建\`
- 创建了 `contact_sheets_existing39\` 和 `contact_sheets_candidates\` 子目录
- **未执行候选筛选、质量评估、CSV生成或contact sheet生成**

---

## 二、生成的全部文件及完整路径

### Claude 本会话生成（仅读操作产物）

**原始材料恢复搜索报告/** （13个文件）：

| 文件 | 说明 |
|------|------|
| `D:\Study\classification\原始材料恢复搜索报告\SEARCH_SCOPE.md` | 搜索范围记录 |
| `D:\Study\classification\原始材料恢复搜索报告\FILE_CANDIDATES.csv` | 关键文件候选（42条） |
| `D:\Study\classification\原始材料恢复搜索报告\ARCHIVE_CANDIDATES.csv` | 压缩包候选（13个） |
| `D:\Study\classification\原始材料恢复搜索报告\CHECKPOINT_CANDIDATES.csv` | Checkpoint候选（21个） |
| `D:\Study\classification\原始材料恢复搜索报告\DATASET_CANDIDATES.csv` | 数据集候选（25个目录） |
| `D:\Study\classification\原始材料恢复搜索报告\EVALUATION_SCRIPT_CANDIDATES.md` | 评价脚本候选 |
| `D:\Study\classification\原始材料恢复搜索报告\RESULT_FILE_CANDIDATES.csv` | 结果文件候选（28条） |
| `D:\Study\classification\原始材料恢复搜索报告\RECOVERY_SEARCH_SUMMARY.md` | 总结报告 |
| `D:\Study\classification\原始材料恢复搜索报告\DATASET_DIRECTORY_MANIFEST.csv` | 数据集目录清单 |
| `D:\Study\classification\原始材料恢复搜索报告\DATASET_DUPLICATION_MATRIX.csv` | 目录重复关系矩阵 |
| `D:\Study\classification\原始材料恢复搜索报告\DATASET_CODE_REFERENCES.csv` | 代码路径引用（25条） |
| `D:\Study\classification\原始材料恢复搜索报告\CHECKPOINT_DATASET_MAPPING.csv` | Checkpoint-数据集映射 |
| `D:\Study\classification\原始材料恢复搜索报告\DATASET_PROVENANCE_AUDIT.md` | 数据集溯源审计报告 |

**审计报告/** （1个新文件）：

| 文件 | 说明 |
|------|------|
| `D:\Study\classification\审计报告\BOX_TXT_PROVENANCE.md` | box.txt标注溯源审计 |

> 注：审计报告目录中的其他16个文件由 Codex 在之前会话中生成，非本会话产物。

**Claude/** （本会话创建的Claude工作目录）：

| 文件/目录 | 说明 |
|-----------|------|
| `D:\Study\classification\Claude\handoff\` | 交接目录 |
| `D:\Study\classification\Claude\handoff\PPCAM_CLAUDE_HANDOFF.md` | 本文件 |

**定位集重建/** （仅初始化，未完成）：

| 目录 | 说明 |
|------|------|
| `D:\Study\classification\定位集重建\contact_sheets_existing39\` | 空目录 |
| `D:\Study\classification\定位集重建\contact_sheets_candidates\` | 空目录 |

---

## 三、未提交 Git 的文件

所有以下未跟踪目录均为本会话或之前会话新建，未提交：

```text
?? codex实验规划/
?? 原始材料恢复搜索报告/          ← Claude 本会话生成
?? 审计报告/                      ← 部分由 Codex 生成，BOX_TXT_PROVENANCE.md 由 Claude 生成
```

Git 中标记为删除（D）但未提交的文件（来自之前操作）：

```text
 D CODEX_AUDIT_ONLY_INSTRUCTION_V2.md
 D COMMENTED_EXPERIMENTS_VERIFIED.md
 D EXPERIMENT_CANDIDATE_MATRIX.csv
 D PAPER_CODE_MISMATCH_RISKS.md
 D PPCAM_CODE_STRUCTURE.md
 D PPCAM_EXPERIMENT_PLAN.md
```

新创建的目录未在 Git 跟踪中：

```text
Claude/                            ← Claude 本会话创建
定位集重建/                        ← Claude 本会话创建
```

---

## 四、是否修改过原始代码、数据或checkpoint

**否。本会话严格只读操作。** 未修改：

- 任何 .py 文件
- 任何 .pth checkpoint 文件
- 任何数据集图片
- box.txt 或其他标注文件
- 训练配置或日志
- Git 历史

---

## 五、当前 Git 分支和工作区状态

- **分支**：`ppcam-experiment-expansion`
- **主分支**：`main`
- **最新提交**：`bdf2958 Prioritize minimal PPCAM experiment scope`
- **工作区**：干净（仅有未跟踪新目录/文件，无已跟踪文件的修改）
- **6个文件被标记为删除**（D状态），来自之前操作，非本会话

---

## 六、当前是否有正在运行的命令或进程

**无。** 本会话未启动任何后台进程、训练任务、监控或长时间运行的命令。

---

## 七、已确认的数据集关系

### 目录等同关系（SHA256/文件名确认）

```
data/Aurora-tscam  ≡  data/Aurora-Vortex-Classification-Dataset  ≡  ZIP压缩包
       (5475)                    (5475)                              (5475)

data/Aurora/train+val  =  data/Aurora-tscam（镜像副本，由data-split.py生成）
```

### 数据划分

| 目录 | train | val | loc_test | 划分方式 |
|------|-------|-----|----------|---------|
| Aurora | 4380 | 1095 | 39 | 80/20 (train.txt + val.txt) |
| Aurora-tscam | 4380 | 1095 | 无 | 同上镜像 |
| Aurora-tscam调整后 | 4380 (1922+2458) | 1095 (460+635) | 无 | 90样本类别重标注 |
| 论文声称 | 5475 | 603 | ~150 | 与项目不一致 |

### 数据集与Checkpoint对应

| Checkpoint | 训练数据 | val数据 |
|-----------|---------|--------|
| p2_440_22/model_best.pth (78.36%) | Aurora-tscam调整后 | Aurora-tscam调整后 |
| 调整前/p2 (74.16%) | Aurora-tscam | Aurora-tscam |
| TS-CAM系列 | Aurora-tscam | Aurora-tscam |

### 关键数字澄清

- **603** = val/1 正样本数（非完整验证集大小），也 = F:\train_data(real)\m_*.jpg 数量
- **5475** = 全量图片池（= 4380 train + 1095 val）
- **39** = 当前定位测试集（loc_test），全部在 box.txt 中有标注
- **126** = F:\new_val_datas\ 中840裁剪PNG数（最接近论文~150定位集）

---

## 八、尚未解决的问题

1. **论文87.36% checkpoint 未找到**：当前最佳 p2_440_22 = 78.36%，差距9个百分点。所有已知checkpoint最高为TS-CAM ~90%（但仅104张小val集）
2. **Table I/II 原始结果CSV不存在**：论文定位指标仅存在于LaTeX源码和MD文档引用中，无独立原始结果文件
3. **603验证集精确文件清单未确认**：项目使用1095验证集，论文声称603；F:\train_data(real)\m_603可能是来源
4. **box.txt原始标注工具未确定**：坐标K/23分数模式确认是程序化转换，但转换脚本不在当前项目中
5. **PILOT-39-SMOKE 尚未执行**：3张图定位流程验证待进行
6. **定位集扩展候选池尚未生成**：目录结构已创建，但CSV/筛选/contact sheet未完成
7. **论文代码版本不一致**：当前VIT/models/Deit.py返回SAF only，而论文公式为PSA×SAF；旧版TS-CAM代码中有正确实现但被注释

---

## 九、当前禁止执行的操作

以下操作在获得用户明确确认前**禁止**：

- 训练任何模型（包括PPCAM、TS-CAM、CATR、B-CAM、ResNet）
- 运行完整39张定位推理
- 运行PILOT-39-SMOKE（即使用3张图验证定位流程）
- 修改 VIT/models/Deit.py 或其他模型源码
- 修改 box.txt 或 loc_test 中的任何文件
- 覆盖 checkpoint
- 修改数据划分
- 从候选池中选定最终111张
- 开始人工标注
- 提交 Git
- 解压任何压缩包
- 删除、移动或重命名原始文件

**允许的操作**：
- 只读继续完成定位集候选整理（生成CSV、质量指标、contact sheet）
- 在 `D:\Study\classification\Claude\` 下创建新的只读分析报告
- 继续搜索和审计

---

## 十、下一会话应从哪里继续

### 优先级排序

**P0 — 立即执行（获得授权后）**：
1. **PILOT-39-SMOKE**：使用3张图验证定位流程有效性
   - 确认 eval_loc 代码能正确运行
   - 确认 SAF only vs PSA×SAF map 输出格式
   - 确认 box.txt 解析、IoU计算、可视化流程

**P1 — 下一步**：
2. **完成定位集候选整理**：
   - 扫描 val 中1095张图片作为候选源
   - 执行去重、事件分组、质量预筛
   - 生成 candidate_pool.csv（目标250-300张）
   - 生成 contact sheets
   - 所有输出放入 `D:\Study\classification\定位集重建\`

**P2 — 后续**：
3. 人工从候选池中选择111张进行标注
4. 构建新的150张定位评价集（39 existing + 111 new）
5. 追溯论文87.36% checkpoint（检查F:\BaiduNetdiskDownload等）
6. 建立统一的定位评价入口（实验计划P0-3：`--cam-mode` 参数）

### 新内容存放规则

- **Claude 生成** → `D:\Study\classification\Claude\`
- **Codex 生成** → `D:\Study\classification\codex\`
- 不得将新文件散落到项目根目录
- 不得修改原 box.txt、loc_test、模型源码或 checkpoint

---

## 附录：关键路径速查

### 数据
```
data/Aurora/image/          ← 5475 全量图片池
data/Aurora/loc_test/       ← 39 张定位测试图
data/Aurora/box.txt         ← 39 张图的标注（38行44框）
data/Aurora/label.txt       ← 5474 行分类标签
data/Aurora/train.txt       ← 4380 训练划分
data/Aurora/val.txt         ← 1095 验证划分
data/Aurora-tscam調整後/    ← 当前PPCAM训练数据
```

### 模型
```
VIT/result/p2_440_22/model_best.pth    ← 当前PPCAM checkpoint (78.36%)
VIT/models/Deit.py                      ← PPCAM 模型定义
VIT/1225最新的train.py                  ← PPCAM 训练入口
```

### 评价
```
VIT/eval_loc.py             ← VIT/CATR 定位评价
TS-CAM/eval_loc.py          ← TS-CAM 定位评价
eval_loc_resnet.py          ← ResNet 定位评价
```

### 外部候选定位数据
```
F:\new_val_datas\           ← 126 张 840×840 PNG
F:\train_data(real)\        ← 5579 JPG（含 m_=603）
D:\Study\TS-CAM-master\data\new_aurora\1_box.txt  ← 1236 行完整标注
```
