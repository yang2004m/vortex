# DATASET_PROVENANCE_AUDIT.md — 极光数据集溯源审计

## 版本信息

- 审计日期：2026-07-16
- 审计性质：只读文件审计（不训练/不修改/不解压覆盖）
- 审计范围：`D:\Study\classification\data\` 中所有极光相关目录
- 证据级别：[代码确认] [日志确认] [哈希确认] [文件名确认] [高概率推测]

---

## 一、数据集目录总览

| ID | 目录 | 图片数 | 划分 | 角色 |
|----|------|--------|------|------|
| DS01 | `data/Aurora` | 10989 | image(5475) + train(4380) + val(1095) + loc_test(39) | 主数据集 |
| DS02 | `data/Aurora-tscam` | 5475 | train(4380) + val(1095) | DS01的train+val镜像 |
| DS03 | `data/Aurora-tscam调整后` | 5475 | train(4380) + val(1095) | DS02的90样本重标注版 |
| DS04 | `data/Aurora-Vortex-Classification-Dataset` | 5475 | train(4380) + val(1095) | DS02的精确副本 |
| DS05 | `data/Aurora-Vortex-Classification-Dataset.zip` | 5475(ZIP) | train(4380) + val(1095) | DS04的压缩备份 |
| DS06 | `data/实验需要的照片` | 5 | 无划分 | 独立示例图 |

**所有图片均为440×440像素JPG格式。**

---

## 二、12个关键问题逐一回答

### Q1: 当前PPCAM训练最可能使用哪个目录？

**答案：[代码确认] `data/Aurora-tscam调整后`**

证据：
1. `VIT/1225最新的train.py:26` — 硬编码 `data_root = r"D:\Study\classification\data\Aurora-tscam调整后"`
2. `VIT/result/p2_440_22/trainlog.txt:3-4` — 日志记录 `train counts: [1922 2458]` 和 `val counts: [460 635]`，与DS03的类别分布完全一致
3. DS02（Aurora-tscam）的train counts为[1968 2412]，与上述不一致，排除DS02

**结论**：当前PPCAM（p2_440_22）使用 **Aurora-tscam调整后**，4380/1095划分，1922+2458训练，460+635验证。

### Q2: 当前PPCAM验证最可能使用哪个目录？

**答案：[代码确认] `data/Aurora-tscam调整后/val`（1095张，460负类+635正类）**

证据同上。验证集为1095张，其中类别1（正类/涡旋）635张，类别0（负类/非涡旋）460张。

**注意**：这里的635/460与论文声称的603验证集不匹配。603是DS01/DS02/DS04中val/1的正样本数，而非完整验证集大小。

### Q3: 当前PPCAM定位评价使用哪个目录？

**答案：[代码确认] `data/Aurora/loc_test`（39张）+ `data/Aurora/box.txt`（38个标注）**

证据：
1. `VIT/eval_loc.py:20` — `INPUT_DIR = r"D:\Study\classification\data\Aurora\loc_test"`
2. `VIT/eval_loc.py:23` — `BOX_TXT_PATH = r"D:\Study\classification\data\Aurora\box.txt"`
3. `TS-CAM/eval_loc.py:15,19` — 同样指向 `Aurora/loc_test` + `Aurora/box.txt`
4. `eval_loc_resnet.py:24,27` — 同样指向 `Aurora/loc_test` + `Aurora/box.txt`
5. `BackgroundCAM/eval_loc.py:238` — 同样指向 `Aurora/loc_test`

**所有评价脚本统一使用 Aurora/loc_test（39张）作为定位测试集。**

### Q4: TS-CAM训练和定位分别使用哪个目录？

**答案：[日志确认] 训练=`data/Aurora-tscam`（或调整后），定位=`data/Aurora/loc_test`**

证据：
- 训练日志：`TS-CAM/ckpt_cls/.../Log_2025-12-16-21-33.txt:13` 记录 `DATADIR: 'D:\\Study\\classification\\data\\Aurora-tscam'`
- 当前`TS-CAM/train.py:110` 使用 `Aurora-tscam调整后`
- 定位评价：`TS-CAM/eval_loc.py:15,19` 使用 `Aurora/loc_test` + `Aurora/box.txt`

### Q5: 论文5475训练集可能对应哪个目录？

**答案：[高概率推测] 论文5475=全量图片池，但项目当前使用4380训练**

证据：
1. `data/Aurora/image/` 含5475张图片 = 全量池
2. `data/Aurora/label.txt` 含5474行标签
3. 论文声称5475 train + 603 val = 6078，即训练集=全量池
4. 但项目所有实际训练脚本使用4380/1095（80/20划分），不是5475/603

**推测**：论文的"5475训练集"可能是整个数据池（data/Aurora/image的5475张），验证集603来自独立于5475之外的另一个子集（可能是F:\train_data(real)中的m_=603）。项目中的4380/1095是后期80/20重划分，与论文不一致。

### Q6: 论文603验证集可能对应哪个目录？

**答案：[高概率推测] 本地项目中不存在独立的603验证集。候选来源有三**

候选A（最可能）：`data/Aurora/val/1` 恰好含603张正样本
- 但这是1095验证集的子集（仅正类），不是完整的603验证集
- [代码确认] 审计报告已标记：603 = val/1子集，不能作为论文完整验证集

候选B：`F:\train_data(real)\m_*.jpg` = 603张M站台数据
- [文件名确认] 这603张全部出现在data2025 val label中
- 可能是论文验证集的原始来源

候选C：项目外的独立603验证集
- 论文声称5475+603=6078，但项目所有数据总和=5475（全量池）
- 603验证集可能在论文实验时存在但未保留到当前项目中

**结论**：当前项目目录中**不存在**论文描述的603张独立验证集。项目使用的是1095验证集（80/20划分），不是603。

### Q7: 论文150张定位集是否能对应到现有目录？

**答案：[高概率推测] 不能精确对应。最近的是两个来源**

1. `data/Aurora/loc_test` = 39张 — 远小于150
2. `F:\new_val_datas\` = 126张840×840裁剪PNG — 最接近150，但不在当前项目data目录中

**推测**：论文的~150张定位集可能是：
- 1236张定位集的子集（从`TS-CAM-master/data/new_aurora/1_loc_images`中筛选）
- 或126张定位验证集（`F:\new_val_datas`）
- 当前项目使用的39张loc_test仅用于快速可视化

### Q8: 哪些目录只是重复副本？

**答案：[哈希确认] [文件名确认]**

| 关系 | 证据 |
|------|------|
| DS02 = DS01的train+val镜像 | 5475文件100%同名，SHA256采样全部匹配 |
| DS04 = DS02的精确副本 | 1968+2412+492+603完全相同，文件名100%匹配 |
| DS05 = DS04的压缩备份 | ZIP内结构与DS04完全一致 |
| DS03 = DS02的90样本重标注版 | 5385文件相同，90个样本类别标签变化 |

**DS02、DS04、DS05三者实质上是同一份数据的三个副本**（镜像+副本+压缩包）。

### Q9: 哪些判断是代码确认？

以下判断有直接代码或日志证据支撑：

1. ✅ PPCAM当前训练使用Aurora-tscam调整后 — `VIT/1225最新的train.py:26` + `trainlog.txt` 数据计数
2. ✅ 定位评价使用Aurora/loc_test — 4个eval_loc脚本全部硬编码此路径
3. ✅ GT标注使用Aurora/box.txt — 所有评价脚本引用此文件
4. ✅ TS-CAM训练使用Aurora-tscam — 4份TS-CAM日志DATADIR记录
5. ✅ Aurora-tscam = Aurora的train+val镜像 — data-split.py脚本证实生成逻辑
6. ✅ Aurora/image = train+val的全量池 — 5475文件完全无缺失无多余
7. ✅ 调整后改变了90个样本 — 文件名精确对比
8. ✅ CATR/BackgroundCAM使用Aurora-tscam — train.py硬编码路径

### Q10: 哪些判断仅是高概率推测？

1. ⚠️ 论文5475=全量池，项目4380是后期重划分 — 基于文件数量推断，无直接论文文档证实
2. ⚠️ 603验证集来自M站台独立数据 — 基于F:\train_data(real)中m_=603的文件名推断
3. ⚠️ 126张new_val_datas是论文定位验证集 — 基于数量和标注匹配率(117/126)推断
4. ⚠️ 旧路径`D:\Study\Aurora-tscam`已被移动 — 基于过去式.csv的绝对路径引用推断

### Q11: 是否存在路径被后期修改的问题？

**答案：[代码确认] 存在。至少一处路径不一致**

1. `过去式.csv` 中绝对路径指向 `D:\Study\Aurora-tscam`（注意没有`classification\data`前缀），该路径当前不存在于D盘
2. 所有训练脚本中的路径都使用 `D:\Study\classification\data\...` 形式，说明项目经历过重组（从 `D:\Study\Aurora-tscam` 移动到 `D:\Study\classification\data\Aurora-tscam`）
3. 硬编码路径大量存在（几乎所有train.py和eval_loc.py都使用了绝对路径），使得数据集移动后脚本需要逐一修改

---

## 三、目录关系图

```
data/Aurora/image/  (5475 JPG) ──── 全量图片池，原始数据
    │
    ├── data-split.py + train.txt + val.txt ──→ data/Aurora/train/ (4380) + data/Aurora/val/ (1095)
    │                                                          │
    │                                    复制(shutil.copy) ────┤
    │                                                          ↓
    │                                       data/Aurora-tscam/ (5475) ── 镜像副本
    │                                          │           │
    │                              90样本重标注 ↓           │ 精确副本
    │                                 Aurora-tscam调整后/     ↓
    │                                 (4380/1095, 新标签)   Aurora-Vortex-Classification-Dataset/
    │                                                        (4380/1095, 原标签)
    │                                                              │
    │                                                         zip压缩
    │                                                              ↓
    │                                                    Aurora-Vortex-Classification-Dataset.zip
    │
    └── data/Aurora/loc_test/ (39 JPG) + box.txt (38标注) ── 定位测试集
```

---

## 四、数据流向与实验对应

| 实验 | 训练数据 | 验证数据 | 定位测试 | Checkpoint |
|------|---------|---------|---------|------------|
| PPCAM (p2_440_22) | Aurora-tscam调整后/train | Aurora-tscam调整后/val | Aurora/loc_test | p2_440_22/model_best.pth |
| TS-CAM p2 | Aurora-tscam/train | Aurora-tscam/val | Aurora/loc_test | TS-CAM ckpt p2 |
| TS-CAM 标准 | Aurora-tscam/train | Aurora-tscam/val | Aurora/loc_test | TS-CAM ckpt tscam |
| TS-CAM 无PSAM | Aurora-tscam/train | Aurora-tscam/val | Aurora/loc_test | TS-CAM ckpt 没有psam |
| CATR | Aurora-tscam/train | Aurora-tscam/val | Aurora/loc_test | CATR/model_best.pth |
| B-CAM | Aurora-tscam/train | Aurora-tscam/val | Aurora/loc_test | BackgroundCAM ckpt |
| ResNet18 | Aurora/train | Aurora/val | Aurora/loc_test | ResNet ckpt |

**所有实验的定位评价都统一使用 `Aurora/loc_test`（39张）。**

---

## 五、发现的问题与风险

### 风险1：数据划分与论文不一致

- 论文：5475 train + 603 val
- 项目：4380 train + 1095 val（80/20）
- 项目所有checkpoint基于4380/1095训练，无法直接复现论文5475/603的Acc

### 风险2：603的混淆

- `Aurora/val/1` = 603（正样本数）≠ 603（验证集大小）
- 这个数字巧合可能是论文603验证集的来源混淆点
- 审计报告已确认：603是val/1子集而非完整验证集

### 风险3：大量硬编码绝对路径

12+个Python脚本硬编码了数据路径，路径格式不统一：
- `D:\Study\classification\data\...`
- `D:\Study\Aurora-tscam`（历史路径，已失效）

### 风险4：loc_test只有39张

论文中展示的定位可视化可能来自更大的定位集（126或1236张），但所有评价脚本只使用39张loc_test。

### 风险5：重复副本占用空间

DS02、DS04、DS05实质为同一数据的三份副本（共约933MB），DS01的train+val又是另一份副本（624MB）。数据冗余度较高。

---

## 六、结论标记

- [代码确认]：通过读取源代码硬编码路径或运行日志确认
- [日志确认]：通过训练日志DATADIR记录确认
- [哈希确认]：通过SHA256文件哈希比较确认
- [文件名确认]：通过文件名列表精确比较确认
- [高概率推测]：基于多重间接证据但缺乏直接确认
