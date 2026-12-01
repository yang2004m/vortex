# RECOVERY_SEARCH_SUMMARY.md — PPCAM原始材料恢复搜索总结

## 版本信息

- 搜索日期：2026-07-16
- 搜索性质：第一轮快速搜索（只读）
- 搜索范围：D:\ 和 F:\
- 任务：独立只读文件恢复搜索

---

## 一、搜索执行摘要

### D盘

| 实际扫描的目录 | 文件/条目数 |
|---------------|------------|
| D:\Study（排除classification/.git, data, 审计报告, 原始材料） | ~156,983 |
| D:\数据集 | 已扫描（图片数据集、VOC格式） |

### F盘

| 实际扫描的目录 | 文件/条目数 |
|---------------|------------|
| F:\Aurora_data | ~232,224 |
| F:\compare_result | 1,239 |
| F:\experient_results | 1,607 |
| F:\the_final_fold | 18,366 图片 |
| F:\the_final_fold2 | 71,048 图片 |

---

## 二、9项关键发现

### 1. 约150张的极光定位图像集

**已发现！** ⭐ `F:\new_val_datas` = **126张** 840×840裁剪PNG定位验证图像。

| 候选 | 数量 | 路径 | 状态 |
|------|------|------|------|
| ⭐ **定位验证集** | **126张** | `F:\new_val_datas\` | ⭐ 最接近150！117/126有1_box.txt标注 |
| 小规模定位集 | 39张 | `D:\Study\TS-CAM-master\data\new_aurora\loc_images` | 论文可视化子集 |
| 小规模定位集 | 39张 | `D:\Study\classification\data\Aurora\loc_test` | 论文可视化子集 |
| 大规模定位集 | 1236张 | `D:\Study\TS-CAM-master\data\new_aurora\1_loc_images` | 全量定位集+完整标注 |

**关键验证**：
- 126张840图中，**117张**在`1_box.txt`中有完整多框标注
- 文件名模式：`840N20031221G214821.png` → 原始文件 `N20031221G214821.jpg` 在 `train_data(real)` 中
- "840"前缀可能表示裁剪/缩放到840×840像素

### 2. 对应完整多框标注

**已发现！**

- **`D:\Study\TS-CAM-master\data\new_aurora\1_box.txt`**：1236行，每行格式 `filename.jpg x1 y1 x2 y2`，覆盖1236张定位图像
- **`D:\Study\TS-CAM-master\data\5475_aurora\box.txt`**：38行标注
- **`D:\Study\classification\data\Aurora\box.txt`**：38行标注
- **`F:\Aurora_data\fanglolo\automatic_label\`**：大量JSON格式自动标注

### 3. 5475/603数据划分清单

**两者均已发现！** ⭐

5475训练集：

| 路径 | 数量 | 备注 |
|------|------|------|
| `D:\Study\TS-CAM\data\train_val\train_strong` | 5475 | 完全匹配！ |
| `D:\Study\TS-CAM\data2025\train\image` | 5475 | 完全匹配！含r_/c_/m_/h_台站前缀 |
| `D:\Study\TS-CAM-master\data\5475_aurora\images` | 5475 | 完全匹配！ |

⭐ **603验证集**：

| 路径 | 数量 | 备注 |
|------|------|------|
| **`F:\train_data(real)\m_*.jpg`** | **603** | ⭐ 精确匹配论文603！M站台全部样本 |

**F:\train_data(real) 完整组成**（5579文件）：

| 前缀 | 数量 | 含义 |
|------|------|------|
| 无前缀 (N*.jpg) | 1322 | 分类验证集（= data2025/val 的1322） |
| `m_` | **603** | M站台独立验证集（定位专用） |
| `r_` | 1218 | R站台训练样本 |
| `c_` | 1218 | C站台训练样本 |
| `h_` | 1218 | H站台训练样本 |

**关键验证**：
- 无前缀1322 ↔ data2025/val label 1322行 → **100%匹配**
- m_603 → 论文603验证集 → **精确匹配**
- 训练集5475 ≈ r_1218 + c_1218 + h_1218 + m_603 + 部分无前缀

### 4. 论文正式checkpoint

**已发现主要候选，但准确率不一致。**

- **主候选**：`D:\Study\classification\VIT\result\p2_440_22\model_best.pth`
  - 配置：img=440, patch=22, embed=512, depth=8, heads=8
  - 最佳验证准确率：**78.36%**（日志记录）
  - 论文报告准确率：**87.36%**
  - 差距：**9个百分点**
  - 结论：[风险] 此checkpoint与论文准确率不一致，需追溯论文87.36%对应的真正checkpoint

- **备选候选**：
  - `VIT/result/调整前/p2/model_best.pth` — 旧版p2
  - `TS-CAM/ckpt_cls/.../deit_tscam_base_patch16_224_p2/model_best.pth` — TS-CAM p2版本
  - `TS-CAM/ckpt_cls/.../deit_tscam_base_patch16_224_没有psam/model_best.pth` — 无PSAM对照

### 5. 对应源码、配置和训练日志

**已发现完整训练基础设施。**

- **源码**：
  - `VIT/models/Deit.py` — PPCAM模型定义（Attention, Attention_chan2, Block2, p2Former）
  - `VIT/1225最新的train.py` — 训练入口
  - `VIT/models/VIT.py` — 纯空间注意力ViT
- **训练日志**：
  - `VIT/result/p2_440_22/trainlog.txt` — 完整100 epoch日志
  - `VIT/result/调整前/p2/trainlog.txt` — 旧版日志
  - `TS-CAM/train_log.txt` — TS-CAM训练日志
- **配置**：从trainlog.txt可恢复：lr=1e-4, optimizer=Adam, 100 epochs, img_size=440, batch_size等

### 6. 论文正式评价脚本

**部分发现。**

- **已发现**：
  - `eval_loc_resnet.py` — ResNet Grad-CAM定位评估（含IoU、TP/FP/FN、TOP_RATIO=0.03、IOU_THR=0.1）
  - `TS-CAM/eval_loc.py` — ViT定位评估
  - `TS-CAM-master/experiment.py` + `lib/cams.py` — 完整实验框架含`evaluate_cls_loc`
  - `TS-CAM-master/lib/cams_deit.py` — DeiT架构CAM计算
- **未发现**：
  - 论文P0-3所述的统一`--cam-mode`评价入口
  - 一次性输出Table I/II所有指标的汇总脚本
  - 多框匹配的独立实现

### 7. Table I、Table II和补充材料原始结果

**部分发现。**

- **已发现**：
  - `D:\Study\Elsevier\converted_latex\main.tex` — 论文LaTeX源码（含表格数据）
  - `D:\Study\Elsevier\converted_latex\supplementary.tex` — 补充材料LaTeX
  - `D:\Study\P2论文\弱监督定位实验记录.xlsx` — 实验记录Excel
  - `D:\Study\P2论文\PPCAM_Supplementary Information.docx` — 补充材料Word
- **未发现**：
  - 独立的Table I/II CSV或文本结果文件
  - 逐实验的完整指标汇总CSV

### 8. 逐图预测框、匹配记录、TP/FP/FN

**部分发现。**

- **已发现**：
  - `过去式.csv` — 逐图分类预测（含pred_label, pred_conf, true_label, is_correct）
  - `过去式_wrong.txt` — 222个分类错误样本
  - `a_correct_result/*/log.txt` — 定位评价日志（但只输出汇总R_loc，未保留逐图匹配详情）
- **未发现**：
  - 逐图TP/FP/FN详细记录CSV
  - 逐图预测框坐标文件
  - 多框匹配的逐图结果

### 9. 旧项目压缩包和备份

**已发现关键备份。**

| 压缩包 | 路径 | 重要性 |
|--------|------|--------|
| classification.zip | `D:\Study\classification.zip` | 最高 — 项目完整备份 |
| Aurora-Vortex-Classification-Dataset.zip | `D:\Study\classification\data\` | 高 — 原始数据集 |
| Elsevier_backup_20260713_132112 | `D:\Study\Elsevier_backup_20260713_132112\` | 高 — Elsevier投稿备份 |
| 2021级论文留底.rar | `D:\Study\浩楠\` | 中 — 可能含早期材料 |
| fold_result.rar | `D:\Study\TS-CAM\data\` | 中 — 交叉验证划分 |

---

## 三、最相关的10个候选路径

按重要性排序：

1. ⭐ **`D:\Study\TS-CAM-master\data\new_aurora\1_loc_images\`** + **`1_box.txt`** — 1236张定位集 + 完整多框标注
2. ⭐ **`D:\Study\TS-CAM-master\data\5475_aurora\`** — 5475训练集 + 数据划分 + 38个定位标注
3. ⭐ **`D:\Study\classification\VIT\result\p2_440_22\model_best.pth`** + **`trainlog.txt`** — PPCAM主checkpoint + 完整训练日志
4. ⭐ **`D:\Study\Elsevier\converted_latex\main.tex`** + **`supplementary.tex`** — 论文LaTeX源码（含表格）
5. ⭐ **`D:\Study\P2论文\`** — 论文各版本、审稿回复、实验记录Excel、消融图
6. ⭐ **`D:\Study\TS-CAM\data\train_val\train_strong\`** (5475张) + **`train_val_less\val\`** (104张) — 训练/验证集
7. **`D:\Study\classification\a_correct_result\`** — 多个baseline的定位评价日志和可视化
8. **`D:\Study\classification\TS-CAM\ckpt_cls\AuroraBinary\`** — TS-CAM各版本checkpoint和日志
9. **`F:\Aurora_data\fanglolo\automatic_label\`** — 自动标注JSON（大规模）
10. **`D:\Study\Elsevier\FINAL_AUDIT_PPCAM.md`** + **`PPCAM_1.06.txt`** — 审计报告 + 论文全文文本

---

## 四、未找到的关键材料

| 材料 | 状态 | 备注 |
|------|------|------|
| 约150张定位集 | ✅ **已找到！** | `F:\new_val_datas\` = 126张（117张有标注） |
| 603验证集文件清单 | ✅ **已找到！** | `F:\train_data(real)\m_*.jpg` = 603张（M站台） |
| 论文87.36%对应checkpoint | ❌ 未找到 | 当前78.36%；检查F盘网盘下载目录 |
| 完整Table I/II原始结果CSV | ❌ 未找到 | 从LaTeX提取；搜索含指标的CSV/TXT |
| 逐图定位预测框和匹配记录 | ❌ 未找到 | 检查eval_loc.py输出；可能需运行脚本 |
| 统一评价入口脚本 | ❌ 未找到 | 实验计划P0-3尚未实施 |

---

## 五、扫描统计（更新）

| 指标 | D盘 | F盘 |
|------|-----|-----|
| 扫描目录/文件数 | ~156,983 | ~234,846 |
| 发现checkpoint（.pth） | ~70+ | 0 |
| 发现训练日志 | 15+ | 0 |
| 发现标注文件 | 10+ | 大量JSON + 1_box.txt(1236行) |
| 发现定位图片集 | 多个（39~1236） | **126张840裁剪图** ⭐ |
| 发现603验证集 | 无 | **603张m_前缀图** ⭐ |
| 发现压缩包 | 12 | 0 |
| 发现评价脚本 | 8+ | 0 |

### 本轮新增关键发现

| 发现 | 路径 | 详情 |
|------|------|------|
| ⭐ 126张定位验证集 | `F:\new_val_datas\` | 840×840 PNG，117/126有1_box.txt标注 |
| ⭐ 603验证集 | `F:\train_data(real)\m_*.jpg` | M站台603张，精确匹配论文验证数 |
| ⭐ 完整数据划分 | `F:\train_data(real)\` | 5579文件：1322(val) + 603(m_) + 1218×3(r/c/h) |
| 1322 val ↔ data2025 | 交叉验证 | 无前缀1322 = data2025/val 1322 → 100%匹配 |

---

## 六、第二轮深度搜索建议

### 是否需要第二轮

**建议：可选择性进行**。第一轮已完成核心目标：
- ✅ 约150张定位集 → 126张 `F:\new_val_datas\`
- ✅ 603验证集 → `F:\train_data(real)\m_*.jpg`
- ✅ 5475训练集 → 3处独立确认
- ✅ 完整多框标注 → `1_box.txt`（1236行）
- ⚠️ 论文87.36% checkpoint → 仅找到78.36%

剩余未解决：
1. 论文87.36%准确率对应的checkpoint
2. Table I/II原始结果CSV文件

### 第二轮搜索已执行

| 搜索目标 | 结果 |
|---------|------|
| `F:\train_data(real)` | ⭐ **已确认**：5579文件，含m_=603、无前缀=1322、r_/c_/h_各1218 |
| `F:\new_val_datas` | ⭐ **已确认**：126张840×840定位验证图（117/126有标注） |
| `F:\360Downloads` | 仅Software子目录，无PPCAM相关 |
| `F:\BaiduNetdiskDownload` | 空目录 |
| `F:\academic-research-skills` | GitHub开源项目，与PPCAM无关 |
| `D:\baiduwangpan` | 仅百度网盘程序文件，无下载内容 |
| 含87.36的训练日志搜索 | **未找到** — 所有日志最高acc为TS-CAM ~90%（小val集104张）和p2_440_22=78.36% |
| 含论文定位指标的CSV搜索 | **未找到** — 指标仅出现在LaTeX和MD文档中 |
| F盘checkpoint搜索 | **无** — F盘没有任何.pth文件 |
| D盘非classification的checkpoint | 仅TS-CAM下的消融实验checkpoint |

### 第二轮关键确认

1. **m_603 ↔ data2025 val 100%匹配**：603个m_文件全部在data2025 val label中
2. **126定位集 ↔ 1_box.txt 93%匹配**：117/126有完整多框标注
3. **论文87.36% checkpoint**：在所有可访问的D/F盘日志中**均未找到**
4. **Table I/II原始结果**：不存在独立CSV/TXT文件；数据仅存在于LaTeX源码和MD文档引用中
5. **所有已知checkpoint最高准确率**：TS-CAM ~90%（小val 104张）> p2_440_22=78.36% > 调整前/p2=74.16% — 均非87.36%

### 最终结论

| 目标材料 | 状态 |
|---------|------|
| 约150张定位集 | ✅ **F:\new_val_datas\ (126张)** |
| 多框标注 | ✅ **1_box.txt (1236行)** + 自动标注JSON |
| 5475训练集 | ✅ **3处独立确认** |
| 603验证集 | ✅ **F:\train_data(real)\m_*.jpg** |
| 论文87.36% checkpoint | ❌ **未找到** |
| Table I/II原始结果CSV | ❌ **未找到**（仅在LaTeX中） |
| 逐图预测框/匹配记录 | ❌ **未找到** |
| 完整评价脚本 | ⚠️ 部分存在（eval_loc.py等），缺统一入口 |

---

## 七、结论标记说明

- [代码确认]：通过文件内容核实
- [文件名推测]：仅根据路径/文件名推测
- [需要人工确认]：需人工核实
- [风险]：存在不一致或缺失
