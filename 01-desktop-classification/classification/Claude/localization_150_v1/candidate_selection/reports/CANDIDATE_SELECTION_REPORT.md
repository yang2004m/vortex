# PPCAM 定位评价集候选图片选择报告

## Candidate Selection Report — 150-Image Localization Evaluation Set

**生成日期**: 2026-07-16
**生成会话**: Claude (只读审计 + 候选整理)
**并行会话**: Codex 独立执行 PILOT-39-SMOKE 定位流程测试

---

## 1. 视觉能力声明

**本 Claude 会话终端不具备直接查看和理解图片内容的能力。**

- `Read` 工具对 JPEG 文件返回 `[Unsupported Image]`
- 无法判断涡旋结构、旋转中心、弯曲程度等视觉特征
- **`visual_category` 字段在所有 manifest 中均为空**，需由用户人工填写
- **`manual_vortex_visible`、`manual_difficulty`、`manual_include`、`manual_reason`、`review_status` 字段均为空**，保留给用户

本报告中所有关于涡旋可见性的判断均为**缺失值**，候选池仅基于：
- 图像质量指标（亮度、对比度、模糊度、曝光）
- 来源角色（val 优先于 train）
- 事件和时间多样性

---

## 2. 扫描范围

### 实际扫描的目录

| 目录 | 文件数 | 说明 |
|------|--------|------|
| `data/Aurora/image/` | 5,475 | 全量图片池，含 c_/r_/h_/m_/无前缀 五种版本 |
| `data/Aurora/loc_test/` | 39 | 现有定位测试集（独立事件池，与 image/ 零重叠） |
| `data/Aurora/train/` | 4,380 | 训练集目录（按类别分 0/1 子目录） |
| `data/Aurora/val/` | 1,095 | 验证集目录（按类别分 0/1 子目录） |
| `data/实验需要的照片/` | 5 | 额外实验图片（均在 train/val 中） |

### 未扫描的目录

以下目录在 D:\Study\classification 中存在但非候选来源：
- `data/Aurora-tscam/` — Aurora 的镜像副本
- `data/Aurora-tscam调整后/` — 90 样本类别重标注版本
- `data/Aurora-Vortex-Classification-Dataset/` — 与 Aurora-tscam SHA256 相同
- `data/cat_dog/` — 不相关（猫狗分类数据集）
- F:\ 盘外部数据 — 未纳入本次扫描

---

## 3. 候选来源分布

### 3.1 图片池基本结构

```
data/Aurora/image/ (5,475 文件)
├── 1,218 唯一基础时间戳 (canonical base events)
├── 每个 base event 平均 4.5 个台站版本
│   ├── c_: 1,218  (Churchill 台站)
│   ├── r_: 1,218  (Rankin Inlet 台站)
│   ├── h_: 1,218  (Hall Beach 台站)
│   ├── none: 1,218 (无台站前缀)
│   └── m_: 603   (Mould Bay 台站，仅有 603 个事件)
```

### 3.2 按 source_role 分布

| source_role | 文件数 | 唯一 base event 数 | 说明 |
|-------------|--------|-------------------|------|
| `val` | 1,095 | ~1,095 base events | 验证集（每个 base event 通常有 1 个 val 版本） |
| `train` | 4,380 | ~1,218 base events | 训练集（覆盖全部 base events） |
| `unused_raw` | **0** | **0** | **项目内无未使用图片** |
| `loc_test_existing` | 39 | 39 | 现有定位测试集（独立事件池） |

### 3.3 关键发现

1. **项目内不存在 unused_raw 图片**：所有 5,475 张图片均在 train.txt 或 val.txt 中有对应条目。
2. **loc_test(39) 与 image/ 池零重叠**：39 张定位测试图的基础时间戳与 image/ 中任何图片都不相同，是完全独立的事件样本。
3. **val/train 共享 base events**：1,218 个 base events 中有 1,217 个至少有一个台站版本在 train 中。
4. **仅有 1 个 base event 是 val 专属**（其所有前缀版本均仅在 val.txt 中）。

### 3.4 是否足以从 val 选 111 张

**是。** val 池有 1,095 张图片（来自 1,095 个不同 base events），足以支持选择 111 张新定位测试图。无需使用 train 图片即可完成目标。

---

## 4. 去重与分组结果

### 4.1 SHA256 精确去重

- **0 组 SHA256 重复**：所有 5,475 张图片均为唯一文件，即使同一 base event 的不同台站版本也有不同像素内容。

### 4.2 Canonical Frame Grouping（基础时间戳分组）

- 1,218 个 canonical frame groups
- 每个 group 包含 3-5 个台站版本（c_, r_, h_, none, 部分含 m_）
- 每个 group 保留 1 个代表候选（优先选无前缀版）

### 4.3 Event Grouping（时间相邻事件分组）

- **456 个事件组**
- 分组规则：同日期内 ≤ 10 分钟间隔的连续帧
- 事件类型分布：
  - isolated (单帧): 34
  - small_burst (2-5帧): 963 帧
  - medium_burst (6-20帧): 172 帧
  - large_burst (>20帧): 49 帧

### 4.4 排除情况

- 排除连续近似帧：通过 base event 去重实现（1,218 个 base events 从 5,475 张图片中选出）
- 排除劣质图片：18 张（见下文 5.2）
- 同一 base event 的多台站版本最多保留 1 个代表

---

## 5. 候选池统计

### 5.1 Pool A: clear_candidates（清晰候选池）

| 指标 | 值 |
|------|-----|
| 候选数 | **219** |
| 来源 | 100% val (219/219) |
| 覆盖日期数 | 120 |
| 覆盖事件组数 | 187 |
| 质量范围 | 中等到高（基于亮度/对比度/模糊度指标） |

选取策略：
1. 从每个事件组选 1 张最高质量 val 图片（187 张）
2. 补充日期多样性至每个日期 ≤3 张（32 张）

### 5.2 Pool B: balanced_candidates（平衡候选池）

| 指标 | 值 |
|------|-----|
| 候选数 | **150** |
| 来源 | val: 42, train: 108 |
| 覆盖日期数 | 63 |
| 覆盖事件组数 | 86（其中 47 个未在 Pool A 中） |
| 与 Pool A 不重复 | 是（完全独立的事件组/图片） |

选取策略：
1. Pool A 未覆盖的事件组中选 val 图片（1 张）
2. 扩展至剩余 val 图片（41 张）
3. 填充至 150 张使用 train 图片（108 张）

### 5.3 排除图片（excluded_quality）

| 指标 | 值 |
|------|-----|
| 排除数 | **18** |
| 排除原因 | 见下方 |

| 排除原因 | 数量 | 代表图片 |
|----------|------|---------|
| 极暗 + 极模糊 + 严重欠曝 | 2 | C00812, C00813 (N20080130G0215xx) |
| 极模糊 + 严重欠曝 | 7 | C00586, C01155-C01159 (N20091125G0102xx) |
| 仅极模糊 | 4 | C01001, C01063, C01166, C01167 |
| 仅严重欠曝 (>70%) | 2 | C00484, C00485 |
| 极模糊 + 欠曝 | 3 | C00400, C00401, C00482, C00483 |

---

## 6. 关键偏差与风险

（详见 `SELECTION_BIAS_WARNING.md`）

---

## 7. 推荐的 clear/medium/hard 比例

由于不具备图像视觉能力，以下为**基于文献和实践的建议**，非基于实际视觉判断：

| 难度级别 | 推荐比例 | 推荐数量(111张) | 说明 |
|----------|---------|----------------|------|
| clear（清晰涡旋） | 40-50% | 44-56 | 作为基准测试，确保评价有稳定信号 |
| medium（中等难度） | 30-35% | 33-39 | 代表典型应用场景 |
| hard_annotatable（困难） | 15-25% | 17-28 | 测试标注一致性和算法鲁棒性 |

**此比例需在人工视觉审查后调整。**

---

## 8. 判断来源说明

### 由图像质量指标（非视觉）判断

| 判断项 | 方法 |
|--------|------|
| mean_brightness | PIL 灰度图全局均值 |
| contrast | PIL 灰度图像素值标准差 |
| blur_score | Laplacian 梯度幅值方差（高=锐利） |
| underexposed_ratio | 像素值 < 10 的比例 |
| overexposed_ratio | 像素值 > 245 的比例 |
| source_role | 基于 train.txt/val.txt 条目匹配 |
| event_group | 基于文件名时间戳解析 |
| canonical_frame_group | 基于去除台站前缀后的 base 文件名 |
| SHA256 | hashlib.sha256 文件哈希 |
| 劣质排除 | 多指标组合判断（暗+模糊+欠曝） |

### 需用户人工判断

| 字段 | 说明 |
|------|------|
| visual_category | clear / medium / hard_annotatable / ambiguous / no_vortex / bad_quality |
| visual_reason | 人工判断涡旋可见性的理由 |
| manual_vortex_visible | 是/否 |
| manual_difficulty | easy / medium / hard |
| manual_include | 是/否/可能 |
| manual_reason | 人工纳入/排除理由 |
| review_status | pending → reviewed → approved / rejected |

### 未执行的操作

- ❌ 未运行任何模型推理（CAM/SAF/PSA）
- ❌ 未在联系表上叠加注意力图或预测框
- ❌ 未修改任何原图
- ❌ 未复制候选图片到正式数据集目录
- ❌ 未开始 LabelImg 标注
- ❌ 未提交 Git
- ❌ 未确定最终 111 张

---

## 9. 生成文件清单

```
Claude/localization_150_v1/candidate_selection/
├── manifests/
│   ├── existing_39_manifest.csv          (39 rows)
│   ├── clear_candidate_pool.csv          (219 rows)
│   ├── balanced_candidate_pool.csv       (150 rows)
│   ├── all_candidate_pool.csv            (1,218 rows)
│   ├── excluded_quality.csv              (18 rows)
│   └── event_groups.csv                  (456 rows)
├── contact_sheets/
│   ├── existing_39/                      (3 pages × 16 imgs)
│   ├── clear_candidates/                 (14 pages × 16 imgs)
│   ├── balanced_candidates/              (10 pages × 16 imgs)
│   └── excluded_quality/                 (2 pages × 16 imgs)
├── reports/
│   ├── CANDIDATE_SELECTION_REPORT.md     (本文件)
│   └── SELECTION_BIAS_WARNING.md
└── temporary/
    ├── build_inventory.py
    ├── compute_hashes_quality.py
    ├── build_manifests.py
    ├── analyze_quality.py
    ├── fix_excluded.py
    ├── generate_contact_sheets.py
    ├── candidate_pool_raw.json
    ├── existing_39_inventory.json
    ├── pool_inventory.json
    ├── loc_test_inventory.json
    └── duplicates.json
```

---

## 10. 下一步行动（需用户操作）

1. **人工视觉审查**：翻阅联系表，填写每张图片的 `visual_category`
2. **确定 clear/medium/hard 比例**：基于审查结果调整
3. **从 Pool A 和 Pool B 中选出 111 张**：优先 Pool A，Pool B 补充多样性
4. **验证选择**：确保 111 张覆盖不同日期、事件、台站
5. **标注**：使用 LabelImg 为 111 张标注矩形外接框
6. **合并**：39 (existing) + 111 (new) = 150 张定位评价集
