# 涡旋判读思路 → Qwen3-VL 蒸馏包 v1

把"人怎么判断一张全天空图里有没有涡旋"这件事，拆成 **4 个可逐条核查的视觉谓词**，
再把它接到你现有的 AuroraAlign-ECPR 管线上。

## 0. 一句话回答

**能，但要分三层，且顺序不能反：**

| 层 | 做法 | 成本 | 现在能不能做 |
|---|---|---|---|
| L1 提示词 / 知识 | 把"卷曲 / 暗缝 / 暗核 / 射线"变成**先打分再比较**的 checklist | 0 训练 | ✅ 本包已给 |
| L2 排序信号 | 用谓词和 → `curl_grade`（0–4）作为 ECPR 的排序目标 | 0 训练 | ✅ 本包已给 |
| L3 权重 | LoRA SFT 4B，让它直接输出谓词向量 | 需 48G 卡 | ⏸ 建议 L1/L2 有增益后再做 |

**不建议一上来就 L3。** 你自己在 `configs/distillation.yaml` 里写的 gate 是
"Gate 1/2 failed; no localization gain to distill" —— 在排序轴还没定义清楚之前，
拿它去训权重，只会把"按亮度猜"学得更牢。

## 1. 诊断：为什么 v2 教师排序失败

现有 `teacher_prompts.py` 让模型回答"哪个区域更像 localized hook / curl / fold / arc return"。
问题不在于提示词写得不好，而在于**这个问句本身不可判**：

1. **排序轴和标签轴不一致。** `task004.md` 明确说正类框可以是 Hook / Curl / Fold / Arc Return。
   既然 fold 也算正类，那"哪个更像涡旋"这个问法就没有唯一答案 —— 两个折角都可以是正类。
2. **没有可核查的量。** "更像卷曲"是整体印象，4B 只能用亮度、大小、居中程度去凑。
   你自己在 v2 提示里已经写了 "Do not choose a region merely because it is brighter"，
   但**没有给它替代的判据**，所以它只能照旧。
3. **缺一个"折 ≠ 卷"的对照。** 这是本次判读两张图时最关键的发现：
   `c_N20031223G031401` 和 `c_N20031219G033143` 的**局部几何几乎一样**（都是一个回折 + 一个暗区），
   但前者是单层折角，后者是两层对折。**只看"有没有回折"分不开，看"带内有没有暗缝"才分得开。**

## 2. 交付物

```
aurora_reasoning_distill_v1/
├─ rubric_v1.json             # 4 谓词 + 聚合规则 + 易混案例 + 可操作文本（中英）
├─ teacher_prompt_v3.py       # 新 mode: checklist / checklist_knowledge；v2 五模式逐字保留（整文件可替换）
├─ examples_calibration.jsonl # 2 例逐图 + 1 例现成成对样本（含谓词向量）
├─ validate_contract.py       # 合同校验 + winner_mismatch 审计（纯标准库）
├─ build_assets.py            # 由 rubric 生成下面两个模型侧资产（纯标准库）
├─ texts_operational_v1.csv   # 10 条可操作文本，27 列与 text_manifest.csv 完全一致，独立臂
├─ run_config_checklist.yaml  # checklist 臂的运行参数 + 两条 gate
├─ _test_teacher.jsonl        # 5 行夹具：正常/tie/自相矛盾/截断/缺 pred
├─ figures/
│  ├─ algorithm_flow.png      # 算法流程图（1760×2500，可直接进论文/汇报）
│  ├─ algorithm_flow.mmd      # 同一张图的 Mermaid 源，便于改节点/重排
│  └─ draw_flow.py            # 流程图渲染脚本（纯 Pillow，坐标写死，可复跑）
├─ run/                       # ← 本机实跑（RTX 2060 6 GB），结果与脚本
│  ├─ LOCAL_RUN_REPORT.md     # 环境、耗时、全部数字、局限
│  ├─ embed_run2.py           # Embedding-2B：4 crop × 13 文本
│  ├─ teacher_run.py          # 4B 教师：v3 checklist vs v2 evidence
│  ├─ emb_result.json         # 相似度矩阵 + margin
│  ├─ teacher_result*.json    # 两次 4B 运行的逐字输出与合同检查
│  └─ fig_local_run.png       # 汇总图
└─ README.md
```

`build_assets.py` 会把 CSV 的表头与 `AuroraAlign-ECPR/data/manifests/text_manifest.csv`
逐列比对（27 列，含 BOM 处理），不等就退出——避免拼错列名后静默污染 text bank。
10 条文本全部 `include_in_embedding_baseline=False`，所以原有 112 条基线不受影响，
RQ3 可以干净地比较"专业描述 vs 可操作谓词"。

## 3. 四个谓词（判读思路的核心）

| ID | 谓词 | 判什么 | 通过 | 不通过 |
|---|---|---|---|---|
| P1 | **绕行** wrap | 亮带中线是否绕同一中心累计转过 ≥180° | 真绕行 | 折角、台阶、交叉 |
| P2 | **内部暗缝** seam | 亮带**内部**是否夹一条沿带暗线，两端被亮辐射包住 | 两层幕叠置 | 暗湾从带外切进来 |
| P3 | **暗核** core | 卷曲中心是否辐射亏缺、被亮臂包住 ≥180° | 被包住 | 开敞暗区、两弧之间的空隙 |
| P4 | **射线束** rays | 折点上方是否有扇形细条纹 | 有方向性 | 弥散增亮 |

`curl_grade = P1+P2+P3+P4`；成对比较时**先比分，分同再比 P2**（P2 最难伪造）。

**这个 rubric 与你的标注约定是兼容的，不是替代：**
- `is_target`（P1≥1 或 P2=1，或 P3=1 且明显折返）→ 对应你现有 fold/arc-return 正类，用于**定位**；
- `curl_grade` → 用于**排序**。

分开这两层，ECPR 才有可优化的目标。

## 4. 集成（最小改动，3 步）

`teacher_prompt_v3.py` 是 `src/prompts/teacher_prompts.py` 的**整文件替换版**：
5 个 v2 mode 的提示词逐字保留（已用脚本比对，`neutral/evidence/knowledge/wrong_knowledge/direct` 全部 IDENTICAL），
另加 `checklist` / `checklist_knowledge`。所以不必维护两套提示词，A/B 混合跑时只 import 一个模块。

```python
# 1) 新增 mode，不动旧 mode
from teacher_prompt_v3 import prompt_for
prompt = prompt_for("checklist")          # 或 "checklist_knowledge" + scientific_texts

# 2) `pair_parser.parse_response` 不用改：它只校验 REQUIRED 子集，
#    新增的 "pred" 键会原样进入 teacher.jsonl，可离线审计。

# 3) max_new_tokens: 160 -> 220
#    checklist JSON 比 v2 长约 40-60 token；160 会被截断，而你的 parser 规定截断=FAILURE。
```

### 4.1 一条必须两边一致的规则

`winner_mismatch` 只有在\"审计函数\"和\"提示词里的聚合规则\"完全一致时才有意义，
否则它测的是两个文件的差异，不是模型的行为。本包把这条规则固定在两处（`teacher_prompt_v3.derived_winner`
与 `validate_contract.derived_winner`，selftest 会对 3^4×3^4×3 = 全部谓词组合做一致性穷举）：

1. `visibility in {poor, low}` → `uncertain`（可视性差时不做硬判）；
2. 任一图 **-1 的个数 ≥ 3**（"mostly -1"）→ `uncertain`，**不把 -1 当 0 参与求和**；
3. 否则比 `P1+P2+P3+P4` 中 1 的个数；
4. 平手时比 **P2（内部暗缝）**——四条判据里最不容易伪造的一条；
5. 仍平手 → `tie`。

`-1` 单独存在是有意的：模型\"看不清\"和\"看清了但没有\"是两种不同的证据状态。
如果把它们混成 0，checklist 会给低对比度 patch 一个假的低分，排序就被系统性带偏。

`_test_teacher.jsonl` 是一个 5 行的小夹具（1 正常 / 1 tie / 1 自报与谓词矛盾 / 1 截断 / 1 缺 pred），
用来验证 `validate_contract.py` 真能抓出这三类问题：跑出来应是 `contract-valid 2/5`、`winner_mismatch 1/5`。

## 5. A/B 协议（复用你现有的五折，不新增数据）

- 臂：`evidence`（v2）vs `checklist`（v3）vs `checklist_knowledge`（v3+112 文本）
- 同样的 pairs、同样的 fold、同样的 `pair_parser`、同样的 seed
- 指标：
  1. **pair accuracy**（对人工标注框的偏好正确率）——主指标
  2. **order consistency**（A/B 交换后一致性）——checklist 应当**显著提升**这一项，因为它把判断变成了可加和的量
  3. **winner_mismatch**（`validate_contract.py` 给出）——模型自报 winner 与谓词和推出的 winner 的不一致率。**这是"它到底有没有在用 checklist"的直接证据**；若 >20%，说明提示词还要收紧，不要去训学生
  4. tie 率——checklist 如果退化成大量 tie，说明谓词太难判，需放宽 P1 的 180° 阈值到 120°

预期（可被推翻）：checklist 的 pair accuracy 提升有限，但 **order consistency 与 hard-pair 子集**会明显改善。
如果 order consistency 也不动，说明 4B 在这种低对比度小图上根本分辨不出暗缝 —— 那就该走 L3 或换 patch 表征，而不是继续调提示词。

## 6. 泄漏警告（必须处理）

`examples_calibration.jsonl` 里的两张图在数据集里：

```
data/杨卓强审核/image/train/002/c_N20031219G033143.jpg
data/杨卓强审核/image/train/002/c_N20031223G031401.jpg
```

它们属于 **train**，但 `fixed_splits.csv` 里查不到（当前 150 正类清单不含它们）。
若要把这两个例子当 few-shot：

- 只能在**该折的 train 侧**使用；
- 若它们后来被并入正类清单，必须从评测折剔除，否则就是泄漏。

建议做法：不要把这 2 例硬编码进 system prompt，而是**按折自动挑 few-shot** ——
在 train 侧按 `curl_grade` 各挑 1 个高分和 1 个低分样本，形态类型尽量不同。

## 7. L3：真要往 4B 里"蒸馏权重"时

前置条件：L1/L2 的 order consistency 有提升，且 `winner_mismatch < 20%`。

- 数据：每条 = (crop A, crop B, 谓词向量 A, 谓词向量 B, winner)。
  用本包 `derived_winner` 生成标签，**不要用模型自己的 winner 当标签**（否则是在蒸馏它自己的偏见）。
- 规模：150 正类 × 每图 4 个候选 → 约 600 对；一轮足够（数据量小，2–3 epoch 就会过拟合）。
- 超参：LoRA r=16, alpha=32, 只挂语言层, lr=1e-4, bs=1, 图像短边 320（控制 vision token）,
  输出长度 ≤220, bf16。
- 目标格式：直接监督 `{"pred":...,"winner":...,"evidence":...}`，**只对 JSON 部分算 loss**。
- 评估：仍用五折 + `validate_contract.py`；同时报告"谓词级 F1"，否则无法区分
  "学会了格式"和"学会了看暗缝"。

## 8. 不做什么

- 不虚构任何指标；本包只提供判据与协议，不含训练结果。
- 不改你已锁定的 `protocol_v2`、不动 `fixed_splits.csv`、不重写 112 条文本（新增 5 条可操作文本作为**独立臂**，与原 112 条分开报告）。
- 不把"亮度/居中/复杂度"作为证据写进任何提示词。

---

### 附：两张图的判读记录（本包谓词向量的出处）

| | `c_N20031219G033143` | `c_N20031223G031401` |
|---|---|---|
| 人工标注框（output_latest R1） | `(165,231,224,267)` | `(94,258,178,305)` |
| 我的框 | `(158,203,302,302)` | `(88,238,200,302)` |
| P1 绕行 | 1（约 150–180°，边界） | 0（约 30–40°） |
| P2 内部暗缝 | 1（`(215,242)` 约 15×10 px） | 0（暗湾开敞） |
| P3 暗核 | 1（半包围） | 0 |
| P4 射线束 | 1 | 0 |
| `curl_grade` | **4** | **0** |
| 判读 | 卷曲型涡旋 | 折叠/剪切弧 |
| 与 `model_is_vortex`（=uncertain）的关系 | 可上调为 curl_strong | 可下调为 fold_only |

两张图的局部几何高度相似（都是"回折 + 暗区"），**唯一的分界是 P2/P3**。
这正是应该教给教师模型的那一条。
