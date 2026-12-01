# V2 Sample Construction（跨模态区域训练样本）

## 1. 区域来源与标签规则

| 角色 | 来源 | 数量 | 标签 | 是否用于训练 |
|---|---|---|---|---|
| positive | 150 个人工确认框 × 4 档上下文 (1.0/1.25/1.5/2.0) | 600 | human-confirmed box | 是 |
| negative | 204 张非涡旋整图的随机裁剪 | 204 | directory label (inheritable) | 是 |
| ignore | 150 张涡旋图像的随机裁剪（未核验区域） | 150 | IGNORE | 否 |

**关键规则**：涡旋图像中未被标注的区域一律为 `ignore`，既不当正样本也不当负样本——这满足了“漏标风险区域不得视为非涡旋”的要求。

## 2. 划分

沿用事件级（日期组）60/20/20 划分；同一图像的所有上下文扩展共享同一 split，因此不会出现同一目标同时出现在训练与测试的情况。

| pack | split | 数量 | 其中困难负样本 |
|---|---|---|---|
| ign | test | 30 | 0 |
| ign | train | 90 | 0 |
| ign | val | 30 | 0 |
| neg | test | 41 | 22 |
| neg | train | 122 | 55 |
| neg | val | 41 | 25 |
| pos | test | 120 | 0 |
| pos | train | 360 | 0 |
| pos | val | 120 | 0 |

## 3. 困难负样本（Phase 4 的监督来源）

在**可靠的** 204 个负区域中，按原始 Qwen 语义分数 `cos(E,c_V)−cos(E,c_N)` 取最高的 50%（阈值 -0.0315），共 102 个。它们仍是“非涡旋整图”的子区域，标签可信。

另有 29 个**未核验**区域（涡旋图的随机裁剪）语义分数很高，只记录供分析，**不参与训练**。

## 4. 几何监督（Phase 6）

- 有 q_g ≥ 0.20 且卷绕特征有效的区域：235 / 954。
- 正则化目标为卷绕连贯度 `winding_M2 = coverage²·|W|`，并按 q_g 加权；
- 几何不可靠（q_g < 0.20）的区域**不参与**几何正则项，避免用噪声监督。

## 5. 产物

- `data/regions/regions.csv`：每行含 region_id、image_id、label、role、factor、crop_xyxy、gt_box_xyxy、image_path、source_file、split、fold、date_group、provenance、几何特征与 hard_negative 标记；
- 对比实验里所有方法共用这份表，因此候选集合与标签完全一致。