# 文本对比对分析

目标文本 = 正类、形态为 `spiral`/`curl`；干扰文本 = 负类、形态为 `smooth_arc`/`crossing`/`diffuse`。`hook_fold` 语义可能与 curl 重叠，**不作为负类**。

## 1. 余弦最接近的 20 对（最需要人工复核）

| 集合 | 目标 | 干扰 | cos | ||Δt|| | 目标形态 | 干扰形态 |
|---|---|---|---|---|---|---|
| T2 | T002 | T032 | 0.8039 | 0.6262 | spiral | smooth_arc |
| T1 | T001 | T031 | 0.7920 | 0.6450 | spiral | smooth_arc |
| T2 | T001 | T031 | 0.7920 | 0.6450 | spiral | smooth_arc |
| T2 | T006 | T051 | 0.7757 | 0.6698 | spiral | diffuse |
| T1 | T011 | T031 | 0.7757 | 0.6698 | curl | smooth_arc |
| T2 | T011 | T031 | 0.7757 | 0.6698 | curl | smooth_arc |
| T3_seed2 | T072 | T035 | 0.7681 | 0.6810 | spiral | smooth_arc |
| T3_seed0 | T003 | T042 | 0.7660 | 0.6841 | spiral | crossing |
| T3_seed0 | G_P05_visual | T037 | 0.7621 | 0.6898 | spiral | smooth_arc |
| T3_seed1 | G_P03_visual | T045 | 0.7594 | 0.6936 | spiral | crossing |
| T3_seed0 | T008 | T048 | 0.7521 | 0.7042 | spiral | crossing |
| T3_seed1 | T013 | T044 | 0.7493 | 0.7081 | curl | crossing |
| T3_seed1 | G_P12_visual | T040 | 0.7469 | 0.7115 | spiral | smooth_arc |
| T3_seed1 | G_P04_visual | T035 | 0.7453 | 0.7137 | spiral | smooth_arc |
| T3_seed0 | T015 | T031 | 0.7394 | 0.7220 | curl | smooth_arc |
| T2 | T072 | T077 | 0.7333 | 0.7303 | spiral | crossing |
| T3_seed2 | G_P06_visual | T045 | 0.7307 | 0.7339 | spiral | crossing |
| T3_seed2 | T013 | T051 | 0.7212 | 0.7467 | curl | diffuse |
| T3_seed0 | T073 | T032 | 0.7203 | 0.7480 | curl | smooth_arc |
| T3_seed1 | T072 | T052 | 0.7189 | 0.7498 | spiral | diffuse |

## 2. 逐集合统计

| 集合 | 对数 | 平均 cos | 平均 ||Δt|| | 高相似对数 |
|---|---|---|---|---|
| T1 | 2 | 0.7838 | 0.6574 | 0 |
| T2 | 11 | 0.7043 | 0.7618 | 0 |
| T3_seed0 | 11 | 0.6982 | 0.7734 | 0 |
| T3_seed1 | 11 | 0.6510 | 0.8249 | 0 |
| T3_seed2 | 11 | 0.6533 | 0.8255 | 0 |

## 3. 结论

- 全部 46 对中，目标与干扰的平均余弦为 0.6814，最大 0.8039；
- 若某对余弦 >0.90，说明冻结编码器几乎不区分目标/干扰，该对在结论中只能作为弱对比；
- 文本差分是否带来独立信息，必须与随机文本对（T3）和非语言原型（T4）比较后才能判断。

## 4. 产物

`data/text_pairs/T1.csv`、`T2.csv`、`T3_seed*.csv`、`text_pair_audit.csv`。