# 不确定性与弃权消融

开发 Probe 的 30 张正图；所有方法在相同 Top-10 池内排序。

| 变体 | n | R@5@0.5 | Mean IoU |
|---|---|---|---|
| D8 | 30 | 0.4667 | 0.5355 |
| all_tie | 30 | 0.5000 | 0.5282 |
| decisive_only | 30 | 0.5000 | 0.5453 |
| uncertainty | 30 | 0.5000 | 0.5282 |
| consistent_only | 23 | 0.4783 | 0.5369 |
| inconsistent_only | 30 | 0.5000 | 0.5289 |

## 说明

- `all_tie` 把 tie 以 0.5 票计入；`decisive_only` 丢弃 tie；`uncertainty` 丢弃 uncertain；
- 顺序一致性变体因 Phase 3 的 pair key 未写入 order 表，未执行（如实报告）；
- 若 tie/uncertain 不改善，不能宣称“允许弃权提升有效判断质量”。