from pathlib import Path
p=Path(r"D:\success\GeoAurora-VL\reports\Proposal_Refinement_Report.md")
t=p.read_text(encoding="utf-8")
note = """

## 8. 关于 E2 = E1 的说明

端到端表中 `E2_Fusion_fixed` 与 `E1_Geometry_fixed` 数值完全相同，原因是**验证集把线性融合的
语义权重 α 选为 0**（见 `results/phase3_fusion/fusion_selection_val.csv`），即融合退化为纯几何打分。
这不是代码错误，而是一个实验结论：在同一批候选上，加入语义分支不会提高验证集 Recall@5，
所以选择过程把语义分支的权重压到 0。因此本报告不再单独宣称“融合”的增益。

同样地，`E5_Hybrid_fusion` 与 `E1` 的差异仅来自候选集（混合候选），其 mean IoU 略低（0.4758 vs 0.4805），
说明加入几何候选反而稀释了固定窗口的精度。
"""
if "关于 E2 = E1" not in t:
    p.write_text(t + note, encoding="utf-8")
print("ok")
