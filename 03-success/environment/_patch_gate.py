from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")

old_gate = s[s.index('         md_table([\n             ["Gate 0 \u6570\u636e\u4e0e\u57fa\u7ebf"'):s.index('         "",\n         "## 1. \u5173\u952e\u6570\u5b57\\n",')]
new_gate = '''         md_table([
             ["Gate 0 数据与基线", "通过（见 `Baseline_Audit.md`）"],
             ["Gate 1 文本语义贡献", "**不成立**：科学文本 vs 极简/随机/打乱，事件级 ΔIoU 均 ≈ 0 且 95% CI 含 0（见 §2 H1）"],
             ["Gate 2 局部跨模态适配", "**部分成立**：vs 冻结 Qwen 稳健（" + ctext(C, "C1_frozen_vs_aurora") + "）；vs 2K 参数视觉分类器不显著（" + ctext(C, "C2_visual_vs_dual") + "）"],
             ["Gate 3 拒检", "**方向一致但不显著**：FPR −0.046（4/5 折下降），但定位未显著改善（" + ctext(C, "C4_hard_vs_none") + "）"],
             ["Gate 4 文本条件框精化", "**不成立**：text(+0.000) < visual(+0.008) < 纯几何(+0.032)，纯几何最强 → 框精化主要利用数据集先验"],
             ["Gate 5 数据效率", "**不成立**：10%→100% 训练事件的曲线基本平坦（见 `Data_Efficiency_Report.md`）"],
         ], ["Gate", "判定"]),
'''
s = s.replace(old_gate, new_gate, 1)
p.write_text(s, encoding="utf-8")
print("ok")
