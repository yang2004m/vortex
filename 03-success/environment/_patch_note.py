from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")
anchor = '''         "",
         "## \u9010\u7ea7\u589e\u91cf\\n",'''
add = '''         "",
         "说明：B4/B5 是 Phase 5 的框精化变体，表中的数值为**精化后**的结果，"
         "FPR 与 R@5@0.3 不对应（精化不改变候选排序），其前后对比见 `Text_Conditioned_Refinement.md`。",
         "",
         "## \u9010\u7ea7\u589e\u91cf\\n",'''
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8")
print("ok")
