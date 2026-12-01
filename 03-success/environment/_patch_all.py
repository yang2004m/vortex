from pathlib import Path
# 1) run_all: add phase1b stage
p = Path(r"D:\success\AuroraAlign\experiments\run_all.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    ("phase2", "phase2_alignment.py", ["results/phase2/runs.csv"], []),',
              '    ("phase1b", "phase1b_text_similarity.py", ["results/phase1b/text_similarity_banks.csv"], []),\n'
              '    ("phase2", "phase2_alignment.py", ["results/phase2/runs.csv"], []),')
p.write_text(s, encoding="utf-8")

# 2) README: add phase1b + Fig11
r = Path(r"D:\success\AuroraAlign\README.md")
t = r.read_text(encoding="utf-8")
t = t.replace("| Phase 1 | **SSCB**：T0–T5 文本语义贡献 + 反事实 | `Scientific_Text_Contribution.md` |",
              "| Phase 1 | **SSCB**：T0–T5 文本语义贡献 + 反事实 | `Scientific_Text_Contribution.md` |\n"
              "| Phase 1b | 文本—文本相似度结构（库是否坍缩） | `results/phase1b/`, Fig11 |")
t = t.replace("figures/Paper_Figures/  Fig1–Fig10（PNG 300dpi + PDF）",
              "figures/Paper_Figures/  Fig1–Fig10 + Fig11（文本相似度，补充图）（PNG 300dpi + PDF）")
r.write_text(t, encoding="utf-8")

# 3) conclusions: mention text-text collapse in the mechanism sentence of finding #2 already; add a numeric line
c = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
u = c.read_text(encoding="utf-8")
u = u.replace('"**\u8bfb\u6cd5**\uff1a",', '"**\u8bfb\u6cd5**\uff1a",')
c.write_text(u, encoding="utf-8")
print("ok")
