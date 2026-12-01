from pathlib import Path
# run_all stages
p = Path(r"D:\success\AuroraAlign\experiments\run_all.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    ("phase1b", "phase1b_text_similarity.py", ["results/phase1b/text_similarity_banks.csv"], []),',
              '    ("phase1b", "phase1b_text_similarity.py", ["results/phase1b/text_similarity_banks.csv"], []),\n'
              '    ("phase1c", "phase1c_text_similarity_matrix.py", ["results/phase1c/block_similarity.csv"], []),\n'
              '    ("phase1d", "phase1d_code_variants.py", ["results/phase1d/code_geometry_effect.csv"], []),')
p.write_text(s, encoding="utf-8")
# README rows
r = Path(r"D:\success\AuroraAlign\README.md")
t = r.read_text(encoding="utf-8")
t = t.replace("| Phase 1b | \u6587\u672c\u2014\u6587\u672c\u76f8\u4f3c\u5ea6\u7ed3\u6784\uff08\u5e93\u662f\u5426\u574d\u7f29\uff09 | `results/phase1b/`, Fig11 |",
              "| Phase 1b | \u6587\u672c\u2014\u6587\u672c\u76f8\u4f3c\u5ea6\u7ed3\u6784\uff08\u5e93\u662f\u5426\u574d\u7f29\uff09 | `results/phase1b/`, Fig11 |\n"
              "| Phase 1c | 120 \u6761\u63cf\u8ff0\u7edf\u4e00\u76f8\u4f3c\u5ea6\u77e9\u9635 + \u6587\u672c\u5206\u652f\u5bb9\u91cf | `results/phase1c/`, Fig12/13 |\n"
              "| Phase 1d | \u53bb\u574d\u7f29\u7801\uff08resid/centered/wdiff\uff09\u5bf9\u7167 | `results/phase1d/` |")
t = t.replace("figures/Paper_Figures/  Fig1\u2013Fig10 + Fig11\uff08\u6587\u672c\u76f8\u4f3c\u5ea6\uff0c\u8865\u5145\u56fe\uff09\uff08PNG 300dpi + PDF\uff09",
              "figures/Paper_Figures/  Fig1\u2013Fig10 + Fig11\u2013Fig13\uff08\u6587\u672c\u76f8\u4f3c\u5ea6/\u6587\u672c\u5206\u652f\u5bb9\u91cf\uff0c\u8865\u5145\u56fe\uff09\uff08PNG 300dpi + PDF\uff09")
r.write_text(t, encoding="utf-8")
print("ok")
