from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\write_report_phase0.py")
s = p.read_text(encoding="utf-8")
bad = '''f"{fmt(float(ad["class_fisher_ratio_mean"].iloc[0]),1)}"'''
good = '''f"{fmt(float(ad['class_fisher_ratio_mean'].iloc[0]),1)}"'''
assert bad in s
s = s.replace(bad, good, 1)
p.write_text(s, encoding="utf-8")
print("ok")
