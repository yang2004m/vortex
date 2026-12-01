from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")
i = s.index("Gate 1 \u5224\u5b9a")
print(repr(s[i-40:i+420]))
