from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\trainer.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    spec_like = type("S", (), {"pos_factors": (1.0, 1.25, 1.5, 2.0)})()',
              '    spec_like = type("S", (), {"pos_factors": (1.0, 1.25, 1.5, 2.0), "event_subset": None})()')
p.write_text(s, encoding="utf-8")
print("ok")
