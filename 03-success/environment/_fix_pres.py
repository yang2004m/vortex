from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\pipeline.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''                lp = ((r["h"] - l2(z)) ** 2).sum(dim=-1).mean()''',
'''                zt = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                lp = ((r["h"] - zt) ** 2).sum(dim=-1).mean()''')
p.write_text(s, encoding="utf-8")
print("ok")
