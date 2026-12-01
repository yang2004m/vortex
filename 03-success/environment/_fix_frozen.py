from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\pipeline.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    if model.net.logit_scale is not None:
        params.append({"params": [model.net.logit_scale], "lr": spec.lr})''',
'''    if model.net.logit_scale is not None and spec.adapter != "frozen":
        params.append({"params": [model.net.logit_scale], "lr": spec.lr})''')
p.write_text(s, encoding="utf-8")
print("ok")
