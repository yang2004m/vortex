from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\phase0d_epoch_dynamics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            bundle = {"kind": "model", "model": model, "proto": None, "device": "cpu",
                      "codes": (__import__("torch").tensor(tp), __import__("torch").tensor(tn))}''',
'''            import torch as _t
            dev = next(model.parameters()).device
            bundle = {"kind": "model", "model": model, "proto": None, "device": dev,
                      "codes": (_t.tensor(tp).to(dev), _t.tensor(tn).to(dev))}''')
p.write_text(s, encoding="utf-8")
print("ok")
