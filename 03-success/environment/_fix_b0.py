from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\pipeline.py")
s = p.read_text(encoding="utf-8")
old = '''    def eval_bundle(self, model: SPModel, proto, tp, tn, device="cpu") -> Dict:
        return {"kind": "model", "model": model.net, "proto": proto, "device": device,
                "codes": (tp.to(device), tn.to(device))}'''
new = '''    def eval_bundle(self, model: SPModel, proto, tp, tn, device="cpu") -> Dict:
        if getattr(model, "adapter", "") == "frozen":
            # the upstream frozen baseline scores with a *raw* logsumexp (no temperature);
            # keep it identical so B0 is comparable with the earlier reports.
            return {"kind": "frozen", "codes": (tp.detach().cpu().numpy(), tn.detach().cpu().numpy())}
        return {"kind": "model", "model": model.net, "proto": proto, "device": device,
                "codes": (tp.to(device), tn.to(device))}'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("ok")
