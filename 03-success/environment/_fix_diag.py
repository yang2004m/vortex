from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\diagnostics.py")
s = p.read_text(encoding="utf-8")
old = '''    v = S[np.isfinite(S)]
    if v.size == 0:
        return {}'''
new = '''    v = S[np.isfinite(S)]
    if v.size == 0:
        # a single vector (or a 1x1 bank): fall back to the full matrix so the
        # diagonal self-similarity is used instead of an empty distribution
        S2 = A @ (B if B is not None else A).T
        v = S2[np.isfinite(S2)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"),
                "max": float("nan"), "q05": float("nan"), "q25": float("nan"),
                "q50": float("nan"), "q75": float("nan"), "q95": float("nan")}'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("ok")
