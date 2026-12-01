from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\diagnostics.py")
s = p.read_text(encoding="utf-8")
old = '''    # eigenvalues of the n x n Gram matrix (the non-zero spectrum is identical)
    G = X @ X.T
    ev = np.linalg.eigvalsh(G)'''
new = '''    # choose the cheaper side: for n >> d use the d x d covariance, otherwise the n x n Gram
    if X.shape[0] > X.shape[1]:
        C = (X.T @ X) / max(len(X) - 1, 1)
        ev = np.linalg.eigvalsh(C)
    else:
        ev = np.linalg.eigvalsh(X @ X.T)'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('def spectrum(M: np.ndarray, centre: bool = True) -> Dict[str, float]:',
              'def spectrum(M: np.ndarray, centre: bool = True, max_samples: int | None = None) -> Dict[str, float]:')
s = s.replace('''    X = M.astype(np.float64)
    if centre:''','''    X = M.astype(np.float64)
    if max_samples is not None and len(X) > max_samples:
        rng = np.random.default_rng(0)
        X = X[rng.choice(len(X), size=max_samples, replace=False)]
    if centre:''')
p.write_text(s, encoding="utf-8")

q = Path(r"D:\success\AuroraAlign-SP\experiments\phase0c_image_collapse.py")
t = q.read_text(encoding="utf-8")
t = t.replace("    cand_sp = spectrum(cand, centre=True)", "    cand_sp = spectrum(cand, centre=True, max_samples=20000)")
q.write_text(t, encoding="utf-8")
print("patched")
