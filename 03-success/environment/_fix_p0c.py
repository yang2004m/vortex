from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\src\sp\diagnostics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    ev = np.linalg.eigvalsh(G)
    ev = np.sort(np.clip(ev, 1e-12, None))[::-1]
    p = ev / ev.sum()''','''    ev = np.linalg.eigvalsh(G)
    ev = np.sort(np.clip(ev, 0, None))[::-1]
    # numerical floor: keep only eigenvalues above 1e-9 of the largest, so that a
    # large sample count (e.g. 82k windows) cannot inflate the entropy with noise
    floor = max(ev[0] * 1e-9, 1e-12) if ev.size else 1e-12
    ev = ev[ev > floor]
    if ev.size == 0:
        ev = np.array([1.0])
    p = ev / ev.sum()''')
p.write_text(s, encoding="utf-8")

q = Path(r"D:\success\AuroraAlign-SP\experiments\phase0c_image_collapse.py")
t = q.read_text(encoding="utf-8")
t = t.replace("from sp.common import AURORA, P, cfg, l2, logger, save_csv  # noqa: E402",
              "from scipy.special import logsumexp  # noqa: E402\n\nfrom sp.common import AURORA, P, cfg, l2, logger, save_csv  # noqa: E402")
t = t.replace("    s_gt = np.logsumexp(gt_z @ pos_t.T, axis=1) - np.logsumexp(gt_z @ neg_t.T, axis=1)\n    s_ng = np.logsumexp(ng_z @ pos_t.T, axis=1) - np.logsumexp(ng_z @ neg_t.T, axis=1)",
              "    s_gt = logsumexp(gt_z @ pos_t.T, axis=1) - logsumexp(gt_z @ neg_t.T, axis=1)\n    s_ng = logsumexp(ng_z @ pos_t.T, axis=1) - logsumexp(ng_z @ neg_t.T, axis=1)")
q.write_text(t, encoding="utf-8")
print("ok")
