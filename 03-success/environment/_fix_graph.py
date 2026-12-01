from pathlib import Path
# 1) SPData carries the raw description strings
p = Path(r"D:\success\AuroraAlign-SP\src\sp\pipeline.py")
s = p.read_text(encoding="utf-8")
s = s.replace("from sp.common import AURORA, l2  # noqa: E402",
              "from sp.common import AURORA, bank_texts, l2  # noqa: E402")
s = s.replace('''        self.texts = {k: (l2(v[0]), l2(v[1])) for k, v in self.hub.texts.items()}''',
'''        self.texts = {k: (l2(v[0]), l2(v[1])) for k, v in self.hub.texts.items()}
        # raw description strings, needed to build the auditable relation graph
        self.raw = {}
        for k in list(self.hub.texts):
            try:
                self.raw[k] = bank_texts(k)
            except Exception:
                self.raw[k] = ([], [])''')
s = s.replace('''    graph = build_graph([f"pos_{i}" for i in range(len(p))] + [f"neg_{i}" for i in range(len(n))])''',
'''    rp, rn = data.raw.get(bank, ([], []))
    if len(rp) != len(p) or len(rn) != len(n):
        rp = [f"pos_{i}" for i in range(len(p))]
        rn = [f"neg_{i}" for i in range(len(n))]
    graph = build_graph(list(rp) + list(rn))''')
p.write_text(s, encoding="utf-8")

# 2) phase2 audit uses the raw texts too
q = Path(r"D:\success\AuroraAlign-SP\experiments\phase2_preservation.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''    p_txt, n_txt = data.texts["T0"]
    graph = build_graph([f"pos_{i}" for i in range(len(p_txt))] + [f"neg_{i}" for i in range(len(n_txt))])''',
'''    rp, rn = data.raw["T0"]
    graph = build_graph(list(rp) + list(rn))''')
q.write_text(t, encoding="utf-8")
print("ok")
