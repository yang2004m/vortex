from pathlib import Path
p = Path(r"D:\success\AuroraAlign-MSP\experiments\phase0_audit.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    txt01 = pd.read_csv(p["text_bank_v01"])\n    txt02 = pd.read_csv(p["text_bank_v02"])',
              '    txt01 = pd.read_csv(p["codex_dir"] / "source_texts" / "v0.1_english.csv")\n'
              '    txt02 = pd.read_csv(p["codex_dir"] / "source_texts" / "v0.2_english.csv")')
p.write_text(s, encoding="utf-8")
print("ok")
