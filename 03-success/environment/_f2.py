from pathlib import Path
p = Path(r"D:\success\AuroraAlign-MSP\experiments\phase2_frozen_diagnostics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    hub_ids, hub_emb = region_embeddings(p)', '    hub_emb = region_embeddings(p)')
p.write_text(s, encoding="utf-8")
print("ok")
