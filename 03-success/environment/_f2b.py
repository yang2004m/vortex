from pathlib import Path
p = Path(r"D:\success\AuroraAlign-MSP\experiments\phase2_frozen_diagnostics.py")
s = p.read_text(encoding="utf-8")
s = s.replace("""    for k, v in hub_emb.items():
        if k.startswith("pos_"):
            by_img[k.split("_")[1]] = v""",
"""    for k, v in hub_emb.items():
        if k.startswith("pos_") and k.endswith("_f1.0"):
            by_img[k[4:-5]] = v""")
p.write_text(s, encoding="utf-8")
print("ok")
