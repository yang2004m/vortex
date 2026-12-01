from pathlib import Path
p=Path(__file__).resolve().parent/"audit_results.py"
s=p.read_text(encoding="utf-8-sig")
p.write_text('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))\n'+s,encoding="utf-8")
