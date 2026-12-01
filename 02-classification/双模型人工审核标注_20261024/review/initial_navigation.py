from pathlib import Path
p=Path(__file__).resolve().parents[1]/"web/index.html"
s=p.read_text(encoding="utf-8-sig")
s=s.replace('<button id="prevBtn">','<button id="prevBtn" disabled>').replace('<button id="nextBtn">','<button id="nextBtn" disabled>')
p.write_text(s,encoding="utf-8")
