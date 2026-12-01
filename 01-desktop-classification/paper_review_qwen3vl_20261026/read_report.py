from pathlib import Path
import sys,json,re,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import pymupdf

source=Path(sys.argv[1]);doc=pymupdf.open(source)
pages=[p.get_text(sort=True) for p in doc]
(ROOT/'extracted').mkdir(exist_ok=True)
(ROOT/'extracted/report.txt').write_text('\n\n'.join(f'=== PDF PAGE {i+1} ===\n'+t for i,t in enumerate(pages)),encoding='utf-8')
(ROOT/'extracted/pages.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf-8')
heads={}
for i,t in enumerate(pages):
    found=[name for name in ['Model Architecture','2.2 DeepStack','3.1 Training Recipe','3.2.4 Grounding and Counting','4.1 Training Recipe','4.5 Thinking with Images','5.12.2 DeepStack'] if name in re.sub(r'\s+',' ',t)]
    if found:heads[i+1]=found
receipt={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'pages':len(pages),'metadata':doc.metadata,'section_pages':heads,'text_extraction':'PyMuPDF, read-only original PDF'}
(ROOT/'extracted/pdf_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=True))
print(pages[0][:6500])
for number in sorted(set([3]+[k for k,v in heads.items() if any(x in v for x in ['3.2.4 Grounding and Counting','4.5 Thinking with Images'])])):
    doc[number-1].get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(ROOT/'extracted'/f'page_{number:02d}.png')
