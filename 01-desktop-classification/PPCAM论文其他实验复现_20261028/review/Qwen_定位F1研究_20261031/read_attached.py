import json,hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'pdf_deps'))
import fitz
sys.stdout.reconfigure(encoding='utf-8')
out=Path(__file__).resolve().parent/'attached_paper';out.mkdir(exist_ok=True)
p=Path('C:/Users/DeepLearningGroup/Desktop/Self-Enhanced Image Clustering with Cross-Modal Semantic Consistency.pdf')
d=fitz.open(p)
pages=[x.get_text(sort=True) for x in d]
for i,t in enumerate(pages): (out/f'page_{i+1:02d}.txt').write_text(t,encoding='utf-8')
(out/'full_text.txt').write_text('\n\n'.join(f'===PAGE {i+1}===\n{t}' for i,t in enumerate(pages)),encoding='utf-8')
for n in [1,2,3,4,5]:
 if n<=len(d):d[n-1].get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(str(out/f'page_{n:02d}.png'))
v={'source':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'pages':len(d),'metadata':d.metadata,'characters_per_page':[len(x) for x in pages]}
(out/'source_receipt.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(v,ensure_ascii=False));print('\n'.join(pages[:5]))
