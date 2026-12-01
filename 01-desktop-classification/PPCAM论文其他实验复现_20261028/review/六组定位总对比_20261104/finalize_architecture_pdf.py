"""Record completed human-visible diagram QA and local source bindings."""
from pathlib import Path
import json,hashlib,datetime,sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.pdf_tools'))
import pymupdf
out=BASE/'六组架构图_PDF汇总'
pdf=out/'六组涡旋极光定位_架构与差异图册.pdf'
doc=pymupdf.open(pdf)
assert len(doc)==8
fonts=[]
for p in doc:
    assert len(p.get_images())==0,'Architecture PDF must remain vector'
    for f in p.get_fonts(full=True):
        if 'SimHei' in f[3]:
            assert doc.extract_font(f[0])[3],'Chinese font must be embedded'
            fonts.append(f[3])
assert fonts
methods=json.loads((BASE/'run_20261104_112943_997136/methods.json').read_text(encoding='utf-8'))
bindings={}
for m in methods:
    arm=Path(m['arm_path']);root=BASE.parent.parent/m['root']
    for p in [root/'config.json',root/'worker.py',root/'infer.py',root/'network.py',
              arm/'initialization.json',arm/'training_receipt.json',arm/'inference_receipt.json']:
        assert p.is_file(),p
        bindings[str(p)]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
(out/'架构来源绑定.json').write_text(json.dumps(bindings,ensure_ascii=False,indent=2),encoding='utf-8')
receipt=json.loads((out/'交付检查.json').read_text(encoding='utf-8'))
receipt.update(status='PASS',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 font_embedding_checked=True,raster_images_in_pdf=0,
 visual_review={'all_pages_montage_viewed':True,'full_size_pages_viewed':[6,8],
 'result':'PASS','checks':['Chinese text visible','Six unique methods covered','Stable module colors and legend',
 'Frozen encoder marked by dashed border','No overlapping text or clipped boxes observed',
 'A′/C′ correctly lack regression head','B synthetic localization supervision distinguished from Q class-only',
 'Training phases and final readout annotated'],'scope':'Diagram content and layout; no model accuracy claim'},
 source_files_bound=len(bindings))
(out/'交付检查.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':'PASS','pages':8,'source_files_bound':len(bindings),'bytes':pdf.stat().st_size}))
