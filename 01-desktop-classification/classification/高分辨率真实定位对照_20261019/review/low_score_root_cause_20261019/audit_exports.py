"""Actual per-PDF MiKTeX font calls and final image/export invariants."""
import json,os,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose as d
from PIL import Image
from pypdf import PdfReader
import xml.etree.ElementTree as ET

fig=d.HERE/'figures_v2'
env=dict(os.environ)
env['PATH']=os.pathsep.join(p for p in env.get('PATH','').split(os.pathsep) if Path(p).is_dir())
pdffonts=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe')
assert pdffonts.is_file()
items=[]
for pdf in sorted(fig.glob('*.pdf')):
    process=subprocess.run([str(pdffonts),str(pdf)],env=env,capture_output=True)
    stdout=process.stdout.decode('utf-8',errors='replace');stderr=process.stderr.decode('utf-8',errors='replace')
    (d.HERE/(pdf.stem+'_pdffonts_stdout.txt')).write_text(stdout,encoding='utf-8')
    (d.HERE/(pdf.stem+'_pdffonts_stderr.txt')).write_text(stderr,encoding='utf-8')
    assert process.returncode==0,(pdf,process.returncode,stderr)
    assert 'Type 3' not in stdout and 'Type3' not in stdout
    fonts=[]
    doc=PdfReader(str(pdf));assert len(doc.pages)==1
    for name,fontref in doc.pages[0]['/Resources']['/Font'].items():
        font=fontref.get_object();assert str(font['/Subtype'])!='/Type3'
        descendants=font.get('/DescendantFonts',[font])
        for child in descendants:
            child=child.get_object()
            descriptor=child['/FontDescriptor'].get_object()
            assert any(k in descriptor for k in ('/FontFile','/FontFile2','/FontFile3'))
        fonts.append(dict(name=str(name),subtype=str(font['/Subtype']),embedded=True))
    png=pdf.with_suffix('.png');gray=pdf.with_name(pdf.stem+'_grayscale.png');svg=pdf.with_suffix('.svg')
    with Image.open(png) as im,Image.open(gray) as gm:
        assert im.size==gm.size and min(im.info['dpi'])>299 and min(gm.info['dpi'])>299
        size=im.size
    vector=ET.parse(svg);assert vector.getroot().tag.endswith('svg')
    items.append(dict(stem=pdf.stem,pdf=d.a.entry(pdf),png=d.a.entry(png),grayscale=d.a.entry(gray),svg=d.a.entry(svg),
        pdffonts_exit_code=process.returncode,pdffonts_stdout=d.a.entry(d.HERE/(pdf.stem+'_pdffonts_stdout.txt')),
        pdffonts_stderr=d.a.entry(d.HERE/(pdf.stem+'_pdffonts_stderr.txt')),fonts=fonts,
        no_type3=True,png_dimensions=list(size),actual_visual_review_separate=True))
assert len(items)==4
d.write(d.HERE/'export_audit_v2.json',dict(status='PASS_LOCAL_EXPORT_AND_ACTUAL_PDFFONTS',figures=items,
    exports=16,no_type3=True,all_fonts_embedded=True,executable=d.a.entry(pdffonts),
    note='Actual MiKTeX stderr retained separately. This is export QA, not independent scientific review.'))
print(json.dumps(dict(figures=4,exports=16,actual_MiKTeX_calls=4,no_type3=True),ensure_ascii=False))
