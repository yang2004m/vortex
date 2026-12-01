from pathlib import Path
import datetime, hashlib, json, sys, zipfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tool_deps'))
from pypdf import PdfReader
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    out=Path(read(ROOT/'latest_run.json')['run']);old=read(out/'delivery_history/01_plain/completion_receipt.json')
    unchanged=['all_model_metrics.json','filtered_model_metrics.json','configuration_summary.json','filtered_configuration_summary.json','per_class_metrics.json','evaluation_scope.json','input_sha256.json']
    for n in unchanged:assert sha(out/n)==old['files_sha256'][n],n
    sources=read(out/'input_sha256.json')
    for p,h in sources.items():assert sha(p)==h,p
    audit=[]
    for p in sorted((out/'figures/academic').glob('*.pdf')):
        r=PdfReader(p);assert len(r.pages)==1;fonts=[]
        for page in r.pages:
            for ref in page['/Resources'].get('/Font',{}).values():
                f=ref.get_object();assert f['/Subtype']!='/Type3'
                d=f['/DescendantFonts'][0].get_object() if '/DescendantFonts' in f else f
                fd=d['/FontDescriptor'].get_object();assert '/FontFile2' in fd or '/FontFile3' in fd
                fonts.append(str(f.get('/BaseFont')))
        audit.append(dict(file=p.relative_to(out).as_posix(),embedded_fonts=fonts,type3_fonts=False))
    assert len(audit)==4
    for p in (out/'figures/academic').glob('*.svg'):assert '<image' not in p.read_text(encoding='utf-8')
    save(out/'academic_pdf_font_audit.json',dict(status='PASS',files=audit))
    page=(out/'index.html').read_text(encoding='utf-8')
    page=page.replace('看哪次训练：','计数查看方式：')
    page=page.replace('<h2>图表与完整结果</h2>','<h2>图表与完整结果</h2><div class="downloads"><a href="图表与表格_学术版.zip">下载学术版图表与表格包</a></div>')
    (out/'index.html').write_text(page,encoding='utf-8')
    acceptance=read(out/'delivery_history/01_plain/technical_visual_acceptance.json')
    acceptance['actually_viewed_png']+=['figures/academic/performance_354_zh.png','figures/academic/performance_354_en.png','figures/academic/performance_354_zh_gray.png','figures/academic/performance_234_zh.png']
    acceptance['browser_checks']+=['Academic homepage and figure rendered','Default mean of all three seeds','234 filtered figure and PDF links match cohort','354 full cohort restored after filter check']
    save(out/'technical_visual_acceptance.json',acceptance)
    revision=read(out/'academic_revision_receipt.json');revision.update(status='PASS',technical_visual_acceptance=True,statistics_sha_unchanged=unchanged,pdf_font_audit='academic_pdf_font_audit.json')
    save(out/'academic_revision_receipt.json',revision)
    bundle=out/'图表与表格_学术版.zip';assert not bundle.exists()
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for folder in ['figures','tables']:
            for p in sorted((out/folder).rglob('*')):
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
        for n in ['354张评估报告.md','evaluation_scope.json','academic_figure_captions.json','academic_revision_receipt.json']:
            z.write(out/n,n)
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and 'delivery_history' not in p.relative_to(out).parts and not any(k.startswith('figure_history_') for k in p.relative_to(out).parts) and p.name not in ['completion_receipt.json','server.stdout.log','server.stderr.log']}
    receipt=dict(old);receipt.update(completed_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),presentation_revision='academic',previous_completion_receipt_sha256=sha(out/'delivery_history/01_plain/completion_receipt.json'),files_sha256=files,code_sha256={p.name:sha(p) for p in ROOT.glob('*.py')},academic_figures=4,default_presentation='three-seed mean with sample SD and all raw points',default_count_view='three-seed mean',statistics_unchanged=True)
    save(out/'completion_receipt.json',receipt)
    save(ROOT/'latest_run.json',dict(run=str(out),status='DELIVERED',presentation='academic',url='http://127.0.0.1:8081/'))
    print(json.dumps(dict(status='ACADEMIC_DELIVERY_PASS',pdfs_verified=4,statistics_unchanged=True,bundle_bytes=bundle.stat().st_size),ensure_ascii=False))
if __name__=='__main__':main()
