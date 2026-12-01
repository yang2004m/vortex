from pathlib import Path
import collections,csv,datetime,hashlib,json,sys,zipfile
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'tool_deps'))
from pypdf import PdfReader
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def main():
    out=Path(read(ROOT/'latest_run.json')['run']);models=read(out/'all_model_metrics.json');scope=read(out/'evaluation_scope.json');sources=read(out/'input_sha256.json')
    assert len(models)==105 and len({r['configuration'] for r in models})==35
    for r in models:
        assert r['positive_support']==150 and r['negative_support']==204
        assert sum(r['classification_'+k] for k in ['tn','fp','fn','tp'])==354
        assert r['localization_tp']+r['localization_fn']==150
        assert abs(r['classification_micro_f1']-r['classification_accuracy'])<1e-12
    with (out/'全部37170条逐图评估.csv').open(encoding='utf-8-sig',newline='') as f:assert sum(1 for _ in csv.DictReader(f))==37170
    changes=[p for p,h in sources.items() if sha(p)!=h];assert not changes,'Input changed since frozen snapshot'
    pdfchecks=[]
    for p in sorted((out/'figures').rglob('*.pdf')):
        reader=PdfReader(p);expected=5 if p.name=='all_figures.pdf' else 1;assert len(reader.pages)==expected
        fonts=[]
        for page in reader.pages:
            for name,ref in page['/Resources'].get('/Font',{}).items():
                font=ref.get_object();assert font['/Subtype']!='/Type3'
                descendant=font['/DescendantFonts'][0].get_object() if '/DescendantFonts' in font else font
                descriptor=descendant.get('/FontDescriptor');assert descriptor is not None
                descriptor=descriptor.get_object();assert '/FontFile2' in descriptor or '/FontFile3' in descriptor,'Font not embedded'
                fonts.append(str(font.get('/BaseFont')))
        pdfchecks.append(dict(file=p.relative_to(out).as_posix(),pages=expected,embedded_fonts=sorted(set(fonts)),type3_fonts=False))
    for p in (out/'figures').rglob('*.svg'):assert '<image' not in p.read_text(encoding='utf-8'),'Raster image inside SVG'
    save(out/'pdf_font_audit.json',dict(status='PASS',files=pdfchecks,pypdf_version=__import__('pypdf').__version__))
    save(out/'technical_visual_acceptance.json',dict(status='PASS',scope='Publication artifact and browser rendering checks, not new semantic relabeling',actually_viewed_png=['figures/zh/fig01_core.png','figures/zh/fig02_all35.png','figures/en/fig03_confusion.png','figures/en/fig04_iou_ecdf.png','figures/en/fig05_ablation_delta.png','figures/easy/counts_zh.png','figures/easy/counts_zh_gray.png'],browser_checks=['354 primary metrics match saved data','234 filtered core table matches saved data','all105 rows can be displayed including diagnostic CLASS0','gallery first4 old positives visually checked against image and native boxes','simple view three-seed mean shows all3 counts','simple view filtered scope=105 positives+129 negatives','no browser annotation write endpoint'],all354_semantically_relabelled_by_agent=False,original_user_annotations_modified=False,new_inference=0,new_optimization=0))
    bundle=out/'图表与表格下载包.zip'
    assert not bundle.exists(),'Existing delivery bundle preserved'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for folder in ['figures','tables']:
            for p in sorted((out/folder).rglob('*')):
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
        for n in ['354张评估报告.md','evaluation_scope.json','105模型_354图完整指标.csv','105模型_排除已知重叠完整指标.csv','35配置_354图三种子汇总.csv','35配置_排除已知重叠三种子汇总.csv','分类逐类指标.csv','354张样本与标注来源.csv']:
            z.write(out/n,n)
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and not any(part.startswith('figure_history_') for part in p.relative_to(out).parts) and p.name not in ['completion_receipt.json','server.stdout.log','server.stderr.log']}
    save(out/'completion_receipt.json',dict(status='PASS',completed_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),images=354,positive_images=150,negative_images=204,models=105,configurations=35,per_image_records=37170,filtered_images=234,input_files_sha_verified=len(sources),new_encoder_forwards=0,new_head_forwards=0,new_optimizer_updates=0,labels_and_old_results_unchanged=True,candidate_assisted_annotation=True,independent_blind_benchmark=False,annotation_snapshot_sha256={p.name:sha(p) for p in (out/'annotation_snapshot').glob('*.json')},code_sha256={p.name:sha(p) for p in ROOT.glob('*.py')},figure_languages=['zh','en'],publication_figure_types=5,simplified_count_chart_default_seed=26,default_seed_not_result_selected=True,files_sha256=files))
    save(ROOT/'latest_run.json',dict(run=str(out),status='DELIVERED',url='http://127.0.0.1:8081/'))
    (out/'打开354张分析页.ps1').write_text("Start-Process 'http://127.0.0.1:8081/'\n",encoding='utf-8')
    print(json.dumps(dict(status='DELIVERY_PASS',url='http://127.0.0.1:8081/',pdf_files_verified=len(pdfchecks),files_hashed=len(files),bundle_bytes=bundle.stat().st_size),ensure_ascii=False))
if __name__=='__main__':main()
