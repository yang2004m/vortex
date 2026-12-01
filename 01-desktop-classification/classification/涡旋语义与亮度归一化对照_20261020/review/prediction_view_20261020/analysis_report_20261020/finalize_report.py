"""Final file/provenance audit and portable bundle after actual human-style visual QA."""
from pathlib import Path
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse, parse_qs
import csv, hashlib, json, platform, sys, zipfile
import matplotlib, numpy, scipy, PIL, markdown

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ent(p):return dict(path=str(Path(p).resolve()),sha256=sha(p),bytes=Path(p).stat().st_size)
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf-8')
source=read(OUT/'source_binding.json')
for e in source['inputs']+source['original_images']:assert sha(e['path'])==e['sha256'],e['path']
accept=read(ROOT/'review/local_screen_acceptance.json');manifest=read(accept['reproduction_manifest']['path'])
assert sha(accept['reproduction_manifest']['path'])==accept['reproduction_manifest']['sha256']
for e in manifest['files']:assert sha(e['path'])==e['sha256'],e['path']

class Page(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.images=[];self.h2=0;self.tables=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='a' and a.get('href'):self.links.append(a['href'])
        if tag=='img':self.images.append(a.get('src',''))
        if tag=='h2':self.h2+=1
        if tag=='table':self.tables+=1
p=Page();p.feed((OUT/'index.html').read_text('utf-8'))
assert (p.h2,p.tables,len(p.images))==(17,17,6),(p.h2,p.tables,len(p.images))
ids={it['id'] for it in read(OUT/'comparison_data.json')['items']}
assert len(ids)==39
for link in p.links+p.images:
    u=urlparse(link)
    if u.scheme or u.netloc or not u.path:continue
    target=(OUT/unquote(u.path)).resolve()
    if target.name not in {'report_bundle.zip','report_manifest.json','display_review.json'}:assert target.is_file(),link
    if target.name=='comparison.html' and u.query:assert parse_qs(u.query)['image'][0] in ids
assert '@@' not in (OUT/'涡旋极光定位阶段分析报告.md').read_text('utf-8')
assert len(list((OUT/'tables').glob('*.csv')))==13

review=dict(
    status='PASS_LOCAL_PRESENTATION_REVIEW',checked_utc=datetime.now(timezone.utc).isoformat(),
    scope='Detailed internal report and scientific comparisons from existing caches; no new training, model inference or annotation changes.',
    same_author=True,independent_P2=False,
    actual_final_scientific_views=6,
    figures=[
        dict(name='history_f1',views=['color','grayscale'],observation='All18 seed points and6 means are separated by horizontal offsets in the final revision; v4 mean74.81 is highest; full0-100F1 axis, labels, footnotes and legend visible. Shapes distinguish seeds in grayscale. A preliminary overlap between mean andseed42 was corrected and both final views reopened.'),
        dict(name='current_factorial',views=['color','grayscale'],observation='Both panel labels align; F1 values74.42/74.42/64.29/68.29 and all12 TP/FP/FN labels visible; same arm colors across panels; hatches preserve grayscale identity; no truncated data or legend overlap.'),
        dict(name='iou_sensitivity',views=['color','grayscale'],observation='All10 thresholds and4curves shown, markers and line types distinguish grayscale;0.5 main threshold annotated away from data; overlapping B00/B01 at0.5/0.6 is real equality, not omitted observations; yaxis and endpoint markers visible.')
    ],
    inherited_caseplates=dict(source=str(ROOT/'review/prediction_view_20261020/error_review_20261020/display_review.json'),all3copied_bytes_equal=True,previous_actual_case_views=34,new_expert_adjudication=False),
    browser=dict(browser='Codex in-app browser2',tab='14',report_url='http://127.0.0.1:7943/analysis_report_20261020/index.html',report_headings=17,report_tables=17,report_image_elements=6,comparison_options=39,comparison_panels_per_image=4,
                 actual_samples=['N20031228G060010: all4TP','N20051222G060220: B00rawcompatible.288677 andB01.244023; B10/B11TP; gray/rawtoggles checked','N20080128G173840: B00score.648668 maxIoU.399 FP1FN1','N20080120G055940: all4TP; scores andIoU match cached source'],all156panels_individually_visually_reviewed=False,report_to_prediction_link_checked=True),
    rendering_changes=['CollapsedTOC moved below title so findings appear first','Replaced Markdown nested inrawHTML details with validimage elements so all3caseplate pages render'],
    scientific_fonts='ActualMiKTeXpdffonts onall3exportedPDF; CIDTrueType, noType3. HTMLprint/PDFgeneration is user-controlled and not pre-exported or font-audited as a whole report.',
    final_scientific_files=[ent(x) for x in sorted((OUT/'figures').glob('*')) if x.suffix in ['.png','.pdf','.svg']])
save(OUT/'display_review.json',review)
fig=read(OUT/'figure_program_audit.json')
for f in fig['figures']:f['actual_visual_review_pending']=False
fig['actual_visual_review_pending']=False;fig['actual_visual_review']=ent(OUT/'display_review.json')
save(OUT/'figure_program_audit.json',fig)
checks=read(OUT/'numeric_report_checks.json');checks.update(rendering_pending=False,existing_inventoried_files_rehashed=len(manifest['files']),existing_inventoried_files_unchanged=True,html_tables=p.tables,html_image_elements=len(p.images),all_local_report_links_resolve=True)
save(OUT/'numeric_report_checks.json',checks)
(OUT/'README.txt').write_text('涡旋极光定位阶段分析报告\n\n先打开 analysis_report_20261020/index.html，可离线阅读。点击文件名进入comparison.html的39图四版本对照；相邻error_review_20261020目录保留全部计分错误图库。在线入口：http://127.0.0.1:7943/analysis_report_20261020/index.html\n\n正文16节、参考文献、3张对比图及13份CSV。全部预测来自原缓存，没有新训练、推理或GT变更。数字为历史39图45框内部日期OOF，非独立事件验证。报告与下一轮草案状态分开；新训练尚未启动。\n\nCSV含原图坐标与高精度分数，JSON含SHA来源。可填写baseline17_review_checklist.csv提出逐框意见，保留原文件副本；意见不自动覆盖GT。\n\nfigure PDFs是3张图的矢量导出，不是整篇报告PDF。浏览器可打印/另存PDF；整篇HTML打印的分页与字体没有预验收。\n\nreport_manifest不递归包含自身、zip、bundle_receipt或缓存。bundle_receipt在打包后记录压缩包SHA。\n','utf-8')
exclude={'report_manifest.json','report_bundle.zip','bundle_receipt.json'}
files=[q for q in sorted(OUT.rglob('*')) if q.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in q.relative_to(OUT).parts) and q.name not in exclude]
save(OUT/'report_manifest.json',dict(status='COMPLETE_READ_ONLY_INTERNAL_ANALYSIS_REPORT',created_utc=datetime.now(timezone.utc).isoformat(),scope='Report deliverable complete; not independent P2, deployment acceptance or whole-projectfinal.',new_model_forwards=0,new_optimizer_updates=0,old_data_models_labels_results_changed=False,current_numeric_audit=ent(ROOT/'review/screen_numeric_audit.json'),report_source_binding=ent(OUT/'source_binding.json'),report_checks=ent(OUT/'numeric_report_checks.json'),actual_visual_review=ent(OUT/'display_review.json'),scientific_PDF_fonts=ent(OUT/'figure_program_audit.json'),software=dict(python=sys.version,platform=platform.platform(),numpy=numpy.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,Pillow=PIL.__version__,markdown=markdown.__version__),files=[ent(q) for q in files],excludes=sorted(exclude)+['.mplconfig','__pycache__']))
gallery=ROOT/'review/prediction_view_20261020/error_review_20261020'
bundle=OUT/'report_bundle.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for q in files+[OUT/'report_manifest.json']:z.write(q,OUT.name+'/'+str(q.relative_to(OUT)))
    for q in sorted(gallery.iterdir()):
        if q.is_file():z.write(q,gallery.name+'/'+q.name)
with zipfile.ZipFile(bundle) as z:
    assert z.testzip() is None
    zip_entries=len(z.namelist())
save(OUT/'bundle_receipt.json',dict(bundle=ent(bundle),manifest=ent(OUT/'report_manifest.json'),entries=zip_entries,crc_check='PASS',offline_entry='analysis_report_20261020/index.html',includes_sibling_error_gallery=True))
for link in p.links+p.images:
    u=urlparse(link)
    if not u.scheme and not u.netloc and u.path:assert (OUT/unquote(u.path)).resolve().is_file(),link
print(json.dumps(dict(status='REPORT_COMPLETE',report=ent(OUT/'index.html'),markdown=ent(OUT/'涡旋极光定位阶段分析报告.md'),bundle=ent(bundle),CSV_files=13,scientific_figures=3,existing_inventory_files_unchanged=len(manifest['files']),new_model_forwards=0,new_optimizer_updates=0),ensure_ascii=False))
