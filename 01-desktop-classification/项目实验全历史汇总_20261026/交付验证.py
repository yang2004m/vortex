"""Delivery checks: portable export, chronological rows, provenance and inert rendering. No GPU."""
from pathlib import Path
import ast,csv,datetime,hashlib,importlib.util,json,re,shutil,subprocess,sys,tempfile
from html.parser import HTMLParser
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parent
source=ROOT/'实验历史查看器.py'
spec=importlib.util.spec_from_file_location('history_viewer_delivery',source)
v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
d=v.load();checks=[]
def check(name,condition):
    if not condition:raise AssertionError(name)
    checks.append(name)
check('155_unique_rows',len(d['rows'])==155 and len({r['id'] for r in d['rows']})==155)
days=[r['chronology'][:10] for r in d['rows'] if r['chronology']!='日期未确认']
check('chronological_dates',days==sorted(days))
check('all_rows_have_hashed_sources',all(r['sources'] and all(re.fullmatch('[0-9a-f]{64}',s['sha256']) for s in r['sources']) for r in d['rows']))
rr={r['id']:r for r in d['rows']}
check('unknown_not_zero',rr['L06']['counts']=={} and rr['O26-MDB']['counts']['amp_skips']==0)
check('current_B_real_counts',rr['O26-MDB']['counts']['optimizer_successful']==1200 and rr['O26-MDB']['counts']['generations']==92 and rr['O26-MDB']['counts']['development_forwards']==92)
check('cancelled_A_not_B',rr['O26-MDABC-A']['counts']['optimizer_successful']==200 and rr['O26-MDABC-B']['counts']['optimizer_successful']==0)
check('uncertain_starts_retained',rr['O25-4800']['counts']['uncertain_starts']==1 and rr['O26-MDABC-A']['counts']['uncertain_starts']==1)
check('selective_failed_attempt_retained',rr['O25-SELFAIL']['counts']['optimizer_successful']==64 and rr['O25-SELFAIL']['counts']['amp_skips']==1)
check('new_bridge_not_run',rr['O26-P1']['counts']['optimizer_successful']==0 and rr['O26-PCAP']['counts']['optimizer_successful']==0)
tree=ast.parse(source.read_text(encoding='utf-8'))
imports=set()
for n in ast.walk(tree):
    if isinstance(n,ast.Import):imports.update(a.name.split('.')[0] for a in n.names)
    if isinstance(n,ast.ImportFrom):imports.add((n.module or '').split('.')[0])
check('standard_library_only',not imports.intersection({'torch','transformers','peft','numpy','pandas','requests','subprocess'}))

# Copy only the single delivered program; it must not need the curator or sidecar.
testbase=ROOT/'验证材料';testbase.mkdir(exist_ok=True)
isolated=Path(tempfile.mkdtemp(prefix='single_file_',dir=testbase)).resolve()
check('temp_output_is_separate',isolated!=ROOT and isolated.parent==testbase.resolve())
standalone=isolated/'history.py';shutil.copyfile(source,standalone)
check('only_one_file_before_run',[p.name for p in isolated.iterdir()]==['history.py'])
proc=subprocess.run([sys.executable,str(standalone)],capture_output=True)
check('single_file_portable_export',proc.returncode==0)
with (isolated/'实验与方案_时间总表.csv').open(encoding='utf-8-sig',newline='') as f:table=list(csv.reader(f))
check('csv_155_records_23_fields',len(table)==156 and all(len(r)==23 for r in table))
check('csv_ids_match_catalog',[r[1] for r in table[1:]]==[r['id'] for r in d['rows']])
check('csv_bom',(isolated/'实验与方案_时间总表.csv').read_bytes().startswith(b'\xef\xbb\xbf'))
rec=json.loads((isolated/'导出收据.json').read_text(encoding='utf-8'))
check('export_receipt_all_outputs_match',all(v.sha(x['path'])==x['sha256'] for x in rec['outputs']))

class Parser(HTMLParser):
    def __init__(self):super().__init__();self.scripts=[];self.tags=[];self.in_script=False;self.current='';self.attrs={}
    def handle_starttag(self,t,a):
        self.tags.append((t,dict(a)))
        if t=='script':self.in_script=True;self.current='';self.attrs=dict(a)
    def handle_data(self,s):
        if self.in_script:self.current+=s
    def handle_endtag(self,t):
        if t=='script' and self.in_script:self.scripts.append((self.attrs,self.current));self.in_script=False
p=Parser();p.feed((isolated/'项目全历史查看.html').read_text(encoding='utf-8'))
check('inert_embedded_catalog_155',len(p.scripts)==2 and len(json.loads(p.scripts[0][1])['rows'])==155)
check('no_remote_script_or_styles',not any((t=='script' and a.get('src')) or (t=='link' and a.get('href','').startswith('http')) for t,a in p.tags))
evil=json.loads(json.dumps(d));evil['rows'][0]['conclusion']='</script><img src=x onerror=alert(1)>  =SUM(1,2)'
ep=Parser();ep.feed(v.html(evil))
check('archive_text_cannot_break_script',len(ep.scripts)==2 and not any(t=='img' for t,a in ep.tags) and json.loads(ep.scripts[0][1])['rows'][0]['conclusion']==evil['rows'][0]['conclusion'])
check('CSV_formula_text_escape',all(v.safe(x).startswith("'") for x in ['=SUM(1,2)','  =1+1','+cmd','-2+3','@x','\t=1']))
check('unknown_counts_preserved',v.text(None)=='未核定／不适用')
text=(isolated/'项目全历史详细报告.md').read_text(encoding='utf-8')
check('155_detailed_entries',len(re.findall(r'^### \d{3}．',text,flags=re.M))==155)
verify=json.loads((ROOT/'来源文件核对.json').read_text(encoding='utf-8'))
check('429_static_source_SHA_match',verify['counts']=={'match':429})
receipt=dict(state='PASS',time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,record_count=155,source_files_verified=429,isolated_single_file_test_directory=str(isolated),program_sha256=v.sha(source),new_model_updates=0,new_model_generations=0,new_correctness_scoring=False,browser_visual_test='NOT_PERFORMED: in-app browser blocks file: URL protocol; no workaround attempted',scope='Portable CLI/export/schema/static rendering and provenance only; not a model audit or browser visual acceptance')
(ROOT/'交付验证.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'state':'PASS','checks':len(checks),'standalone_directory':str(isolated)},ensure_ascii=False))
