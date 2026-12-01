from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,sys,urllib.request,zipfile,sqlite3
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from store import Store
now=datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
with urllib.request.urlopen('http://127.0.0.1:7953/api/bootstrap',timeout=5) as response:
 assert response.status==200;bootstrap=json.load(response)
assert bootstrap['project_id']=='aurora-evidence-20261025-v1' and not bootstrap['test_mode']
assert bootstrap['knowledge_preview_sha256']==sha(R/'data/knowledge_preview.json')
s=Store();counts=s.counts();assert counts['priority_total']==34 and len(s.records)==321
with s.connect() as db:formal_qa=db.execute("SELECT COUNT(*) FROM revisions WHERE annotation LIKE '%synthetic_qa_fixture%'").fetchone()[0]
assert formal_qa==0
checks=rd(R/'review/backend_test_receipt.json');assert checks['state']=='PASS' and checks['count']==26
qa=Store(R/'review/browser_qa_final_state',test_mode=True)
with qa.connect() as db:
 rows=[json.loads(x[0]) for x in db.execute('SELECT annotation FROM revisions')]
assert rows and all(x['annotation_origin']=='synthetic_qa_fixture' and not x['training_eligible'] and x['knowledge_preview_sha256']==bootstrap['knowledge_preview_sha256'] for x in rows)
knowledge=rd(R/'data/knowledge_preview.json')
assert knowledge['model_text_en'] in (R/'拟输入模型的知识与标注对照_v1.md').read_text(encoding='utf-8')
assert sha(Path(r'D:\classification\领域文本三组4800步对照_20261025\binding.json'))=='094aeefb26431a4e00bdf8796ce89425ced11d5217364aae5190207b388aa815'
automation=Path(r'C:\Users\DeepLearningGroup\.codex\automations\ppcam-1-2-4-5\automation.toml').read_text(encoding='utf-8')
assert 'status = "PAUSED"' in automation
manifest_files=[p for folder in ['code','web','data'] for p in (R/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]+[R/'project.json',R/'使用说明.md',R/'拟输入模型的知识与标注对照_v1.md',R/'启动形态标注.py',R/'打开形态标注.vbs']
manifest={'scope':'Annotation application release only; mutable human SQLite state is excluded','time':now,'files':[{'path':p.relative_to(R).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(manifest_files)]}
put(R/'review/release_manifest.json',manifest)
observations={'state':'PASS','time':now,'actual_browser_work':True,'qa_port':7954,'production_port':7953,'tested':['unmarked attributes cannot save','explicit uncertain values save in isolated QA only','refresh retains saved revision','mouse drag draws distractor region','mouse drag on corner resizes region','target and distractor kept separate in export','new knowledge text rendered exactly','knowledge version bound to saved annotation','save and next loads next unmarked case','export stays enabled after save and next','formal UI shows 0/34 initially and all evidence options blank'],'production_annotations_created_by_agent':0,'browser_test_annotations_are_synthetic':True,'screenshot':'review/标注页知识预览.jpg','screenshot_sha256':sha(R/'review/标注页知识预览.jpg'),'limitations':['No independent expert validation of the proposed knowledge or attributes','Prospective test pool still needs near-duplicate screening and new human boxes','No claim of model improvement; no new optimizer updates or generation']}
put(R/'review/browser_qa_receipt.json',observations)
work={'state':'ANNOTATION_PROGRAM_READY_EXPERIMENTS_PAUSED_BY_USER','time':now,'annotation_url':'http://127.0.0.1:7953/','annotation_server_pid':rd(R/'review/server_production_process.json')['server_pid'],'annotation_server_session':12847,'annotation_program_available_while_user_rests':True,'priority_images':34,'priority_positive_images':24,'priority_negative_images':10,'formal_annotation_counts_at_delivery':counts,'synthetic_fixture_records_in_formal_database':0,'knowledge_status':'draft_v1_for_human_understanding_and_review','knowledge_preview_sha256':bootstrap['knowledge_preview_sha256'],'new_optimizer_updates':0,'new_generations':0,'experiment_training_running':False,'automatic_followup':'PAUSED','automatic_training_on_save_or_export':False,'old4800_remains_cancelled':True,'resume_condition':'User rests, understands/reviews knowledge, completes requested manual evidence labels, then asks to continue; do not resume just because files changed','next_action':'Wait for human; no new experiments','backend_checks_passed':26,'actual_browser_qa':'PASS','release_manifest_sha256':sha(R/'review/release_manifest.json')}
put(R/'review/work_status.json',work);put(R/'review/delivery_receipt.json',work)
print(json.dumps({'state':work['state'],'url':work['annotation_url'],'priority_images':34,'backend_checks':26,'formal_qa_contamination':0,'formal_saved_images':counts['saved_images'],'new_optimizer_updates':0,'automatic_followup':'PAUSED','knowledge_preview':'draft_v1'},ensure_ascii=True))