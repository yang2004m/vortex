from pathlib import Path
import json,sys,hashlib,datetime,shutil
p=Path(sys.argv[1]);now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(q,x):q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
b=json.loads((p/'binding.json').read_text(encoding='utf-8'))
for x in b['files']:assert sha(p/x['path'])==x['sha256']
a=json.loads((p/'review/numeric_audit.json').read_text(encoding='utf-8'));assert a['state']=='local_numeric_audit_pass'
r=json.loads((p/'review/evaluation_recovery.json').read_text(encoding='utf-8'));assert r['original_evaluation_exit_code']==1 and r['new_generation_for_recovery']==0
plot=p/'results/two_registered_cases_comparison_v2.png'
visual={'state':'actual_visual_review_pass','reviewer':'same root assistant; not independent','actual_views':[{'path':str(p/'results/two_registered_cases_comparison.png'),'observed':'Viewed original1760x1040. Same source scale and cases; raw flat tuple omitted under strict parser, which was transparent in text but weak for visual comparison. Preserved this file; created v2 display-only normalization.'},{'path':str(plot),'sha256':sha(plot),'observed':['Actually opened full1760x1040 v2. Same original images and scale across all four columns. Green existing GT overlays are aligned in every model column.','First row: orange raw box covers long bright arc; cyan SFT box is smaller and closer on the right but offset/up-right versus green; magenta dedicated box closely overlaps green. IoU annotations .044/.328/.807 agree with saved numeric values.','Second row: raw prediction remains empty; cyan SFT box marks lower-right bright feature away from both existing targets; magenta dedicated model gives two boxes overlapping the existing pair.','Headers, image names, scores, color explanations and format-only display annotation are legible; no obvious clipping. No successful replacement case was selected.']}],'scientific_publication_gray_font_audit_claimed':False,'time_utc':now}
dump(p/'review/visual_observations.json',visual)
report=p/'试验报告.md';txt=report.read_text(encoding='utf-8');txt=txt.replace('raw_predictions.json和predictions/','review/recovered_raw_predictions.json和results/predictions/')
txt+='\n\n## 最终本地验收\n\n191项冻结文件重新验签通过；180步/720训练样本、78原始生成记录、39图45框、3个final严格adapter键集及全部指标已本地复核。恢复过程增加优化器更新0、generate0。两个预先登记病例对照图v1与v2均已实际打开，v2显示原始单四元组的透明格式解释，保留v1。仅此2个合成对照视图，不声称全量图审、出版级彩灰字体流程或独立P2。\n\n本轮有界试验已停止，无新训练待自动启动；原pipeline的失败receipt保持不变。最终状态见review/local_acceptance.json，复现文件见reproduction_manifest.json。\n'
report.write_text(txt,encoding='utf-8')
accept={'state':'bounded_SFT_trial_complete_with_disclosed_terminal_guard_failure_and_separate_local_recovery','date_local':'2026-10-23','source_binding_sha256':sha(p/'binding.json'),'bound_files_reverified':len(b['files']),'formal_optimizer_updates':180,'preflight_artificial_updates_all_attempts':6,'total_actual_optimizer_updates':186,'model_generation_calls':78,'recovery_optimizer_updates':0,'recovery_generation_calls':0,'local_numeric_audit_pass':True,'actual_diagnostic_views_opened':2,'two_original_hard_cases_still_not_strictly_correct':True,'original_training_exit_code':0,'original_evaluation_exit_code':1,'original_driver_exit_code':1,'separate_mode_and_numeric_recovery_pass':True,'original_terminal_full_state_not_saved':True,'independent_P2':False,'entire_research_project_complete':False,'student_training_started':False,'automatic_next_round':False,'finished_utc':now,'report_sha256':sha(report),'comparison_v2_sha256':sha(plot)}
dump(p/'review/local_acceptance.json',accept);dump(p/'review/work_status.json',accept)
m=json.loads((p/'review/milestones.json').read_text(encoding='utf-8'));m['events'].append({'event':'trial_results_and_limitations_ready','utc':now,'raw_f1_with_format_normalization':0.024096385542168676,'sft_f1':0.6352941176470588,'dedicated_seed26_f1':0.7441860465116279,'sft_unique_gt':6,'all_results_preserved':True});dump(p/'review/milestones.json',m)
notes=p/'review/后续检查说明.md';notes.write_text(notes.read_text(encoding='utf-8')+'\n最新：本轮已完成并本地恢复复核，停止。原driver13906实际退出1，train exit0，eval78输出完整后末尾dtype字节校验exit1；不要重启！review/mode_transition_diagnostic.json与recovery_source_binding.json已验证仅80个bias的精确dtype转换，源code/data/binding未改。原始模型格式规范后F1 .0240964，SFT .6352941，旧448seed26 .7441860；互补目标6个。最初两图仍不合格。实际打开2对照视图，复现清单与报告已保存；不是独立P2，也不是整个项目完成。无授权自动追加训练或学生蒸馏。\n',encoding='utf-8')
files=[]
for folder in ['code','data','review','results','logs']:
 for q in sorted((p/folder).rglob('*')):
  if q.is_file() and '__pycache__' not in q.parts and q.suffix not in ['.pyc','.writing']:
   files.append({'path':q.relative_to(p).as_posix(),'bytes':q.stat().st_size,'sha256':sha(q)})
for q in [p/'binding.json',p/'protocol.json',p/'launch.json',report]:files.append({'path':q.relative_to(p).as_posix(),'bytes':q.stat().st_size,'sha256':sha(q)})
manifest={'schema':1,'purpose':'Reproduce/check this fixed local historical SFT feasibility trial; do not rerun driver in existing root or remove its duplicate-launch lock. Model assets/runtime reused read-only from prior D-root smoke test.','model_root':json.loads((p/'protocol.json').read_text(encoding='utf-8'))['model_path'],'model_revision':'ebb281ec70b05090aa6165b016eac8ec08e71b17','model_asset_manifest':str(Path(json.loads((p/'protocol.json').read_text(encoding='utf-8'))['source_smoke_root'])/'asset_manifest.json'),'runtime':'D:/classification/teacher smoke .venv; exact path in protocol.json','files':files,'actual_budget':{'formal_updates':180,'artificial_preflight_updates':6,'generation_calls':78,'recovery_generate_calls':0},'new_tree_bytes':sum(q.stat().st_size for q in p.rglob('*') if q.is_file()),'D_free_GiB':shutil.disk_usage(p).free/2**30,'limitation':'Original inference terminal snapshot missing; exact dtype mode transition was reconstructed in separate readonly audit, original exit1 preserved. Single historical one-seed internal CV, not independent new-event validation.'}
dump(p/'reproduction_manifest.json',manifest)
for x in files:assert sha(p/x['path'])==x['sha256']
print(json.dumps({'state':accept['state'],'deliverables_rehashed':len(files),'new_tree_GiB':manifest['new_tree_bytes']/2**30,'report':str(report)},ensure_ascii=True))
