from pathlib import Path
import sys,json,csv,hashlib,datetime,collections,shutil
p=Path(sys.argv[1]);obs_path=p/'review/visual_observations.json'
def read(q):return json.loads(q.read_text(encoding='utf-8'))
def dump(q,x):q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert obs_path.exists(),'Actual six visual observations must be saved first'
obs=read(obs_path);a=read(p/'review/numeric_audit.json');assert a['state']=='local_numeric_audit_pass';assert len(obs['cases'])==len(a['visual_paths'])==6
for r in obs['cases']:assert r['actually_opened'] and sha(Path(r['path']))==r['sha256']
for phase in ['training','evaluation','local_audit']:assert read(p/('results/'+phase+'_exit.json'))['exit_code']==0
replay=read(p/'review/replay_execution_audit.json');assert replay['total_actual_updates']==190 and replay['replay_loss_max_abs_difference']<=1e-6
b=read(p/'binding.json')
for r in b['files']:assert sha(p/r['path'])==r['sha256']
rows=read(p/'results/scored_predictions.json')['records'];sets={arm:{(r['id'],m['gt_index']) for r in rows if r['arm']==arm for m in r['matches']} for arm in ['uniform_sft60_reused','weighted_sft60']};u=sets['uniform_sft60_reused'];w=sets['weighted_sft60'];byid={r['id']:r for r in read(p/'data/legacy39.json')['records']}
changes=[]
for category,items in [('newly_matched_weighted',w-u),('lost_uniform_matches',u-w)]:
 for ident,j in sorted(items):changes.append({'category':category,'id':ident,'filename':Path(byid[ident]['path']).name,'gt_index':j,'fold':byid[ident]['fold']})
if changes:
 with (p/'results/changed_targets.csv').open('w',encoding='utf-8-sig',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(changes[0]));wr.writeheader();wr.writerows(changes)
counts={arm:dict(collections.Counter(len(r['predictions_original_xyxy']) for r in rows if r['arm']==arm)) for arm in ['uniform_sft60_reused','weighted_sft60']};dump(p/'results/predicted_count_distributions.json',counts)
dec=a['decision'];report=p/'试验报告.md';original=report.read_text(encoding='utf-8');(p/'review/report_numeric_original.md').write_text(original,encoding='utf-8')
extra='''
## 实际执行与恢复说明

首次尝试在10次优化已完成并写入账本后，Windows共享占用使状态JSON的原子替换失败。原目录及exit1、源码、日志完整保留；尚未到20步检查点，因此在独立受签目录从同一初始化重放。

恢复只改变日志写入的PermissionError短暂重试和唯一临时文件名，所有学习函数的AST、train/eval源文件均与原尝试一致。最终完成180次逻辑优化；加上原失败尝试10次，累计190次实际正式优化，其中10次为重放。人工预检仅原尝试3次，未重做。重放10步与原已执行记录的输入、权重及损失均已比较，最大loss差见replay_execution_audit.json。该错误未被抹去，没有按评估效果修改学习设置。

训练/评估/本地审计均exit0，3个新final锁后仅39次新generate，旧对照复用。全部194项冻结文件最后验签通过，六个预登记病例已实际打开逐项核对；仅本地同作者验收，不声称独立P2、出版级彩灰字体审计或整个项目完成。
'''
extra+='\n## 逐目标变化\n\n相对原SFT新增匹配'+str(len(w-u))+'个既有目标，同时失去原先匹配的'+str(len(u-w))+'个；不能只展示新增成功例。清单见changed_targets.csv。预测框数分布见predicted_count_distributions.json，更多框本身不代表检出更多真实目标。\n'
extra+='\n## 本轮判断\n\n本轮F1变化为'+format(dec['delta_f1_weighted_minus_uniform']*100,'+.2f')+'个百分点，TP/FP/FN变化分别为'+str(dec['delta_tp'])+'/'+str(dec['delta_fp'])+'/'+str(dec['delta_fn'])+'。这是一次普通训练权重调整的历史内部对照，不能凭单次变化称稳定泛化或论文创新。所有版本保留，不自动继续改阈值、提示、种子、训练步数或视觉层。\n'
for item in obs['cases']:extra+='\n![预登记病例]('+str(item['path']).replace('\\','/')+')\n'
report.write_text(original+extra,encoding='utf-8')
now=datetime.datetime.now(datetime.timezone.utc).isoformat();accept={'state':'bounded_weighted_SFT_trial_complete_local_numeric_visual_audit','formal_logical_updates':180,'formal_actual_updates_all_attempts':190,'replayed_updates':10,'artificial_preflight_updates_all_attempts':3,'new_generate_calls':39,'old_reused_reference_records':78,'source_binding_sha256':sha(p/'binding.json'),'bound_files_reverified':len(b['files']),'new_attempt_phase_exit_codes':[0,0,0],'failed_attempt_preserved':True,'replay_loss_max_abs_difference':replay['replay_loss_max_abs_difference'],'actual_visual_views':6,'independent_P2':False,'entire_research_project_complete':False,'automatic_next_round':False,'decision':dec,'visual_observations_sha256':sha(obs_path),'report_sha256':sha(report),'finished_utc':now}
dump(p/'review/local_acceptance.json',accept);dump(p/'review/work_status.json',accept)
m=read(p/'review/milestones.json');m['events'].append({'event':'bounded_trial_complete_ready_for_report','time':now,'weighted_f1':dec['weighted']['f1'],'uniform_f1':dec['uniform']['f1'],'counts':{k:dec['weighted'][k] for k in ['tp','fp','fn']}});dump(p/'review/milestones.json',m)
notes=p/'review/后续检查说明.md';notes.write_text(notes.read_text(encoding='utf-8')+'\n最新：本轮完整结束并通过本地数值与6视图实际复核，勿重启。实际190正式更新含原失败10与重放10，人工预检3；新generate39。报告、changed_targets.csv与复现清单已保存。全部原失败和旧版本保留。没有独立P2，不标整个项目完成，不自动第三轮。\n',encoding='utf-8')
files=[]
for folder in ['code','data','review','results','logs']:
 for f in sorted((p/folder).rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts and not '.writing' in f.name and f.suffix!='.pyc':files.append({'path':f.relative_to(p).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
for f in [p/'binding.json',p/'protocol.json',p/'launch.json',report]:files.append({'path':f.relative_to(p).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
manifest={'files':files,'runtime':read(p/'protocol.json')['runtime_python'],'model_path':read(p/'protocol.json')['model_path'],'model_revision':read(p/'protocol.json')['revision'],'failed_attempt':read(p/'data/io_recovery_history.json'),'logical_updates':180,'actual_updates_all_attempts':190,'artificial_updates':3,'generation_calls':39,'data_scope':'historical repeated development, date-group internal CV; no fresh event validation','D_free_GiB':shutil.disk_usage(p).free/2**30,'new_tree_bytes':sum(f.stat().st_size for f in p.rglob('*') if f.is_file())};dump(p/'reproduction_manifest.json',manifest)
for r in files:assert sha(p/r['path'])==r['sha256']
print(json.dumps({'complete':True,'decision':dec,'changed_new':len(w-u),'changed_lost':len(u-w),'outputs_rehashed':len(files)},ensure_ascii=True))
