from pathlib import Path
import json,hashlib,collections,datetime,csv,shutil
root=Path(__file__).resolve().parent.parent

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def csvout(p,rows,columns):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

def main():
 assert not (root/'review/local_acceptance.json').exists();a=read(root/'review/numeric_audit.json');assert a['state']=='local_numeric_audit_pass';b=read(root/'binding.json');p=read(root/'protocol.json');obs=read(root/'review/visual_observations.json');assert len(obs['cases'])==len(a['visual_paths'])==6
 for r in obs['cases']:assert r['actually_opened'] and r['path'] in a['visual_paths'] and sha(Path(r['path']))==r['sha256']
 for e in b['files']:assert sha(root/e['path'])==e['sha256'],e['path']
 for phase in ['training','evaluation','mechanism','local_audit']:assert read(root/('results/'+phase+'_exit.json'))['exit_code']==0
 pipeline=read(root/'results/pipeline_status.json');assert pipeline['exit_code']==0;pre=read(root/'review/preflight.json');assert pre['artificial_optimizer_updates_started']==pre['artificial_optimizer_updates_completed']==3
 rows=read(root/'results/scored_predictions.json')['records'];arms=['uniform_sft60_reused','boundary_only','dedicated448_seed26'];sets={arm:{(r['id'],m['gt_index']) for r in rows if r['arm']==arm for m in r['matches']} for arm in arms};old=sets[arms[0]];new=sets[arms[1]];legacy={r['id']:r for r in read(root/'data/legacy39.json')['records']};changes=[]
 for label,items in [('newly_matched_boundary',new-old),('lost_uniform_matches',old-new)]:
  for ident,j in sorted(items):changes.append({'category':label,'id':ident,'filename':Path(legacy[ident]['path']).name,'gt_index':j,'fold':legacy[ident]['fold']})
 csvout(root/'results/changed_targets.csv',changes,['category','id','filename','gt_index','fold'])
 distributions={arm:dict(collections.Counter(len(r['predictions_original_xyxy']) for r in rows if r['arm']==arm)) for arm in arms};dump(root/'results/predicted_count_distributions.json',distributions)
 multi=[]
 for ident,r in sorted(legacy.items()):
  if len(r['boxes'])<=1:continue
  row={'filename':Path(r['path']).name,'id':ident,'provided_targets':len(r['boxes'])}
  for arm in arms:
   z=next(v for v in rows if v['arm']==arm and v['id']==ident)
   for k in ['tp','fp','fn']:row[arm+'_'+k]=z[k]
   row[arm+'_predicted_count']=len(z['predictions_original_xyxy'])
  multi.append(row)
 csvout(root/'results/all_multi_target_comparison.csv',multi,list(multi[0]))
 dec=a['decision'];u=dec['uniform'];n=dec['boundary'];d=dec['dedicated'];single=next(v for v in a['subset_metrics'] if v['arm']=='boundary_only' and v['subset']=='single');multiple=next(v for v in a['subset_metrics'] if v['arm']=='boundary_only' and v['subset']=='multiple');improvement=n['f1']>u['f1'] and n['fn']<u['fn'] and n['fp']<=u['fp']
 conclusions={'fixed_primary_metric_f1':n['f1'],'delta_f1_points_vs_original_uniform':(n['f1']-u['f1'])*100,'delta_fn':n['fn']-u['fn'],'delta_fp':n['fp']-u['fp'],'newly_matched':len(new-old),'lost_matches':len(old-new),'multi_target_tp':multiple['tp'],'multi_target_gt':11,'multi_target_fn':multiple['fn'],'multi_target_recall':multiple['recall'],'single_target_f1':single['f1'],'practical_core_recall_improvement_with_no_extra_FP':improvement,'no_claim_of_independent_generalization':True,'no_further_automatic_training':True};dump(root/'results/practical_conclusion.json',conclusions)
 original=(root/'试验报告.md').read_text(encoding='utf-8');(root/'review/report_before_visual.md').write_text(original,encoding='utf-8');extra='\n## 实际读图与逐目标结论\n\n六个预登记病例均实际打开，原尺度、所有提供GT、三模型框及计数已复核，记录见review/visual_observations.json。没有声称灰度视图、出版级PDF字体验收或独立P2。\n'
 extra+='\n相对原SFT新增匹配'+str(len(new-old))+'个目标，同时失去'+str(len(old-new))+'个；主F1变化'+format((n['f1']-u['f1'])*100,'+.2f')+'个百分点，FN变化'+str(n['fn']-u['fn'])+'，计分FP变化'+str(n['fp']-u['fp'])+'。多目标11个GT中匹配'+str(multiple['tp'])+'个，漏'+str(multiple['fn'])+'个，recall='+format(multiple['recall'],'.2%')+'。\n'
 extra+='\n预测框数量分布：'+json.dumps(distributions,ensure_ascii=False)+'。对照见all_multi_target_comparison.csv和changed_targets.csv。若模型仍倾向每图一框，教师强制NLL降低也不能当作完整召回提高。\n'
 for r in obs['cases']:extra+='\n'+r['observation']+'\n\n![预登记病例]('+r['path'].replace('\\','/')+')\n'
 extra+='\n## 项目尚缺的验收证据\n\n本轮只回答训练目标诊断。新事件/新日期的完整空间标注、多目标真实图和专家复核的无目标图尚未新增。现有历史OOF结果不能完成论文泛化验收；少量新完整标注比继续无上限地调整同一39图更能检验方案。所有未审候选保持unknown，不当负图，不把模型预测当人工真值。\n'
 (root/'试验报告.md').write_text(original+extra,encoding='utf-8')
 oldvisual=read(root/'data/previous_visual_acceptance.json')['decision']['visual'];project=['# 项目阶段汇总','','本次用户继续授权后的有界训练和本地验收已完成，整个研究项目尚需独立数据验证。','','|模型版本|主F1（strict IoU>0.5）|TP|计分FP|FN|','|---|---:|---:|---:|---:|']
 weighted_root=root.parent/'多目标均衡_IO恢复_20261023';weighted=read(weighted_root/'review/local_acceptance.json')['decision']['weighted']
 for label,v in [('原语言LoRA',u),('图像多目标权重',weighted),('视觉投影LoRA',oldvisual),('本轮继续/结束边界LoRA',n),('专用448检测器seed26',d)]:project.append('|'+label+'|'+format(v['f1'],'.2%')+'|'+str(v['tp'])+'|'+str(v['fp'])+'|'+str(v['fn'])+'|')
 project+=['','本轮新执行180正式更新、3人工预检、39自主生成、78离线教师强制前向；被拒拼接分支没有训练。新旧结果全部保留，原74.42%模型不被覆盖。','','本轮实质结论：'+json.dumps(conclusions,ensure_ascii=False),'','不将普通token权重、LoRA或常规增广组合称为已经成立的顶会创新。新的公开或专家空间标注、独立事件检验和可证伪机制证据仍是论文的重要缺口。','', '详见试验报告.md及results中的全部原始输出、计分表、逐图漏检清单、边界诊断。']
 (root/'项目阶段汇总.md').write_text('\n'.join(project),encoding='utf-8')
 now=datetime.datetime.now(datetime.timezone.utc).isoformat();accept={'state':'bounded_boundary_trial_complete_local_numeric_and_actual_visual_audit','formal_actual_updates':180,'artificial_actual_updates':3,'new_generate_calls':39,'teacher_forced_no_optimizer_forwards':78,'rejected_paste_formal_updates':0,'rejected_augmentation_actual_views':4,'accepted_prediction_actual_views':6,'phase_exit_codes':[0,0,0,0],'source_binding_sha256':sha(root/'binding.json'),'bound_files_reverified':len(b['files']),'decision':dec,'practical_conclusion':conclusions,'visual_observations_sha256':sha(root/'review/visual_observations.json'),'report_sha256':sha(root/'试验报告.md'),'project_summary_sha256':sha(root/'项目阶段汇总.md'),'independent_P2':False,'entire_research_project_complete':False,'automatic_next_round':False,'finished_utc':now};dump(root/'review/local_acceptance.json',accept);dump(root/'review/work_status.json',accept)
 milestone=read(root/'review/milestones.json');milestone['events'].append({'event':'bounded_trial_complete_ready_for_user_report','time':now,'f1':n['f1'],'tp':n['tp'],'fp':n['fp'],'fn':n['fn'],'multi_tp':multiple['tp']});dump(root/'review/milestones.json',milestone)
 files=[]
 for folder in ['code','data','review','results','logs']:
  for f in sorted((root/folder).rglob('*')):
   if f.is_file() and '__pycache__' not in f.parts and '.writing' not in f.name and f.suffix!='.pyc':files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
 for f in [root/'binding.json',root/'protocol.json',root/'launch.json',root/'实验说明.md',root/'试验报告.md',root/'项目阶段汇总.md']:files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
 manifest={'files':files,'runtime':p['runtime_python'],'model_path':p['model_path'],'revision':p['revision'],'formal_actual_updates':180,'artificial_actual_updates':3,'new_generate_calls':39,'teacher_forced_forwards':78,'rejected_augmentation_never_trained':True,'new_tree_bytes':sum(f.stat().st_size for f in root.rglob('*') if f.is_file()),'free_D_GiB':shutil.disk_usage(root).free/2**30,'no_fresh_event_or_independent_P2_claim':True};assert manifest['new_tree_bytes']<p['budget']['new_disk_GiB']*2**30;dump(root/'reproduction_manifest.json',manifest)
 for e in files:assert sha(root/e['path'])==e['sha256'],e['path']
 print(json.dumps({'local_trial_complete':True,'entire_project_complete':False,'decision':dec,'practical_conclusion':conclusions,'manifest_entries_verified':len(files)},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
