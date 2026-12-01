from pathlib import Path
import sys,json,hashlib,csv,collections,datetime,shutil
root=Path(__file__).resolve().parent.parent

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def writecsv(p,rows):
 if rows:
  with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 assert not (root/'review/local_acceptance.json').exists(),'Already finalized; do not append duplicate report'
 p=read(root/'protocol.json');binding=read(root/'binding.json');a=read(root/'review/numeric_audit.json');obs=read(root/'review/visual_observations.json');assert a['state']=='local_numeric_audit_pass'
 assert len(obs['cases'])==len(a['visual_paths'])==6 and {r['path'] for r in obs['cases']}==set(a['visual_paths'])
 for r in obs['cases']:assert r['actually_opened'] and r['sha256']==sha(Path(r['path'])) and r['observation']
 for e in binding['files']:assert sha(root/e['path'])==e['sha256'],e['path']
 for phase in ['training','evaluation','local_audit']:assert read(root/('results/'+phase+'_exit.json'))['exit_code']==0
 driver=read(root/'results/pipeline_status.json');assert driver['exit_code']==0 and driver['state']=='computations_and_local_numeric_audit_complete_pending_visual_review'
 finals=read(root/'results/finals.lock.json');assert finals['optimizer_updates']==180 and finals['generation_calls_before_lock']==0
 pre=read(root/'review/preflight.json');assert pre['artificial_optimizer_updates']==3 and pre['real_optimizer_updates']==0 and all(pre['exact_next_update_after_disk_resume'].values())
 weighted_root=Path(p['prior_null_weighted_root']);prior_accept=read(weighted_root/'review/local_acceptance.json');assert prior_accept['formal_actual_updates_all_attempts']==190 and prior_accept['artificial_preflight_updates_all_attempts']==3
 rows=read(root/'results/scored_predictions.json')['records'];arms=['uniform_sft60_reused','vision_merger_sft60','dedicated448_seed26'];sets={arm:{(r['id'],m['gt_index']) for r in rows if r['arm']==arm for m in r['matches']} for arm in arms};byid={r['id']:r for r in read(root/'data/legacy39.json')['records']};old=sets[arms[0]];new=sets[arms[1]]
 changes=[]
 for category,items in [('newly_matched_visual',new-old),('lost_uniform_matches',old-new)]:
  for ident,j in sorted(items):changes.append({'category':category,'id':ident,'filename':Path(byid[ident]['path']).name,'gt_index':j,'fold':byid[ident]['fold']})
 writecsv(root/'results/changed_targets.csv',changes)
 distributions={arm:dict(collections.Counter(len(r['predictions_original_xyxy']) for r in rows if r['arm']==arm)) for arm in arms};dump(root/'results/predicted_count_distributions.json',distributions)
 multi_ids={r['id'] for r in byid.values() if len(r['boxes'])>1};multi=[]
 for ident in sorted(multi_ids):
  row={'id':ident,'filename':Path(byid[ident]['path']).name,'provided_targets':len(byid[ident]['boxes'])}
  for arm in arms:
   x=next(r for r in rows if r['id']==ident and r['arm']==arm)
   for k in ['tp','fp','fn']:row[arm+'_'+k]=x[k]
   row[arm+'_predictions']=len(x['predictions_original_xyxy'])
  multi.append(row)
 writecsv(root/'results/all_multi_target_comparison.csv',multi)
 misses=[]
 for arm in arms:
  rr=[r for r in rows if r['arm']==arm];best=[]
  for r in rr:
   for j in r['fn_gt_indices']:best.append(max([v[j] for v in r['iou_matrix']],default=0))
  misses.append({'arm':arm,'fn_total':len(best),'best_iou_0_to_0_1':sum(v<=.1 for v in best),'best_iou_0_1_to_0_3':sum(.1<v<=.3 for v in best),'best_iou_0_3_to_0_5':sum(.3<v<=.5 for v in best),'meaning':'descriptive provided-GT overlap of missed targets; not expert semantic judgement'})
 writecsv(root/'results/missed_target_overlap_bins.csv',misses)
 dec=a['decision'];u=dec['uniform'];v=dec['visual'];d=dec['dedicated'];actual_formal=190+180;actual_artificial=3+3;assert actual_formal<=p['whole_improvement_work_budget']['total_actual_formal_limit'] and actual_artificial<=p['whole_improvement_work_budget']['total_artificial_updates_limit']
 original=(root/'试验报告.md').read_text(encoding='utf-8');(root/'review/report_numeric_original.md').write_text(original,encoding='utf-8')
 extra='\n## 实际读图与对照结论\n\n六个病例在看本轮结果前已登记：全部五张多目标图及最初单目标难例。已实际打开六张四列对照，核对原尺度、全部提供GT、各版本输出框与TP/FP/FN文字。观察记录和图像最终SHA见review/visual_observations.json。没有用程序自检代替读图，也没有声称完成出版级彩灰/PDF字体检查。\n'
 extra+='\n相对原均匀SFT新匹配'+str(len(new-old))+'个目标，同时失去'+str(len(old-new))+'个原有匹配；逐项目保留于changed_targets.csv。全部多目标图片的预测数量和TP/FP/FN见all_multi_target_comparison.csv，全部漏检的最好重叠区间见missed_target_overlap_bins.csv。单纯输出更多框不能等同成功检出更多目标。\n'
 extra+='\n## 两个有界改进试验的完整记录\n\n|版本|主F1（IoU>0.5）|TP|计分FP|FN|\n|---|---:|---:|---:|---:|\n'
 weighted=prior_accept['decision']['weighted']
 for label,x in [('原均匀语言LoRA',u),('多目标权重平衡（上一阶段）',weighted),('本轮主视觉投影器LoRA',v),('旧专用448检测器seed26',d)]:extra+='|'+label+'|'+format(x['f1'],'.2%')+'|'+str(x['tp'])+'|'+str(x['fp'])+'|'+str(x['fn'])+'|\n'
 extra+='\n上一阶段在Windows状态文件占用导致10步后退出后，于独立签名目录仅修复IO并从同初始权重重放；实际190次正式优化、3人工预检、39新生成，主指标没有提升。本轮独立训练180次正式优化、3人工预检、39新生成，未叠加失败的权重调整。两次改善试验合计370次实际正式更新、6人工更新、78次新生成；旧原始SFT的180正式/6人工及历史检测器不算入这次增量预算，但其原有记录完整保留。\n'
 extra+='\n本轮仅验证现有主投影器的小参数适配，不能推出解冻视觉编码器的效果。没有通过新阈值、提示词、训练步数或随机种子追分；所有正负结果都保留。最后一次有界对照结束后停止自动训练，不追加第三轮。单个历史开发集的提升或下降都不能声称稳定泛化、顶会级创新或新事件验证。\n'
 for r in obs['cases']:extra+='\n'+r['observation']+'\n\n![预登记病例]('+r['path'].replace('\\','/')+')\n'
 report=root/'试验报告.md';report.write_text(original+extra,encoding='utf-8')
 now=datetime.datetime.now(datetime.timezone.utc).isoformat();accept={'state':'bounded_visual_merger_trial_complete_local_numeric_visual_audit','formal_actual_updates_this_trial':180,'formal_actual_updates_all_improvement_trials':370,'artificial_updates_this_trial':3,'artificial_updates_all_improvement_trials':6,'new_generate_calls_this_trial':39,'new_generate_calls_all_improvement_trials':78,'old_reused_reference_records':78,'source_binding_sha256':sha(root/'binding.json'),'bound_files_reverified':len(binding['files']),'phase_exit_codes':[0,0,0],'actual_visual_views':6,'visual_observations_sha256':sha(root/'review/visual_observations.json'),'report_sha256':sha(report),'independent_P2':False,'entire_research_project_complete':False,'automatic_next_round':False,'decision':dec,'newly_matched_targets':len(new-old),'lost_targets':len(old-new),'finished_utc':now}
 dump(root/'review/local_acceptance.json',accept);dump(root/'review/work_status.json',accept)
 milestone=read(root/'review/milestones.json');milestone['events'].append({'event':'bounded_trial_complete_ready_for_report','time':now,'visual_f1':v['f1'],'uniform_f1':u['f1'],'counts':{k:v[k] for k in ['tp','fp','fn']}});dump(root/'review/milestones.json',milestone)
 files=[]
 for folder in ['code','data','review','results','logs']:
  for f in sorted((root/folder).rglob('*')):
   if f.is_file() and '__pycache__' not in f.parts and '.writing' not in f.name and f.suffix!='.pyc':files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
 for f in [root/'binding.json',root/'protocol.json',root/'launch.json',root/'实验说明.md',report]:files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
 manifest={'files':files,'runtime':p['runtime_python'],'model_path':p['model_path'],'model_revision':p['revision'],'this_trial_formal_updates':180,'this_trial_artificial_updates':3,'this_trial_generations':39,'all_improvement_formal_actual_updates':370,'all_improvement_artificial_updates':6,'all_improvement_generations':78,'prior_weighted_trial_root':str(weighted_root),'prior_weighted_acceptance_sha256':sha(weighted_root/'review/local_acceptance.json'),'data_scope':'repeated historical development; date-group OOF, not fresh blind or independent physical-event validation','D_free_GiB':shutil.disk_usage(root).free/2**30,'new_tree_bytes':sum(f.stat().st_size for f in root.rglob('*') if f.is_file()),'local_same_author_audit_only':True}
 assert manifest['new_tree_bytes']<=p['budget']['new_disk_GiB']*2**30
 dump(root/'reproduction_manifest.json',manifest)
 for e in files:assert sha(root/e['path'])==e['sha256']
 print(json.dumps({'complete':True,'decision':dec,'newly_matched':len(new-old),'lost_matches':len(old-new),'multi_target_comparison':multi,'output_files_rehashed':len(files)},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
