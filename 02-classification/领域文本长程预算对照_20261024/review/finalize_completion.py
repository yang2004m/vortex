from pathlib import Path
import json,hashlib,shutil
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def pct(v):return f'{100*v:.2f}%'
now=datetime.now(timezone.utc).isoformat();b=rd(R/'binding.json');a=rd(R/'review/numeric_audit.json');v=rd(R/'review/visual_acceptance.json');d=rd(R/'review/extension_decision.json');s=rd(R/'results/summary.json')
assert sha(R/'binding.json')=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b' and len(b['files'])==1338
assert a['state']==v['state']=='PASS' and rd(R/'results/launcher_exit_91820.json')['exit_code']==0
assert d['state']=='PASS_CONDITIONAL_DECISION' and d['eligible'] is False and d['selected_arm'] is None
assert (a['new_update_starts'],a['new_update_completions'],a['new_generations'],a['reused_generations'])==(3253,3253,552,138)
for bn in ['review/audit_source_binding.json','review/conditional_extension_source_binding.json','review/visual_acceptance_source_binding.json','review/followup_source_binding.json']:
 for f in rd(R/bn)['files']:assert sha(R/f['path'])==f['sha256'],f['path']
assert not (R/'review/completion_receipt.json').exists() and not (R/'reproduction_manifest.json').exists(),'Inspect existing completion before revising'
H=R/'review/completion_history';H.mkdir(exist_ok=True)
for src,dst in [('review/后续检查说明.md','followup_before_completion.md'),('review/followup_source_binding.json','followup_binding_before_completion.json'),('review/audit_status.json','audit_status_numeric_pending_visual.json'),('长程验证报告.md','numeric_generated_report_before_interpretation.md')]:
 target=H/dst;assert not target.exists();shutil.copy2(R/src,target)
full=lambda arm,step:next(z for z in s['all_target_curve'] if z['arm']==arm and z['step']==step and z['iou']==.5)
grp=lambda arm,step,metric:next(z for z in s['grouped_curve'] if z['arm']==arm and z['step']==step and z['iou']==.5 and z['metric']==metric)
names={'A_basic':'A 基础指令','B_knowledge':'B 极光知识','C_unrelated_length_control':'C 等长度无关文字'}
lines=['# 实证分析与续训决定','',f'核对完成时间（UTC）：{now}。固定最终1200步；本轮不启动2400步追加训练，等待用户下一次安排。','',
'数值核验PASS，预选4病例共16个面板已实际在浏览器查看；截图、观察、原图SHA、原始回答SHA和坐标一致性保存在visual_acceptance.json。仅同作者核验，不是独立专家审查。','',
'|组别|120步全目标F1|1200步全目标F1|变化（百分点）|1200步单框F1|多框任一命中F1|多框命中图数|TP/FP/FN|负图FP/图|','|---|---:|---:|---:|---:|---:|---:|---|---:|']
for arm in names:
 f0=full(arm,120);f=full(arm,1200);sg=grp(arm,1200,'single_box_F1');mg=grp(arm,1200,'multiple_any_hit_F1')
 lines.append(f"|{names[arm]}|{pct(f0['f1'])}|{pct(f['f1'])}|{100*(f['f1']-f0['f1']):+.2f}|{pct(sg['f1'])}|{pct(mg['f1'])}|{mg['tp']}/6|{f['tp']}/{f['fp']}/{f['fn']}|{f['negative_FP_per_image']:.2f}|")
lines += ['', '单框按36张人工单目标图计算普通逐框F1；多框按6张图“任意预测命中任意人工框”计算图级F1，不与单框F1平均。全目标仍按46图48个目标逐框计数。负图4张单独保留误检。严格IoU>0.5。','',
'## 为什么没有追加训练','',
'触发规则在新长程生成0条时记录：相对本组固定120步，单框和全目标F1都至少提高5个百分点，同时FN减少、FP不增、负图FP/图不增、多框命中图数不减。该5个百分点是助手事先告知的操作定义，不是用户最初给出的数值。不得改用中间最好成绩触发。','',
'A：全目标仅提高2.97个百分点，未达到5；FP由15增加到21，多框命中由3/6降到2/6。单框虽提高5.44个百分点，完整条件仍不满足。','',
'B：全目标47.37%→58.06%，提高10.70个百分点；单框51.72%→66.67%，提高14.94个百分点；FN30→21。但FP10→18，负图FP/图0.50→0.75（4张负图上的误检由2个到3个）。因此有实质性的召回/F1改善，但没有同时满足误检不增加的条件，不能自动追加。多框命中仍3/6，但未命中图上的预测变多，任一命中F1由60%降到50%，两者不矛盾。','',
'C是等长度无关文本对照，不作为追加候选。没有新建追加实验、没有启动额外GPU训练。全部原始结果保留。','',
'## 训练加长说明了什么','',
'A/B/C的末50步平均训练损失分别从0.7040/0.7193/0.7177降至0.1967/0.2124/0.2043。但开发F1不单调：A在300步59.57%，固定1200步54.74%；B在600步57.45%、900步52.08%、1200步58.06%。这些回落说明继续拟合训练答案没有稳定转化为定位收益，与过拟合或数据/标注限制相容，不能仅据本轮证明具体机制。中间峰值全部展示，不替换最终终点。','',
'同1200步，B比A全目标F1高3.33个百分点、比C高4.87个百分点；按日期分组的配对bootstrap95%区间分别约[-3.24,+10.41]、[-2.52,+14.14]个百分点，都包含0。这是小规模已使用开发集上的描述，尚不足以宣称领域文本有稳定优势或论文级因果结论。','',
'旧约64%来自39图45框、旧日期OOF设置；其中64.29%版本还训练视觉投影。旧语言模型在当前相同46图的缓存参考53.06%，120步A为51.76%，固定1200步A为54.74%。旧25–27图/60步约9遍，原275图/120步约1.75遍，现1200步约17.45遍。不能把不同样本、模型和标注的数字当作逐次退化。','',
'46图是已看过的开发集，标注来自人工审核的模型辅助图库，存在选择与锚定可能；4张负图不能支持部署误检率推断。没有重新定义标签、追问追框、挑seed/阈值或新增盲测。','',
'## 实际执行与文件','',
'本轮唯一新增更新3240；实际开始/完成均3253，含Windows进度写入失败后的13步重放。旧360更新复用。原301–313重放的输入/loss/梯度范数/AMPscale匹配已记录，但旧313没有全张量快照，不声称其完整权重逐位验收。本轮预检3次合成更新、0次真实预检、0次预检生成；原pilot另有3次合成更新和1次合成生成。本轮新生成552条，严格复用pilot138条，合计690条模型阶段输出。','',
'查看页：http://127.0.0.1:7951/review/index.html 。其中顶部是推理进程的原始“computations_complete_pending_local_audit”终态；最终数值与视觉验收已另由本轮completion_receipt记录，未改写原进程终态。','',
'数据文件：[全目标学习曲线](../results/learning_curve.csv)、[单框/多框曲线](../results/grouped_learning_curve.csv)、[损失曲线](../results/training_loss_curve.csv)、[逐图指标](../results/per_image_metrics.csv)、[预测原图坐标](../results/prediction_coordinates.csv)、[原始预测](../results/predictions/)、[漏检清单](../results/missed_targets.csv)、[计分误检](../results/scoring_false_positives.csv)。','',
'本轮停止决定见extension_decision.json；全部文件SHA和冻结源依赖见../reproduction_manifest.json。']
analysis='\n'.join(lines)+'\n';(R/'review/实证分析与续训决定.md').write_text(analysis,encoding='utf-8')
report=R/'长程验证报告.md';report.write_text(report.read_text(encoding='utf-8-sig')+'\n## 核验完成与停止决定\n\n数值核验PASS，4个预选病例16面板实际读图及原坐标核对PASS。知识组全目标F1提高10.70个百分点、单框提高14.94个百分点，但计分误检10→18、负图误检2→3，未满足事先定义的误检不增加条件；基础组全目标提高2.97个百分点。故本轮不启动额外2400步训练，等待用户后续安排。\n\n详细实证分析、指标解释与停止规则见[实证分析与续训决定](review/实证分析与续训决定.md)。顶部原推理终态与最终核验状态分别保留，最终验收以review/completion_receipt.json为准。\n',encoding='utf-8')
notes=R/'review/后续检查说明.md';old=notes.read_text(encoding='utf-8-sig');intro='【最终已完成，优先；等待用户新安排】\n本轮三组固定1200、552新生成+138复用均完成，supervisor91820 durable exit0；numeric_audit PASS、4病例16面板真实浏览器visual_acceptance PASS。3240唯一新增/3253实际完成，13恢复重放保留。\nreview/extension_decision.json已按预先保存规则判定eligible=false：A全目标+2.97pp且FP15→21、多框3→2；B全目标+10.70pp、单框+14.94pp但FP10→18、负图误检2→3，不满足误检不增。没有创建或启动2400步追加，不要自动再训/再推/换配置。本跟进完成后暂停，等用户明天新的明确安排。\n详细报告/曲线/坐标、4例截图与源SHA、复现清单和completion_receipt均保留。原模型、数据、所有旧实验与原冻结绑定均未改。原网页顶端保留推理进程pending_local_audit原终态；最终核验完成以completion_receipt和audit_status为准。\n\n';notes.write_text(intro+old,encoding='utf-8')
dump(R/'review/followup_source_binding.json',{'scope':'Final operator notes separate from unchanged frozen training','time':now,'files':[{'path':'review/后续检查说明.md','sha256':sha(notes)}],'previous_binding_preserved':'review/completion_history/followup_binding_before_completion.json','training_binding_unchanged':True})
w=rd(R/'review/work_status.json');w.update(state='complete_no_extra_training_waiting_for_user',completed_utc=now,numeric_audit='PASS',actual_visual_acceptance='PASS',conditional_eligible=False,additional_training_started=False,conditional_extra_not_launched=True,unique_new_training_updates_completed=3240,actual_new_training_updates_completed=3253,replayed_updates=13,new_generations_completed=552,reused_generation_records=138);dump(R/'review/work_status.json',w)
m=rd(R/'review/milestones.json');m.update(numeric_results_notified=True,final_delivery_notified=True,conditional_stop_decision_notified=True,final_completion_utc=now,numeric_audit_PASS=True,actual_four_case_visual_PASS=True,extra_training_started=False);dump(R/'review/milestones.json',m)
dump(R/'review/audit_status.json',{'state':'complete_numeric_and_actual_visual_PASS_no_extra_training','time':now,'numeric_audit':'review/numeric_audit.json','visual_acceptance':'review/visual_acceptance.json','decision':'review/extension_decision.json','model_process_terminal_state_preserved':True,'same_author_local_audit':True,'independent_reviewer':False})
source_paths=['review/finalize_completion.py','review/实证分析与续训决定.md','review/extension_decision.json','review/followup_source_binding.json']
dump(R/'review/completion_source_binding.json',{'scope':'Same-author final interpretation and conditional stop decision; original training binding unchanged','files':[{'path':n,'sha256':sha(R/n)} for n in source_paths]})
free=shutil.disk_usage(R).free;assert free>=20*2**30
root_bytes=sum(p.stat().st_size for p in R.rglob('*') if p.is_file());assert root_bytes<4*2**30
receipt={'state':'COMPLETE_NO_EXTRA_TRAINING_WAITING_FOR_USER','time':now,'same_author_local_audit':True,'independent_expert_review':False,'frozen_training_binding_sha256':sha(R/'binding.json'),'frozen_source_items':len(b['files']),'durable_supervisor_exit_code':0,'fixed_final_step_each':1200,'train_images':275,'development_images':46,'single_development_images':36,'multiple_development_images':6,'negative_development_images':4,'unique_new_optimizer_steps':3240,'actual_new_optimizer_starts':3253,'actual_new_optimizer_completions':3253,'replayed_optimizer_steps':13,'prior_pilot_updates_reused':360,'current_synthetic_preflight_updates':3,'current_real_preflight_updates':0,'current_preflight_generations':0,'prior_pilot_synthetic_updates':3,'prior_pilot_synthetic_generations':1,'new_generations':552,'cached_pilot_generations_reused':138,'total_model_stage_outputs':690,'numeric_audit_sha256':sha(R/'review/numeric_audit.json'),'visual_acceptance_sha256':sha(R/'review/visual_acceptance.json'),'actual_visual_cases':4,'actual_visual_panels':16,'all46_visually_inspected':False,'conditional_extension_decision_sha256':sha(R/'review/extension_decision.json'),'conditional_extension_eligible':False,'extra_training_started':False,'next_action':'No further GPU training. Pause followup and wait for new human instructions.','final_metrics':[z for z in s['all_target_curve'] if z['step']==1200 and z['iou']==.5],'disk_free_bytes_at_completion':free,'root_bytes_before_manifest':root_bytes,'reproduction_manifest':'reproduction_manifest.json','links':{'viewer':'http://127.0.0.1:7951/review/index.html','report':'长程验证报告.md','analysis':'review/实证分析与续训决定.md','learning_curve':'results/learning_curve.csv','grouped_curve':'results/grouped_learning_curve.csv','loss_curve':'results/training_loss_curve.csv','coordinates':'results/prediction_coordinates.csv'},'limitations':['Repeated development set, not a fresh blind test','Human-reviewed model-assisted labels, no independent expert truth claim','Raw inference terminal status retained; final acceptance is recorded separately']}
dump(R/'review/completion_receipt.json',receipt)
exclude={'reproduction_manifest.json':'Self-hash excluded to avoid a cycle','review/completion_manifest_seal.json':'Separate final manifest and receipt seal created after inventory'}
files=[];excluded=[]
for p in sorted(R.rglob('*')):
 if not p.is_file():continue
 rel=p.relative_to(R).as_posix()
 if rel in exclude:excluded.append({'path':rel,'reason':exclude[rel]});continue
 files.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
manifest={'schema':1,'time':now,'scope':'All on-disk files in this experiment root at completed stop decision; tool-session HTTP logs are not filesystem artifacts','root':str(R),'frozen_training_binding_sha256':sha(R/'binding.json'),'frozen_source_items':len(b['files']),'frozen_source_dependencies':b['files'],'completion_receipt':'review/completion_receipt.json','files':files,'exclusions':[{'path':n,'reason':why} for n,why in exclude.items()],'originals_remain_read_only':True,'new_training_after_conditional_decision':False}
mp=R/'reproduction_manifest.json';dump(mp,manifest)
seal={'state':'PASS','time':now,'manifest_path':'reproduction_manifest.json','manifest_sha256':sha(mp),'completion_receipt_sha256':sha(R/'review/completion_receipt.json'),'manifested_file_count':len(files),'manifested_bytes':sum(f['bytes'] for f in files),'self_excluded_from_manifest':True,'original_frozen_binding_unchanged':True};dump(R/'review/completion_manifest_seal.json',seal)
for f in files:assert (R/f['path']).stat().st_size==f['bytes'] and sha(R/f['path'])==f['sha256'],f['path']
print(json.dumps({'state':receipt['state'],'conditional_eligible':False,'extra_training_started':False,'manifest_files':len(files),'manifest_sha256':sha(mp),'disk_free_GiB':free/2**30,'root_GiB_before_manifest':root_bytes/2**30,'manifest_verification':'PASS'}))
