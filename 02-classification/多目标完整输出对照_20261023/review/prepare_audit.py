from pathlib import Path
import json,shutil,ast
root=Path(__file__).resolve().parent.parent;src=root.parent/'视觉投影适配对照_20261023'
shutil.copyfile(root/'protocol.json',root/'review/preflight_protocol.json');p=json.loads((root/'protocol.json').read_text(encoding='utf-8'));p['mechanism']={'teacher_forced_forward_limit':78,'models':'original uniform3finals vs new3finals','GT_answer_input':'offline diagnostic only after real39 inference complete; never passed to generate','metrics':'true boundary-token NLL for six continue events and39stop events per arm; teacher-forced confidence is not free-generation recall','no_selection_or_new_optimizer_updates':True};(root/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8');shutil.copyfile(src/'review/local_acceptance.json',root/'data/previous_visual_acceptance.json')
s=(src/'review/audit_results.py').read_text(encoding='utf-8');shared=s[:s.index('\ndef main():')]
header='''
def main():
 p=read(ROOT/'protocol.json');binding=read(ROOT/'binding.json');pre=read(ROOT/'review/preflight.json');assert pre['state']=='preflight_pass' and pre['artificial_optimizer_updates_started']==pre['artificial_optimizer_updates_completed']==3 and pre['real_optimizer_updates']==0
 for e in binding['files']:assert sha(ROOT/e['path'])==e['sha256'],e['path']
 legacy=read(ROOT/'data/legacy39.json')['records'];byid={r['id']:r for r in legacy};assert len(legacy)==39 and sum(len(r['boxes']) for r in legacy)==45
 for r in legacy:assert sha(r['path'])==r['sha256']
 prior=read(ROOT/'data/reference_models.json');assert sha(prior['source_scored_path'])==prior['source_scored_sha256'] and sha(prior['source_final_lock_path'])==prior['source_final_lock_sha256'];oldroot=Path(prior['source_root']);oldjournal=[json.loads(x) for x in (oldroot/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if x];oldstarts={(r['fold'],r['step']):r for r in oldjournal if r['event']=='started'}
 journal=[json.loads(x) for x in (ROOT/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if x];starts=[r for r in journal if r['event']=='started'];done=[r for r in journal if r['event']=='completed'];assert len(starts)==len(done)==180
 lock=read(ROOT/'results/finals.lock.json');init=read(ROOT/'results/initialization.json');assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0 and lock['initial_adapter_sha256']==init['initial_adapter_sha256']==pre['initial_adapter_sha256']==p['reference_initial_adapter_sha256']
 cpucheck={r['id']:r for r in read(ROOT/'data/original_input_manifest.json')['records']};coeffs=read(ROOT/'data/boundary_coefficients.json')['records'];train_audit=[]
 for fold in range(3):
  tr=read(ROOT/('data/train_fold_'+str(fold)+'.json'))['records'];te=read(ROOT/('data/eval_fold_'+str(fold)+'.json'))['records'];groups={r['group_id'] for r in te};assert all(r['group_id'] not in groups and r['fold']!=fold for r in tr);bytrain={r['id']:r for r in tr};plan=read(ROOT/('data/plan_fold_'+str(fold)+'.json'))['ids_by_update'];continues=sum(len(bytrain[i]['boxes'])-1 for ids in plan for i in ids);coeff=next(r for r in coeffs if r['arm']=='boundary_only' and r['fold']==fold);assert coeff['continue_events']==continues and coeff['stop_events']==240 and coeff['coefficients']=={'continue':.5*240/continues,'stop':.5}
  cache={r['id']:r for r in read(ROOT/('results/fold_'+str(fold)+'/input_manifest.json'))['records']};assert set(cache)==set(bytrain)
  for ident,c in cache.items():assert c['input_sha256']==cpucheck[ident]['input_sha256'] and c['target']==cpucheck[ident]['target'] and c['boundary_events']==cpucheck[ident]['boundary_events'] and c['boundary_coefficients']==coeff['coefficients']
  begin=sorted([r for r in starts if r['fold']==fold],key=lambda r:r['step']);complete=sorted([r for r in done if r['fold']==fold],key=lambda r:r['step']);assert len(begin)==len(complete)==60
  for step,(a,b) in enumerate(zip(begin,complete),1):
   old=oldstarts[fold,step];assert a['ids']==b['ids']==old['ids']==plan[step-1] and a['input_sha256']==old['input_sha256'];assert a['step']==b['step']==step and a['groups']==old['groups'] and not(set(a['groups'])&groups);assert a['boundary_coefficients']==coeff['coefficients'] and a['boundary_events']==[cpucheck[i]['boundary_events'] for i in a['ids']]
   assert abs(sum(b['image_ce'])/4-b['mean_ce'])<1e-8 and abs(sum(b['image_boundary_loss'])/4-b['mean_boundary_loss'])<1e-8 and abs(sum(b['image_losses'])/4-b['loss'])<1e-8
   assert abs(b['mean_ce']+.25*b['mean_boundary_loss']-b['loss'])<5e-6 and math.isfinite(b['grad_norm']) and b['nonzero_gradient_tensors']>0
  final=next(r for r in lock['finals'] if r['fold']==fold);assert sha(final['path'])==final['file_sha256'];c=torch.load(final['path'],map_location='cpu',weights_only=False);assert c['step']==60 and c['fold']==fold and c['initial_adapter_sha256']==pre['initial_adapter_sha256'] and c['frozen_state_sha256']==lock['frozen_state_sha256'];assert len(c['adapter'])==144 and set(c['adapter'])==set(init['model_info']['trainable_names']) and statesha(c['adapter'])==final['adapter_state_sha256'] and all(torch.isfinite(v).all() for v in c['adapter'].values());del c
  terminal=read(ROOT/('results/eval_fold_'+str(fold)+'_state.json'));assert terminal['canonical_exact_frozen_value_sha256']==lock['frozen_state_sha256'] and terminal['raw_frozen_state_sha256']==pre['raw_frozen_infer_sha256']
  train_audit.append({'fold':fold,'train_images':len(tr),'heldout_images':len(te),'updates':60,'paired_sample_forwards_checked':240,'boundary_continue_events_in_plan':continues,'full_adapter_reload':True,'augmented_training_images_used':0})
 for phase in ['training','evaluation','mechanism']:assert read(ROOT/('results/'+phase+'_exit.json'))['exit_code']==0
 diag=read(ROOT/'results/teacher_forced_boundary_diagnostic.json');assert len(diag['records'])==78 and diag['not_inference_predictions'];mech=[]
 for arm in ['uniform_sft60_reused','boundary_only']:
  rr=[r for r in diag['records'] if r['arm']==arm];assert len(rr)==39 and {r['id'] for r in rr}==set(byid)
  for r in rr:assert r['input_sha256']==cpucheck[r['id']]['input_sha256'] and r['gt_count']==len(byid[r['id']]['boxes']) and len(r['boundary_events'])==r['gt_count'];assert all(math.isfinite(v['nll']) for v in r['boundary_events'])
  for kind,count in [('continue',6),('stop',39)]:
   values=[v['nll'] for r in rr for v in r['boundary_events'] if v['kind']==kind];assert len(values)==count;mech.append({'arm':arm,'event':kind,'unique_event_instances':len(values),'mean_true_token_NLL':sum(values)/len(values),'interpretation':'teacher-forced diagnostic; not free generation or heldout F1'})
 csvout(ROOT/'results/boundary_mechanism_summary.csv',mech)
'''
body=s[s.index(" ev=read(ROOT/'results/eval_status.json')"):s.index(" lines=['# ",s.index('def main():'))]
body=body.replace('vision_merger_sft60','boundary_only').replace("'visual':w","'boundary':w").replace('delta_f1_visual_minus_uniform','delta_f1_boundary_minus_uniform')
report=''' lines=['# 多目标完整输出训练对照报告','','本轮只在原始答案token交叉熵上增加lambda0.25的继续/结束边界token监督；按训练折固定240图片计划平衡两类边界。模型、语言LoRA初始化、seed26、图片顺序、目标、提示、448输入、60步和学习率均与原SFT配对。视觉主体及投影器冻结，不带此前视觉LoRA或图像权重。','','## 主结果：原坐标 strict IoU>0.5','','|版本|TP|计分FP|FN|Precision|Recall|F1|','|---|---:|---:|---:|---:|---:|---:|']
 for r in [u,w,d]:lines.append('|'+r['arm']+'|'+str(r['tp'])+'|'+str(r['fp'])+'|'+str(r['fn'])+'|'+format(r['precision'],'.2%')+'|'+format(r['recall'],'.2%')+'|'+format(r['f1'],'.2%')+'|')
 lines+=['','39图45框先池化，不平均foldF1。旧专用模型seed26为74.42%，三seed均值74.81%单列不混用。之前视觉投影适配64.29%的原记录也完整保留，本轮从共同原始初始化重新开始。','','## 单目标与多目标','','|版本|子集|TP|FP|FN|F1|','|---|---|---:|---:|---:|---:|']
 for r in splits:lines.append('|'+r['arm']+'|'+r['subset']+'|'+str(r['tp'])+'|'+str(r['fp'])+'|'+str(r['fn'])+'|'+format(r['f1'],'.2%')+'|')
 lines+=['','## 实际实施与被拒方案','','最初计划比较边界训练及边界+框区域移植，预算360步。CPU生成360组派生训练输入并验证像素/框/日期后，实际打开前4组发现明显矩形亮度接缝，已在任何优化前拒绝整个移植分支；未声称其余4图已读、未把它用于训练。原方案、图像、代码和拒绝记录保存在review/rejected_boxpaste_v1及rejected_augmentation.json。现实际预算180正式更新、3人工预检、39新generate，另78次离线教师强制前向诊断，不做新优化。','','边界辅助监督是token权重改动；不是集合匹配、RL、GRPO或已证实的顶会创新。继续/结束权重只从训练计划统计，推理不输入目标数量，不局部二次确认，不改阈值或提示。','','## 机制诊断','','诊断在真实39图推理完成后，给新旧两模型相同GT答案前缀，统计正确边界token的NLL。每个模型只有6个自然继续事件、39个停止事件，样本很少；教师强制下的token置信度不等价于模型自主生成完整召回。完整原始数据见teacher_forced_boundary_diagnostic.json及boundary_mechanism_summary.csv。','','## 限制与验收','','历史39图45既有框、28日期已反复用于开发；日期组OOF不是新盲测或独立物理事件验证，无新专家负图评估。计分FP仅指未匹配现有框，不能自动当作自然误检。','','180次优化的720图片前向/日期/输入/边界位置已逐项配对，三个final的144LoRA张量严格重建；全底座数值签名不变，只有80已登记偏置允许精确半精度等值转换。预检仅3次人工图优化，模型不作正式初始化，完整恢复下一步adapter/optimizer/scaler/RNG逐位一致。','','训练、生成、机制阶段exit0，所有final锁后39次生成，原始输出保留且独立重算。程序通过后仍须实际打开六个预登记病例再完成本地验收；无独立P2或整个研究项目完成之声明。']
 (ROOT/'试验报告.md').write_text('\\n'.join(lines),encoding='utf-8')
 audit={'state':'local_numeric_audit_pass','bound_files':len(binding['files']),'formal_updates':180,'paired_sample_forwards':720,'new_generations':39,'teacher_forced_forwards':78,'train_audit':train_audit,'metrics':metrics,'subset_metrics':splits,'decision':decision,'mechanism_summary':mech,'invalid_images':sum(bool(r['format_errors']) for r in scored if r['arm']=='boundary_only'),'generation_caps':sum(r['token_cap_hit'] for r in outputs),'generation_wallstops':sum(r['wall_stop_hit'] for r in outputs),'visual_paths':casepaths,'visual_review_pending':True,'independent_reviewer':False,'rejected_boxpaste_never_trained':True};dump(ROOT/'review/numeric_audit.json',audit);print(json.dumps({'event':'numeric_audit_pass','decision':decision,'subsets':splits,'mechanism':mech},ensure_ascii=True),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('review/audit_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc()});raise
'''
(root/'review/audit_results.py').write_text(shared+header+body+report,encoding='utf-8')
for q in list((root/'code').glob('*.py'))+[root/'review/audit_results.py']:ast.parse(q.read_text(encoding='utf-8-sig'))
print('mechanism78 forwards and complete local audit source prepared; syntax PASS')
