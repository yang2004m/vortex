from pathlib import Path
import ast,json,hashlib
R=Path(__file__).resolve().parents[1];S=R.parent/'领域文本长程预算对照_20261024'
old=(S/'review/audit_long.py').read_text(encoding='utf-8-sig')
prefix=old[:old.index('def audit():')].replace('state_sha,P','state_sha,P,equal_tree')
body='''def audit():
 b=verify_binding(full=True);st=rd(R/'results/computation_receipt.json');assert st['state']=='computations_complete_pending_local_audit'
 launch=rd(R/'launch.json');ex=rd(R/'results'/('launcher_exit_%d.json'%launch['supervisor_pid']));assert ex['exit_code']==0
 for f in rd(R/'review/audit_source_binding.json')['files']:assert sha(R/f['path'])==f['sha256']
 pre=rd(R/'review/preflight.json');assert pre['state']=='PASS' and pre['real_optimizer_updates']==0 and pre['artificial_optimizer_updates_completed']==3 and pre['artificial_generations']==0
 train=rd(R/'data/train.json')['records'];evalr=rd(R/'data/eval_labels.json')['records'];trainid={z['id']:z for z in train};plan=rd(R/'data/order.json')['ids_by_update'];refs=rd(R/'data/input_manifest.json')['arms'];src=rd(R/'data/continuation_sources.json')['sources'];S=Path(P['source_long_root'])
 assert len(plan)==4800 and plan[:1200]==rd(R/'data/source_order_1200.json')['ids_by_update']
 assert {d for z in train for d in z['dates']}.isdisjoint(d for z in evalr for d in z['dates'])
 for r in train+evalr:assert sha(r['path'])==r['sha256']
 js=lines(R/'results/optimizer_journal.jsonl');starts=[z for z in js if z['event']=='started'];done=[z for z in js if z['event']=='completed'];assert len(starts)<=11280 and len(starts)==st['new_optimizer_updates_started'] and len(done)==st['new_optimizer_updates_completed']
 expected_pairs={(arm,step) for arm in P['arms'] for step in range(1201,4801)};assert {(z['arm'],z['step']) for z in done}==expected_pairs
 sk={(z['attempt'],z['arm'],z['absolute_step']):z for z in starts};dk={(z['attempt'],z['arm'],z['step']):z for z in done};assert len(sk)==len(starts) and len(dk)==len(done) and set(dk)<=set(sk)
 for z in starts:
  ids=plan[z['absolute_step']-1];assert z['ids']==ids and z['groups']==[trainid[i]['group_id'] for i in ids]
  ref={x['id']:x for x in refs[z['arm']]};assert z['input_sha256']==[ref[i]['input_sha256'] for i in ids]
 for z in done:assert math.isfinite(z['loss']) and math.isfinite(z['grad_norm']) and z['nonzero_gradient_tensors']>0 and z['ids']==plan[z['step']-1]
 replay=collections.defaultdict(list)
 for z in done:replay[(z['arm'],z['step'])].append(z)
 for zz in replay.values():
  for z in zz[1:]:
   for key in ('ids','loss','image_losses','grad_norm','nonzero_gradient_tensors','amp_scale'):assert z[key]==zz[0][key],('Replay mismatch',key,z['arm'],z['step'])
 # Any unmatched start must be explicitly preserved as an uncertain old attempt, never silently counted as completed.
 unmatched=sorted(set(sk)-set(dk))
 if unmatched:
  recovery=rd(R/'review/recovery_accounting.json');assert recovery['state']=='PASS' and sorted(tuple(z) for z in recovery['unmatched_start_keys'])==unmatched
 idx=rd(R/'results/checkpoint_index.json')['records'];source_by={z['arm']:z for z in src};cp={}
 for rec in idx:
  assert sha(rec['path'])==rec['file_sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=False);orig=torch.load(source_by[rec['arm']]['path'],map_location='cpu',weights_only=False)
  assert ck['step']==rec['step'] and ck['fold']==P['arms'].index(rec['arm']) and set(ck['adapter'])==set(orig['adapter']) and len(ck['adapter'])==144
  for k,v in ck['adapter'].items():assert v.shape==orig['adapter'][k].shape and v.dtype==orig['adapter'][k].dtype and torch.isfinite(v).all()
  assert state_sha(ck['adapter'])==rec['adapter_state_sha256'] and ck['order_sha256']==sha(R/'data/order.json') and ck['protocol_sha256']==sha(R/'protocol.json') and ck['initial_adapter_sha256']==pre['initial_adapter_sha256'] and ck['frozen_state_sha256']==pre['frozen_training_raw_sha256']
  assert len(ck['optimizer']['state'])==144 and all(int(v['step'])==rec['step'] for v in ck['optimizer']['state'].values())
  for v in ck['optimizer']['state'].values():assert all(not isinstance(x,torch.Tensor) or torch.isfinite(x).all() for x in v.values())
  assert set(ck['rng'])=={'python','numpy','torch','cuda'} and ck['scaler']['scale']>0
  cp[(rec['arm'],rec['step'])]=rec;del ck,orig
 assert {(a,t) for a in P['arms'] for t in P['training']['checkpoints']}<=set(cp)
 for arm in P['arms']:
  hh=rd(R/'results/runs'/arm/'training_history.json');prior=rd(S/'results/runs'/arm/'training_history.json');assert hh[:1200]==prior and len(hh)==4800
  expected={z['step']:z for z in done if z['arm']==arm}
  for z in hh[1200:]:assert z==expected[z['step']] and z['ids']==plan[z['step']-1]
 lock=rd(R/'results/stages.lock.json');assert lock['new_generation_calls_before_lock']==0 and len(lock['stages'])==9 and lock['binding_sha256']==b
 assert {(z['arm'],z['step']) for z in lock['stages']}=={(arm,step) for arm in P['arms'] for step in P['evaluation']['new_stages']}
 gj=lines(R/'results/generation_journal.jsonl');gs=[z for z in gj if z['event']=='started'];gd=[z for z in gj if z['event']=='completed'];assert len(gs)==len(gd)==414 and min(z['time'] for z in gs)>=lock['time']
 assert {(z['arm'],z['step'],z['id']) for z in gd}=={(arm,step,r['id']) for arm in P['arms'] for step in P['evaluation']['new_stages'] for r in evalr}
 for z in gd:assert sha(R/'results/predictions'/('step_%04d'%z['step'])/z['arm']/(z['id']+'.json'))==z['output_sha256']
 baseline=rd(R/'data/baseline_stage_outputs.json')['records'];assert len(baseline)==690
 baseline_by={(z['step'],z['arm'],z['id']):z for z in baseline};assert len(baseline_by)==690
'''
mid=old[old.index(' allrows=[];'):old.index(" pilot=rd(S/'results/summary.json')")]
a="ref={x['id']:x for x in refs[arm] if x['split']=='evaluation'};rec=source_by[arm] if step==120 else cp[(arm,step)];base=S/'results/predictions'/arm if step==120 else R/'results/predictions'/('step_%04d'%step)/arm"
b="ref={x['id']:x for x in refs[arm] if x['split']=='evaluation'};is_new=step in P['evaluation']['new_stages'];rec=cp[(arm,step)] if is_new else None;base=R/'results/predictions'/('step_%04d'%step)/arm if is_new else Path(baseline_by[(step,arm,evalr[0]['id'])]['path']).parent"
assert a in mid;mid=mid.replace(a,b)
a="out=rd(base/(r['id']+'.json'));assert out['image_sha256']==r['sha256'] and out['input_sha256']==ref[r['id']]['input_sha256']\n    assert out['final_file_sha256' if step==120 else 'checkpoint_file_sha256']==rec['sha256' if step==120 else 'file_sha256']\n    if step!=120:assert out['binding_sha256']==b and out['stages_lock_sha256']==sha(R/'results/stages.lock.json') and out['optimizer_updates_during_generation']==0"
b="outpath=base/(r['id']+'.json');out=rd(outpath);assert out['image_sha256']==r['sha256'] and out['input_sha256']==ref[r['id']]['input_sha256']\n    if is_new:\n     assert out['checkpoint_file_sha256']==rec['file_sha256'] and out['binding_sha256']==b and out['stages_lock_sha256']==sha(R/'results/stages.lock.json') and out['optimizer_updates_during_generation']==0\n    else:\n     entry=baseline_by[(step,arm,r['id'])];assert sha(outpath)==entry['sha256'] and out['final_file_sha256' if step==120 else 'checkpoint_file_sha256']==entry['checkpoint_sha256']"
assert a in mid;mid=mid.replace(a,b).replace('if step!=120:\n    term=', 'if is_new:\n    term=')
compare=''' prior_summary=rd(S/'results/summary.json')
 for key,newrows in [('all_target_curve',summary),('grouped_curve',grouped)]:
  for z in newrows:
   if z['step']<=1200:
    oldrow=next(x for x in prior_summary[key] if x['arm']==z['arm'] and x['step']==z['step'] and x['iou']==z['iou'] and (key=='all_target_curve' or x['metric']==z['metric']))
    for k in oldrow:assert z[k]==oldrow[k],('Prior metric changed',key,z['step'],z['arm'],k)
'''
out=old[old.index(" csvout(R/'results/learning_curve.csv'"):old.index(" names={'A_basic'")]
out=out.replace("csvout(R/'results/missed_targets.csv',miss)","csvout(R/'results/missed_targets.csv',miss,['step','arm','id','filename','gt_index','box_json','best_final_prediction_iou'])").replace("csvout(R/'results/scoring_false_positives.csv',fps)","csvout(R/'results/scoring_false_positives.csv',fps,['step','arm','id','filename','prediction_index','box_json','best_GT_iou'])").replace("csvout(R/'results/prediction_coordinates.csv',coordinates)","csvout(R/'results/prediction_coordinates.csv',coordinates,['step','arm','id','filename','box_index','x1','y1','x2','y2'])").replace("'endpoint':1200","'endpoint':4800")
end=''' names={'A_basic':'基础指令','B_knowledge':'极光知识','C_unrelated_length_control':'等长度无关文字'}
 report=['# 三组4800步续训验证结果','','各组从固定1200完整权重、优化器、scaler和RNG继续到固定4800。训练275图，开发46图；相同配对样本顺序、冻结视觉和语言q/v LoRA。新唯一更新10800；旧3600步轨迹复用。46图已经看过，属于开发曲线，不是新的盲测。','','|步数|组别|全目标F1|单框F1|多框任一命中F1|多框命中图数|TP/FP/FN|负图FP/图|末50步损失|','|---:|---|---:|---:|---:|---:|---|---:|---:|']
 for step in P['evaluation']['stages']:
  for arm in names:
   z=next(z for z in summary if z['step']==step and z['arm']==arm and z['iou']==.5);gr={z['metric']:z for z in grouped if z['step']==step and z['arm']==arm and z['iou']==.5};ll=next(z for z in loss if z['step']==step and z['arm']==arm)
   report.append('|%d|%s|%.2f%%|%.2f%%|%.2f%%|%d/6|%d/%d/%d|%.2f|%.4f|'%(step,names[arm],100*z['f1'],100*gr['single_box_F1']['f1'],100*gr['multiple_any_hit_F1']['f1'],gr['multiple_any_hit_F1']['tp'],z['tp'],z['fp'],z['fn'],z['negative_FP_per_image'],ll['mean_last50_loss']))
 report+=['','固定最终4800，不取中间最高分替代终点。所有新阶段统一锁定后才推理。单框36张普通逐框F1；多框6张任意框命中图级F1（命中后额外框不扣分）；负图4张单独FP/图；全目标46图48目标逐框F1。不得把两种F1平均。','知识文字仍是一段固定形态提示，不是大量论文全文预训练；C为同187个文本token的无关内容。这里只改变预算。','旧约64%来自旧39图/45框，其中64.29%版本另更新视觉投影。旧模型在当前46图参考53.06%，不直接排名。旧1200执行过13步恢复重放，仍保留在源项目中，不混入本轮新执行数。',f'本轮优化器开始{len(starts)}次/完成{len(done)}次，10800唯一完成步骤，已知完成重放{len(done)-10800}次，未完成/结局不确定开始{len(unmatched)}次。本轮新生成414条、复用690条旧原始回答；预检3次合成更新/0真实更新/0生成。','本地核验为同作者，非独立P2或专家验收；真实读图须另外完成4个预选病例×人工/三组固定4800输出。固定4800完成后不自动续训或换提示。']
 (R/'4800步验证报告.md').write_text('\\n'.join(report)+'\\n',encoding='utf-8')
 receipt={'state':'PASS','time':utc(),'binding_sha256':b,'same_author_local_audit':True,'independent_reviewer':False,'source1200_strict144key_restore_preflight':True,'all_saved_checkpoint_144keys_optimizer_steps_finite_checked':len(idx),'all10800_unique_paired_step_order_checked':True,'new_update_starts':len(starts),'new_update_completions':len(done),'new_unique_updates':10800,'replayed_completed_steps':len(done)-10800,'unmatched_start_keys':unmatched,'all414_new_and690_cached_raw_outputs_independent_numpy_decoded':True,'new_generations':414,'reused_generations':690,'all321_source_image_SHA_checked':True,'fixture_tests':tests(),'all_prior_stage_metrics_exactly_reproduced':True,'actual_visual_checks_pending':True,'automatic_further_trial':False}
 dump(R/'review/numeric_audit.json',receipt);dump(R/'review/audit_status.json',{'state':'numeric_complete_visual_pending','time':utc()});print(json.dumps({'event':'numeric_audit_PASS','new_updates':len(done),'new_generations':414,'reused':690,'stages':8}),flush=True)
'''
footer=old[old.index("if __name__=='__main__':"):]
new=prefix+body+mid+compare+out+end+footer;ast.parse(new);(R/'review/audit_4800.py').write_text(new,encoding='utf-8')
print(json.dumps({'state':'audit_source_prepared','new_unique_steps':10800,'new_generation_count':414,'source_outputs_exact_reuse':690,'no_gpu_used':True}))
