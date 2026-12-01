from pathlib import Path
import sys,json,hashlib,shutil,ast,datetime
root=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(root/'code'));import common as c

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert not (root/'binding.json').exists() and not (root/'results/optimizer_journal.jsonl').exists();p=read(root/'protocol.json');pre=read(root/'review/preflight.json');before=read(root/'review/preflight_protocol.json')
assert all(p[k]==before[k] for k in ['model_id','revision','model_path','input','prompt','supervision','adapter','training','treatment','quantization'])
assert pre['state']=='preflight_pass' and pre['artificial_optimizer_updates_started']==pre['artificial_optimizer_updates_completed']==3 and pre['real_optimizer_updates']==pre['generation_calls']==0 and all(pre['exact_next_update_after_disk_resume'].values())
assert pre['initial_adapter_sha256']==p['reference_initial_adapter_sha256'] and len(pre['model_info']['trainable_names'])==144 and pre['model_info']['trainable_elements']==2949120
reject=read(root/'review/rejected_augmentation.json');assert reject['state']=='rejected_before_any_optimizer_updates' and reject['actually_opened_views']==4 and p['arms']==['boundary_only']
assets=c.verify_source_files();source=Path(p['reference_root']);oldvis=root.parent/'视觉投影适配对照_20261023'
for e in read(oldvis/'binding.json')['files']:assert c.sha(oldvis/e['path'])==e['sha256']
for e in read(source/'binding.json')['files']:assert c.sha(source/e['path'])==e['sha256']
ref=read(root/'data/reference_models.json');assert c.sha(ref['source_scored_path'])==ref['source_scored_sha256'] and c.sha(ref['source_final_lock_path'])==ref['source_final_lock_sha256']
legacy=read(root/'data/legacy39.json')['records'];byid={r['id']:r for r in legacy};inputs=read(root/'data/original_input_manifest.json')['records'];assert len(inputs)==39 and sum(len(r['boxes']) for r in legacy)==45
for r in legacy:assert c.sha(r['path'])==r['sha256']
for fold in range(3):
 for prefix in ['train','eval','plan']:
  rel='data/'+prefix+'_fold_'+str(fold)+'.json';assert (root/rel).read_bytes()==(source/rel).read_bytes()
 tr=read(root/('data/train_fold_'+str(fold)+'.json'))['records'];held=read(root/('data/eval_fold_'+str(fold)+'.json'))['records'];assert all('boxes' not in r for r in held) and set(r['group_id'] for r in tr).isdisjoint(r['group_id'] for r in held)
coeffs=read(root/'data/boundary_coefficients.json')['records'];active=[r for r in coeffs if r['arm']=='boundary_only'];assert len(active)==3
for row in active:
 ids=read(root/('data/plan_fold_'+str(row['fold'])+'.json'))['ids_by_update'];n=sum(len(byid[i]['boxes'])-1 for batch in ids for i in batch);assert n==row['continue_events'] and row['coefficients']=={'continue':.5*240/n,'stop':.5}
import scoring
assert scoring.match([[0,0,2,1]],[[0,0,1,1]],.5)['tp']==0 and scoring.match([[0,0,1,1]],[[0,0,1,1]],.5)['tp']==1
assert not scoring.parse('[0,0,1000,1000]',{'width':440,'height':440})[0]
free=shutil.disk_usage(root).free/2**30;assert free>=20
(root/'实验说明.md').write_text('本轮由用户最新“可以，，继续完成项目”授权，旧两次改善已结束不改。本轮只检验原答案CE+lambda0.25继续/结束边界CE；两类系数仅由每折固定240图计划得出。语言q/v LoRA初始SHA与原63.53%模型相同，视觉编码器和投影器冻结。原图、提示、顺序、seed26、AdamW1e-4与final60完全配对。\n原计划多目标区域移植在实际4视图QA中发现矩形亮度接缝，已于任何优化前拒绝，360派生输入未用于训练；剩余4图没有宣称读过。历史代码和规则完整保留，不改原数据或伪造自然标注。\n当前预算180实际正式更新，3实际人工预检，39新生成，另78教师强制离线前向。3final锁定后才实际39图生成；GT答案仅后续机制诊断使用，不传给generate。未做GLPO/RL或新集合检测头，不主张普通token重权重具有顶会创新。\n历史39图45框28日期反复开发，日期OOF不是新事件盲测，也没有专家负图部署验证。只认固定strict IoU>.5；.3/.7补充不替代主结果。不同种子和更多训练不自动追加。\n',encoding='utf-8')
(root/'review/后续检查说明.md').write_text('先读protocol、review/work_status、launch/process、results/pipeline_status、train_status/eval_status、各fold/run_status及日志。新预算180正式+3人工+39生成+78无优化教师强制诊断。旧成果与原数据只读；360派生拼接未训练。无并行GPU作业，不重复launch。\nsource/code/data/protocol/本说明与预检绑定后不编辑或绕SHA；失败先确认原PID退出并保留账本/错误。原计划没有重放预算，不隐去实际执行数。\n训练、评估、机制、审计均exit0后，实际打开六预登记病例，记录真实观察和最终SHA，完成本地验收与复现清单。不是独立P2或整个项目完成，不自动追加下一轮。缺少新事件/专家完整标注仍须在阶段报告如实说明。\n',encoding='utf-8')
checks={'state':'ready_for_formal_freeze','assets':assets,'same_model_language_initialization':pre['initial_adapter_sha256'],'same_all_frozen_base_values':pre['frozen_state_sha256'],'paired_original_images':39,'paired_plan_updates':180,'paired_sample_forwards':720,'used_augmented_images':0,'preflight_artificial_actual':3,'preflight_real':0,'preflight_loss_gradient_error':pre['uniform_plus_boundary_microbatch_gradient_error'],'active_training_coefficients':active,'free_D_GiB':free,'only_nonlearning_diagnostic_section_added_after_preflight':True,'time':c.utc()};dump(root/'review/prelaunch_checks.json',checks)
for path in list((root/'code').glob('*.py'))+[root/'review/audit_results.py']:ast.parse(path.read_text(encoding='utf-8-sig'))
files=[f for folder in ['code','data','deps'] for f in (root/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']+[root/'protocol.json',root/'实验说明.md',root/'review/后续检查说明.md',root/'review/preflight.json',root/'review/preflight_protocol.json',root/'review/active_CPU_precheck.json',root/'review/prelaunch_checks.json',root/'review/rejected_augmentation.json',root/'review/authorization.json',root/'review/audit_results.py',root/'review/related_work.md']
entries=[{'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':c.sha(f)} for f in sorted(files)];dump(root/'binding.json',{'state':'boundary_only_real_images_frozen_before_formal_training','files':entries,'formal_updates_limit':180,'artificial_actual_updates':3,'new_generate_limit':39,'teacher_forced_forward_limit':78,'rejected_paste_not_trained':True,'created_utc':c.utc()})
dump(root/'review/work_status.json',{'state':'ready_for_launch','binding_sha256':c.sha(root/'binding.json'),'formal_actual_updates':0,'preflight_artificial_actual_updates':3,'formal_limit':180,'rejected_paste':True});dump(root/'review/milestones.json',{'events':[{'event':'paste_rejected_actual4_views_before_training','time':c.utc()},{'event':'GPU_preflight_pass','time':c.utc(),'actual_artificial_updates':3}]})
print(json.dumps({'state':'ready_for_launch','binding_sha256':c.sha(root/'binding.json'),'bound_files':len(entries),'formal180':True,'rejected_paste':True},ensure_ascii=True),flush=True)
