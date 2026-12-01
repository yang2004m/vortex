from pathlib import Path
import sys,json,shutil,hashlib,ast
new=Path(sys.argv[1]);old=Path(sys.argv[2])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
oldbinding=json.loads((old/'binding.json').read_text(encoding='utf-8'))
for e in oldbinding['files']:assert sha(old/e['path'])==e['sha256']
assert json.loads((old/'review/local_acceptance.json').read_text(encoding='utf-8'))['local_numeric_audit_pass']
shutil.copytree(old/'deps',new/'deps',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['legacy39.json','train_fold_0.json','train_fold_1.json','train_fold_2.json','eval_fold_0.json','eval_fold_1.json','eval_fold_2.json','plan_fold_0.json','plan_fold_1.json','plan_fold_2.json','two_registered_cases.json']:
 shutil.copyfile(old/'data'/name,new/'data'/name)
rows=json.loads((old/'results/scored_predictions.json').read_text(encoding='utf-8'))['records']
refs=[r for r in rows if r['arm'] in ['sft_qwen','dedicated448_seed26']];assert len(refs)==78
for r in refs:
 if r['arm']=='sft_qwen':r['arm']='uniform_sft60_reused'
dump(new/'data/reference_models.json',{'source_root':str(old),'source_scored_path':str(old/'results/scored_predictions.json'),'source_scored_sha256':sha(old/'results/scored_predictions.json'),'source_binding_sha256':sha(old/'binding.json'),'source_final_lock_path':str(old/'results/finals.lock.json'),'source_final_lock_sha256':sha(old/'results/finals.lock.json'),'source_acceptance_sha256':sha(old/'review/local_acceptance.json'),'records':refs,'reference_reused':True})
allowed=json.loads((old/'review/mode_transition_diagnostic.json').read_text(encoding='utf-8'))['outcomes'][0]['changed_bias_names'];assert len(allowed)==80
dump(new/'data/runtime_bias_contract.json',{'allowed_exact_dtype_transition_keys':allowed,'source_diagnostic_path':str(old/'review/mode_transition_diagnostic.json'),'source_sha256':sha(old/'review/mode_transition_diagnostic.json'),'canonical_dtype':'torch.float16','condition':'Only these80 frozen bias tensors may have float16/float32 dtype changes; require exact float16 roundtrip, canonical hash of all frozen values must stay fixed. No actual computation dtype is changed by this guard.'})
p=json.loads((old/'protocol.json').read_text(encoding='utf-8'))
p['authorization']='User approved improving ability using the proposed controlled multi-target balancing experiment. One bounded new comparison, no automatic visual tuning, no student distillation.'
p['experiment']='target_count_weighted_SFT60_vs_reused_uniform_SFT60'
p['reference_root']=str(old);p['reference_initial_adapter_sha256']=json.loads((old/'results/finals.lock.json').read_text(encoding='utf-8'))['initial_adapter_sha256']
p['treatment']={'only_learning_change':'per-image answer CE weight equals that image GT box count divided by mean GT count across this fold TRAIN images; mean four weighted image losses per optimizer update','weights_use':'only per-fold train manifest; no heldout loss or tuning','sampling':'identical old per-step sample order; no oversampling, no augmentation','total_loss_scale':'mean weight over each entire train-fold dataset is exactly1','expected_means':{}}
for fold in range(3):
 train=json.loads((new/('data/train_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'];p['treatment']['expected_means'][str(fold)]=sum(len(r['boxes']) for r in train)/len(train)
p['supervision']['loss_normalization']='mean answer-token CE per image, multiply n_GT/mean_train_n_GT, arithmetic mean of four images'
p['quantization']['frozen_guard']='canonical SHA for all frozen tensors, with exact fp16/fp32 numerical equivalence only on signed80 bias keys; also persist raw terminal digest before checks'
p['eval']={'new_oof_images':39,'old_uniform_reused_images':39,'old_dedicated_reused_images':39,'generation_call_limit':39,'all_new_finals_locked_before_new_inference':True,'primary_comparison':'weighted60 vs uniform60 same3datefolds seed26; dedicated448 seed26 contextual reference','primary_iou':0.5,'supplementary_iou':[0.3,0.7]}
p['preflight']={'artificial_only_optimizer_updates_max':3,'real_preflight_updates':0,'exact_disk_resume_next_step':True,'train_to_infer_mode_value_guard':True,'weighted_loss_microbatch_gradient_fixture':True,'initialization_from_probe':False}
p['budget'].update(formal_optimizer_updates_max=180,artificial_preflight_updates_max=3,generation_call_limit=39,new_disk_GiB=2,formal_wall_seconds_max=7200,no_search=True)
p['limitations'].append('Multi-target balancing is an exploratory ordinary training change motivated by previously inspected historical OOF errors; not a novel paper method, nested blind validation, or deployment negative evaluation.')
dump(new/'protocol.json',p)
for name in ['common.py','train.py','driver.py']:shutil.copyfile(old/'code'/name,new/'code'/name)
# Replace only the intended supervision weighting and improve the already diagnosed numerical guard.
f=new/'code/common.py';s=f.read_text(encoding='utf-8-sig')
s=s.replace("opt.zero_grad(set_to_none=True);losses=[]", "opt.zero_grad(set_to_none=True);losses=[];weights=[float(e.get('weight',1.0)) for e in examples];assert all(math.isfinite(w) and w>0 for w in weights)")
s=s.replace(' for e in examples:', ' for index,e in enumerate(examples):')
s=s.replace('scale.scale(loss/len(examples)).backward()', 'scale.scale(loss*weights[index]/len(examples)).backward()')
s=s.replace("return {'loss':sum(losses)/len(losses),'image_losses':losses", "return {'loss':sum(w*l for w,l in zip(weights,losses))/len(losses),'unweighted_loss':sum(losses)/len(losses),'image_weights':weights,'image_losses':losses")
s+='''
def frozen_value_sha(model):
 allowed=set(json.loads((ROOT/'data/runtime_bias_contract.json').read_text(encoding='utf-8'))['allowed_exact_dtype_transition_keys']);sd=model.state_dict();assert allowed.issubset(sd)
 h=hashlib.sha256()
 for n in sorted(sd):
  if '.lora_' in n:continue
  v=sd[n];h.update(n.encode())
  if n in allowed:
   assert v.dtype in [torch.float16,torch.float32]
   x=v.detach().cpu();half=x.half();assert torch.equal(x.float(),half.float()),'Inexact frozen bias change: '+n
   h.update(tensor_sha(half).encode())
  else:h.update(tensor_sha(v).encode())
 return h.hexdigest()
'''
f.write_text(s,encoding='utf-8')
# Paired old order and raw input unchanged; weights are computed from train records only.
f=new/'code/train.py';s=f.read_text(encoding='utf-8-sig').replace('frozen_sha(model)','frozen_value_sha(model)')
s=s.replace("cache={r['id']:prepare_record(proc,r,True) for r in records};byid=", "mean_count=sum(len(r['boxes']) for r in records)/len(records);assert mean_count==P['treatment']['expected_means'][str(fold)]\n  cache={r['id']:prepare_record(proc,r,True) for r in records}\n  for r in records:cache[r['id']]['weight']=len(r['boxes'])/mean_count\n  byid=")
s=s.replace("'target':cache[r['id']]['target'],", "'target':cache[r['id']]['target'],'gt_count':len(r['boxes']),'loss_weight':cache[r['id']]['weight'],'mean_train_gt_count':mean_count,")
s=s.replace("'input_sha256':[cache[i]['input_sha256'] for i in ids],", "'input_sha256':[cache[i]['input_sha256'] for i in ids],'loss_weights':[cache[i]['weight'] for i in ids],")
s=s.replace("'generation_calls':0,", "'generation_calls':0,'treatment':'target_count_weighted',")
s=s.replace("assert initial_sha==pre['initial_adapter_sha256'];", "assert initial_sha==pre['initial_adapter_sha256']==P['reference_initial_adapter_sha256'];")
f.write_text(s,encoding='utf-8')
# Later evaluation and audit are new, use durable exit receipts and exactly39 new outputs.
s=(new/'code/driver.py').read_text(encoding='utf-8-sig').replace("('local_audit','review/audit_results.py',600)","('local_audit','review/audit_results.py',900)")
(new/'code/driver.py').write_text(s,encoding='utf-8')
for q in (new/'code').glob('*.py'):ast.parse(q.read_text(encoding='utf-8-sig'))
dump(new/'review/work_status.json',{'state':'implementation_preflight_pending','formal_updates':0,'new_generation_calls':0,'old_reference_reused':True})
dump(new/'review/milestones.json',{'events':[]})
print(json.dumps({'source_old_binding':sha(old/'binding.json'),'mean_train_gt_count':p['treatment']['expected_means'],'allowed_bias_keys':len(allowed),'ready_for_preflight':True},ensure_ascii=True))

