from pathlib import Path
import json,hashlib,sys,shutil,ast
new=Path(sys.argv[1]);parent=Path(sys.argv[2]);uniform=Path(sys.argv[3])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
b=json.loads((parent/'binding.json').read_text(encoding='utf-8'))
for e in b['files']:
 f=parent/e['path'];assert sha(f)==e['sha256'];dst=new/e['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dst)
# Protocol: second and last bounded approved improvement route, no weighting carried over.
p=json.loads((uniform/'protocol.json').read_text(encoding='utf-8'));p['authorization']='User approved improving performance after discussion: first multi-target balancing, then separately test small visual projection adaptation if insufficient. The completed balancing comparison was null. This is the second and last bounded improvement trial, no third search.'
p['experiment']='uniform_SFT60_plus_main_visual_merger_LoRA_vs_reused_uniform_SFT60';p['reference_root']=str(uniform);p['prior_null_weighted_root']=str(parent);p['reference_initial_adapter_sha256']=json.loads((uniform/'results/finals.lock.json').read_text(encoding='utf-8'))['initial_adapter_sha256']
p['adapter']['language_target_regex']=p['adapter']['target_regex'];p['adapter']['target_regex']=r'(model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)|model\.visual\.merger\.(linear_fc1|linear_fc2))';p['adapter']['expected_target_modules']=74
p['adapter']['vision_encoder_frozen']=True;p['adapter']['visual_main_merger_lora_trainable']=True;p['adapter']['visual_deepstack_mergers_frozen']=True;p['adapter']['base_all_frozen']=True;p['adapter']['language_init_identical_to_uniform_reference']=True
p['treatment']={'only_learning_change':'additional rank8 LoRA on the two existing MAIN visual-merger linear layers; language q/v LoRA initialization exactly identical to original reference; all per-image loss weights1','expected_means':{},'no_multi_target_reweighting':True,'no_new_branch':True,'vision_body_frozen':True,'extra_adapter_init_seed':20261023}
for fold in range(3):
 tr=json.loads((new/('data/train_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'];p['treatment']['expected_means'][str(fold)]=sum(len(r['boxes']) for r in tr)/len(tr)
p['quantization']['frozen_guard']='exact canonical numerical hash, only80 signed bias dtype equivalents and removal of two newly wrapped merger base_layer name segments; no actual weight value conversions by this guard'
p['eval']={'new_oof_images':39,'old_uniform_reused_images':39,'old_dedicated_reused_images':39,'generation_call_limit':39,'all_new_finals_locked_before_new_inference':True,'primary_iou':0.5,'supplementary_iou':[0.3,0.7]}
p['preflight']={'artificial_only_optimizer_updates_max':3,'real_preflight_updates':0,'exact_disk_resume_next_step':True,'visual_merger_nonzero_gradients_required':True,'both_mode_frozen_values_required':True,'not_used_as_initialization':True}
p['budget'].update(formal_optimizer_updates_max=180,artificial_preflight_updates_max=3,generation_call_limit=39,new_disk_GiB=2,formal_wall_seconds_max=7200,no_search=True)
p['whole_improvement_work_budget']={'completed_weighted_actual_updates':190,'this_visual_actual_updates_limit':180,'total_actual_formal_limit':370,'total_artificial_updates_limit':6,'total_new_generate_limit':78,'no_third_round':True}
p['limitations']=[s for s in p['limitations'] if 'adapter-only SFT' not in s]+['Visual transformer body and original projector weights frozen; only2main-merger LoRA modules and original72language modules learn. Pre-merger visual features remain untrained. Historical internal development only.']
dump(new/'protocol.json',p)
# All original reference/order and bias contracts remain exact copies.
for filename in ['common.py','train.py','evaluate.py']:
 s=(new/'code'/filename).read_text(encoding='utf-8-sig')
 if filename=='common.py':
  old=" cfg=LoraConfig(r=P['adapter']['rank'],lora_alpha=P['adapter']['alpha'],lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['target_regex'])\n model=get_peft_model(model,cfg)"
  replacement=""" cfg_language=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['language_target_regex'])
 language_model=get_peft_model(model,cfg_language);language_initial={n:v.detach().cpu().float().clone() for n,v in language_model.named_parameters() if v.requires_grad};assert state_sha(language_initial)==P['reference_initial_adapter_sha256']
 model=language_model.unload();del language_model
 if hasattr(model,'peft_config'):delattr(model,'peft_config')
 model.requires_grad_(False);seed_all(P['treatment']['extra_adapter_init_seed'])
 cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['target_regex']);model=get_peft_model(model,cfg)
 with torch.no_grad():
  for n,v in model.named_parameters():
   if v.requires_grad:
    v.data=v.data.float()
    if n in language_initial:v.copy_(language_initial[n].to(v.device))
 assert state_sha({n:v.detach().cpu() for n,v in model.named_parameters() if n in language_initial})==P['reference_initial_adapter_sha256']"""
  assert s.count(old)==1;s=s.replace(old,replacement)
  s=s.replace("all('.lora_' in n and '.language_model.' in n for n in train_names)","all('.lora_' in n and ('.language_model.' in n or '.visual.merger.' in n) for n in train_names)")
  s=s.replace("return model,proc,{'target_modules':names", "return model,proc,{'language_initial_sha256':state_sha(language_initial),'target_modules':names")
  s=s.replace("sd=model.state_dict();assert allowed.issubset(sd)","original=model.state_dict();sd={canonical_frozen_name(n):v for n,v in original.items()};assert len(sd)==len(original) and allowed.issubset(sd)")
  s+='''
def canonical_frozen_name(name):
 for layer in ['linear_fc1','linear_fc2']:
  prefix='base_model.model.model.visual.merger.'+layer+'.base_layer.'
  if name.startswith(prefix):return prefix.replace('.base_layer.','.')+name[len(prefix):]
 return name
'''
 elif filename=='train.py':
  s=s.replace("assert initial_sha==pre['initial_adapter_sha256']==P['reference_initial_adapter_sha256'];", "assert initial_sha==pre['initial_adapter_sha256'];assert info['language_initial_sha256']==P['reference_initial_adapter_sha256'];")
  s=s.replace("cache[r['id']]['weight']=len(r['boxes'])/mean_count", "cache[r['id']]['weight']=1.0").replace("'treatment':'target_count_weighted'","'treatment':'main_visual_merger_lora_uniform_loss'")
 elif filename=='evaluate.py':s=s.replace('weighted_sft60','vision_merger_sft60')
 (new/'code'/filename).write_text(s,encoding='utf-8')
# Preflight inherited checks, now tests the extra visual gradients and original uniform loss.
s=(new/'code/preflight.py').read_text(encoding='utf-8-sig').replace("assert initial_sha==P['reference_initial_adapter_sha256'];", "assert info['language_initial_sha256']==P['reference_initial_adapter_sha256'];")
s=s.replace("e['weight']=count/1.75", "e['weight']=1.0")
s=s.replace("if i==0:save_checkpoint(","if i==0:\n   visual_grad={n:float(v.grad.abs().sum()) for n,v in model.named_parameters() if '.visual.merger.' in n and '.lora_B.' in n};assert len(visual_grad)==2 and all(v>0 for v in visual_grad.values());status['visual_merger_B_gradients']=visual_grad\n   save_checkpoint(")
s=s.replace("model_info=info,steps=steps", "model_info=info,language_initial_sha256=info['language_initial_sha256'],steps=steps")
(new/'code/preflight.py').write_text(s,encoding='utf-8')
# Auditor: identical primary scoring, adapted parameter-count and uniform-weight checks; no replay in this independent trial.
s=(new/'review/audit_results.py').read_text(encoding='utf-8-sig');start=s.index(" recovery=read(ROOT/'data/io_recovery_history.json')");end=s.index(' train_audit=[]',start);s=s[:start]+s[end:]
s=s.replace('weighted_sft60','vision_merger_sft60').replace('len(c[\'adapter\'])==144','len(c[\'adapter\'])==148')
s=s.replace("c['loss_weight']==len(r['boxes'])/mean", "c['loss_weight']==1.0")
s=s.replace("[len(byid[z]['boxes'])/mean for z in a['ids']]", "[1.0 for z in a['ids']]")
s=s.replace('本轮只改变训练损失的图片权重：w_i=该图GT框数/本fold训练图平均GT框数；每步四图仍取加权损失之和除4。采样顺序、图像输入、监督答案、初始化、模型、LoRA、提示、60步、学习率、最终权重与IoU规则均保持原对照。','本轮只在现有主视觉投影器的两个线性层增加rank8 LoRA；语言LoRA初始化与原63.53%对照完全相同。损失恢复均匀权重，图片顺序、输入、答案、提示、60步和学习率保持配对。视觉Transformer、deepstack投影和所有原始权重冻结。')
s=s.replace('多目标均衡后训练对照报告','视觉主投影器适配对照报告').replace('视觉编码器/投影层仍冻结，只有语言q/v LoRA更新。普通损失加权不是新的论文贡献。','视觉编码器主体与原投影权重冻结，新增仅主投影器LoRA，语言q/v继续更新；不是新架构创新。').replace('权重只来自训练fold','权重统一为1').replace('144个LoRA张量','148个LoRA张量')
(new/'review/audit_results.py').write_text(s,encoding='utf-8')
# Use prior all39 CPU preprocessing, signed before original training; final freeze repeats verification.
for q in list((new/'code').glob('*.py'))+[new/'review/audit_results.py']:ast.parse(q.read_text(encoding='utf-8-sig'))
dump(new/'review/work_status.json',{'state':'visual_trial_preflight_pending','formal_updates':0,'new_generations':0,'prior_null_weighted_f1':0.6352941176470588})
dump(new/'review/milestones.json',{'events':[]})
print(json.dumps({'new_root':str(new),'target_modules':74,'expected_adapter_tensors':148,'main_merger_only':True,'no_weighted_loss':True},ensure_ascii=True))
