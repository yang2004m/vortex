from pathlib import Path
import json,shutil,hashlib,random,sys
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
S=R.parent/'领域文本辅助定位验证_20261024'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for z in iter(lambda:f.read(8*1024*1024),b''):h.update(z)
 return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
for n in ('code','data','results','review','logs','tmp','cache'): (R/n).mkdir()
assert read(S/'review/end_to_end_completion.json')['state']=='COMPLETE_BOUNDED_VALIDATION'
for ent in read(S/'binding.json')['files']:
 p=Path(ent['path']);p=p if p.is_absolute() else S/p
 assert p.stat().st_size==ent['bytes'] and sha(p)==ent['sha256'],str(p)
for n in ('common.py','metrics.py'):shutil.copyfile(S/'code'/n,R/'code'/n)
shutil.copytree(S/'deps',R/'deps',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for n in ('train.json','eval_inputs.json','eval_labels.json','split.json','prompts.json','input_manifest.json','runtime_bias_contract.json','knowledge_sources.json'):
 shutil.copyfile(S/'data'/n,R/'data'/n)
for n in ('preflight.json','numeric_audit.json','grouped_metric_definition.json','grouped_metric_audit.json','visual_cases.json'):
 shutil.copyfile(S/'review'/n,R/'review'/('pilot_'+n))
train=read(R/'data/train.json')['records'];ev=read(R/'data/eval_labels.json')['records']
assert len(train)==275 and len(ev)==46
pool=[];rng=random.Random(26)
while len(pool)<4800:
 ids=sorted(r['id'] for r in train);rng.shuffle(ids);pool+=ids
order=[pool[i:i+4] for i in range(0,4800,4)]
assert order[:120]==read(S/'data/order.json')['ids_by_update']
dump(R/'data/order.json',{'ids_by_update':order,'first120_exactly_equal_to_pilot':True,'all_arms_paired':True,'fixed_total_updates_each':1200})
P=read(S/'protocol.json');P['experiment']='fixed-budget long continuation; training duration as sole change';P['authorization']='User approved long GPU training and stage-by-stage analysis on 2026-10-24. All previous experiments remain read-only.'
P['source_pilot_root']=str(S);P['source_pilot_binding_sha256']=sha(S/'binding.json')
P['training'].update(updates_each=1200,final_step=1200,checkpoints=[200,300,400,600,800,900,1000,1200],source='Exact continuation from each signed original pilot step120 adapter/optimizer/scaler/RNG; first120 already executed, no retraining')
P['evaluation']={'inputs':'data/eval_inputs.json','labels':'data/eval_labels.json','same_arm_text_train_and_inference':True,'whole_image_once':True,'stages':[120,300,600,900,1200],'new_stages':[300,600,900,1200],'all_stage_checkpoints_locked_before_any_new_generation':True,'max_calls':552,'pilot120_cached_predictions':138,'role':'46 previously consumed date-heldout images are now development-curve data, never fresh test data','checkpoint_selection':'No best checkpoint selected; fixed final1200 is endpoint, report all stages','grouping':'human GT count:1 single ordinary pooled box F1;>=2 image any-hit localization F1;0 negative FP/image and valid empty rate; retain all-target F1','multi_any_hit':'if any strict IoU>threshold TP1 FP0 FN0 ignoring extra predictions; otherwise FN1 and FP1 only if at least one valid box','strict_iou':True,'thresholds':[.3,.5,.7]}
P['scoring']['comparison']='strict IoU>threshold; one-to-one global highest IoU greedy; pooled counts on all46; human-count groups separately'
P['budget']={'nominal_new_optimizer_updates':3240,'new_optimizer_start_limit_including_manual_recovery':3480,'continuation_start':120,'artificial_preflight_optimizer_updates_max':3,'real_preflight_updates':0,'new_generation_max':552,'preflight_generations':0,'wall_seconds_max':28800,'new_disk_GiB':4,'disk_free_floor_GiB':20,'no_automatic_third_experiment':True,'no_hidden_replay':True,'resume_requires_confirmed_previous_exit':True}
P['decision']={'endpoint':'fixed final1200, not whichever stage scores best','analysis':'Describe F1, recall, FP, all grouping metrics and train CE over all5 stages; compare B-A/B-C only within identical stages; report every reversal','no_fresh_blind_test_claim':True,'no_automatic_architecture_or_prompt_change':True}
P['limitations']+=['Continuation and larger budget were proposed after viewing the pilot results, so this is a prospective development study with no new blind holdout','Only language q/v LoRA trainable; frozen vision encoder unchanged','Repeated development evaluations must not be represented as independent tests or top-paper evidence','Nominal long trajectory includes reused120 steps per arm; new real updates3240, prior pilot360 reported separately']
dump(R/'protocol.json',P)
sources=[]
for arm in P['arms']:
 p=S/'results/runs'/arm/'step_120.pt';receipt=read(S/'results/runs'/arm/'step_120_receipt.json')
 assert sha(p)==receipt['file_sha256']
 sources.append({'arm':arm,'path':str(p),'sha256':sha(p),'adapter_state_sha256':receipt['adapter_state_sha256'],'source_step':120,'source_receipt_path':str(S/'results/runs'/arm/'step_120_receipt.json'),'source_receipt_sha256':sha(S/'results/runs'/arm/'step_120_receipt.json')})
dump(R/'data/continuation_sources.json',{'pilot_binding_sha256':sha(S/'binding.json'),'sources':sources})
hist=[{'name':'原语言LoRA历史39图','images':39,'targets':45,'f1':.6352941176470588,'training_images_per_model':[26,27,25],'steps_each':60,'batch':4,'equivalent_passes':[240/26,240/27,240/25],'scope':'original whole-date3fold OOF; historical internal development'}, {'name':'视觉投影适配历史39图','images':39,'targets':45,'f1':.6428571428571429,'scope':'different model adds visual merger adaptation; not identical architecture to current language-only arms'}, {'name':'原语言LoRA历史单框子集复现','images':34,'targets':34,'f1':.7352941176470589,'scope':'34/34 raw outputs exactly reproduced; conditional single-target subset, not full39'}, {'name':'原语言LoRA旧权重在本轮46图上的参考','images':46,'targets':48,'f1':.5306122448979592,'scope':'cached original generation on same46 reviewed images; budgets and folds differ; model-assisted label bias possible'}, {'name':'本轮原120步基础组','images':46,'targets':48,'f1':.5176470588235295,'training_images_per_model':[275],'steps_each':120,'batch':4,'equivalent_passes':[480/275],'scope':'new fixed date split, all targets including negatives; compare original endpoint separately'}]
dump(R/'review/historical_metric_reconciliation.json',{'time':datetime.now(timezone.utc).isoformat(),'rows':hist,'sources':[{'path':str(p),'sha256':sha(p)} for p in [R.parent/'大模型少样本定位后训练_20261023/results/metrics.csv',R.parent/'视觉投影适配对照_20261023/results/metrics.csv',R.parent/'Qwen单目标复核_20261024/reports/单目标复核报告.md',S/'results/summary.json']],'conclusion':'No common-dataset monotonic degradation demonstrated. Distinguish data/annotation/cohort/architecture, and training image exposures. Language-only pilot sees275 samples1.75passes vs old25-27 around9passes. Old model on identical new46 is53.06%, currentA51.76%, so64-to52 is not a clean paired effect.'})
(R/'方案说明.md').write_text('''# 长程训练预算对照\n\n用户已批准较长GPU训练和效果分析。三组固定A基础指令/B领域文本/C等长度无关文本，从原各自120步完整检查点继续到1200步。只改变训练时长，原数据/标注/初始化轨迹/学习率/优化器/批次/提示/视觉冻结保持一致。\n\n新更新3240次，原360次单独记录；1200步约17.45遍275图。保留120、300、600、900、1200全部阶段，不挑最好权重冒充固定最终成绩。原46张已消费，明确作为内部开发曲线，不能叫新盲测。\n\n单框36图、多框6图、负图4图分别统计，严格IoU>0.5；多框按用户要求只需任意一框命中，额外预测不扣分，同时保留全部目标逐框F1和负图误检。\n\n旧63.53%是39图45框日期OOF，64.29%还更新了视觉投影；当前46图48框及用户审核框不同。原模型旧单框子集73.53%可逐字复现。旧模型在相同新46图参考53.06%，当前A为51.76%，不能把64→52当作同一测试上的逐次退步。\n\n全部产物在D盘；原实验与人工标注只读。冻结后禁止改训练代码/数据/协议或绕签名。失败保留错误和日志，确认原进程退出后才能同配置恢复；不删旧文件、不隐去重放。最终本地核验为同作者检查，不冒充独立专家评阅。\n''',encoding='utf-8')
dump(R/'review/setup_receipt.json',{'time':datetime.now(timezone.utc).isoformat(),'state':'prepared_pending_preflight','root':str(R),'source_pilot_root':str(S),'source_binding_sha256':sha(S/'binding.json'),'source_pilot_complete':True,'first120_order_exact':True,'train_images':275,'development_images':46,'new_updates_nominal':3240,'fixed_end':1200,'stage_generation_calls_new':552,'prior_actual_updates':360,'prior_synthetic_updates':3,'prior_synthetic_generations':1,'same_train_data_and_prompts':True,'old_originals_modified':False,'free_disk_GiB':shutil.disk_usage(R).free/2**30})
print(json.dumps({'new_root':str(R),'new_updates':3240,'stages':[120,300,600,900,1200],'free_GiB':shutil.disk_usage(R).free/2**30},ensure_ascii=True))
