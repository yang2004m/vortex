from pathlib import Path
import sys,json,hashlib,ast,shutil,datetime,importlib.util
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/'code'))
import common as c

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return c.sha(p)
assert not (root/'binding.json').exists() and not (root/'results/optimizer_journal.jsonl').exists()
p=read(root/'protocol.json');pre=read(root/'review/preflight.json');prior=Path(p['reference_root']);weighted=Path(p['prior_null_weighted_root'])
assert pre['state']=='preflight_pass' and pre['artificial_optimizer_updates']==3 and pre['real_optimizer_updates']==pre['generation_calls']==0
assert all(pre['exact_next_update_after_disk_resume'].values()) and pre['train_and_infer_exact_frozen_values_pass']
assert pre['language_initial_sha256']==p['reference_initial_adapter_sha256']
assert pre['frozen_state_sha256']==read(weighted/'review/preflight.json')['frozen_state_sha256']
info=pre['model_info'];assert len(info['target_modules'])==74 and len(info['trainable_names'])==148 and info['trainable_elements']==3067904
assert sum('.visual.merger.' in n for n in info['trainable_names'])==4 and sum('.language_model.' in n for n in info['trainable_names'])==144
assert len(pre['visual_merger_B_gradients'])==2 and all(v>0 for v in pre['visual_merger_B_gradients'].values())
assert pre['artificial_weights']==[1.0]*4
assets=c.verify_source_files()
for e in read(weighted/'binding.json')['files']:assert sha(weighted/e['path'])==e['sha256']
assert read(weighted/'review/local_acceptance.json')['formal_actual_updates_all_attempts']==190
# Full39 CPU input and target pairing; no optimizer steps or model generation.
from transformers import AutoProcessor
proc=AutoProcessor.from_pretrained(p['model_path'],min_pixels=p['input']['min_pixels'],max_pixels=p['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
ip=proc.image_processor;ip.min_pixels=p['input']['min_pixels'];ip.max_pixels=p['input']['max_pixels'];ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
legacy=read(root/'data/legacy39.json')['records'];old={r['id']:r for r in read(prior/'review/all39_cpu_input_precheck.json')['records']};inference_refs={r['id']:r for r in read(root/'data/reference_input_signatures.json')['records']}
rows=[]
for r in legacy:
 e=c.prepare_record(proc,r,True);assert e['input_sha256']==old[r['id']]['input_sha256'] and e['target']==old[r['id']]['target']
 q=c.prepare_record(proc,r,False);assert q['input_sha256']==inference_refs[r['id']]['input_sha256']
 rows.append({'id':r['id'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_len':e['answer_len'],'grid':e['grid'],'inference_input_sha256':q['input_sha256']})
assert len(rows)==39 and sum(len(r['boxes']) for r in legacy)==45
for fold in range(3):
 for prefix in ['train','eval','plan']:
  name='data/'+prefix+'_fold_'+str(fold)+'.json';assert (root/name).read_bytes()==(weighted/name).read_bytes()
 train=read(root/('data/train_fold_'+str(fold)+'.json'))['records'];held=read(root/('data/eval_fold_'+str(fold)+'.json'))['records'];assert set(r['group_id'] for r in train).isdisjoint(r['group_id'] for r in held)
 assert all('boxes' not in r for r in held)
dump(root/'review/input_precheck.json',{'state':'all39_supervised_and_inference_byte_paired_with_original_uniform_reference','records':rows,'real_optimizer_updates':0,'generation_calls':0})
# Independent arithmetic check of uniform microbatch accumulation, without optimizer update.
torch=c.torch;torch.manual_seed(11);toy=torch.nn.Linear(5,3,bias=False,dtype=torch.float64);x=torch.randn(4,5,dtype=torch.float64);y=torch.tensor([0,1,2,0]);loss=torch.nn.functional.cross_entropy(toy(x),y);g=torch.autograd.grad(loss,toy.weight)[0];toy.zero_grad()
for i in range(4):(torch.nn.functional.cross_entropy(toy(x[i:i+1]),y[i:i+1])/4).backward()
error=float((g-toy.weight.grad).abs().max());assert error<1e-12
spec=importlib.util.spec_from_file_location('audit',root/'review/audit_results.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
assert audit.match([[0,0,2,1]],[[0,0,1,1]],.5)['tp']==0 and audit.match([[0,0,1,1]],[[0,0,1,1]],.5)['tp']==1
r={'width':440,'height':440};assert audit.parse('[0,0,1000,1000]',r)[0]==[] and len(audit.parse('[0,0,1000,1000]',r,True)[0])==1
free=shutil.disk_usage(root).free/2**30;assert free>=p['budget']['free_disk_floor_GiB']
checks={'state':'ready_for_formal_freeze','preflight_real_updates':0,'preflight_artificial_actual_updates':3,'paired_supervised_inputs':39,'paired_inference_inputs':39,'paired_training_plan_updates':180,'paired_plan_sample_forwards':720,'source_assets':assets,'frozen_base_numerical_sha_identical_to_uniform_reference':True,'language_lora_initial_sha_identical_to_uniform_reference':True,'trainable_elements':info['trainable_elements'],'trainable_modules':74,'uniform_microbatch_gradient_max_error':error,'strict_iou_and_format_fixtures_pass':True,'disk_free_GiB':free,'old_weighted_null_trial_preserved':True,'formal_updates_this_trial_max':180,'formal_actual_all_improvement_trials_max':370,'artificial_all_improvement_trials_max':6,'no_automatic_third_trial':True,'time':c.utc()}
dump(root/'review/prelaunch_checks.json',checks)
(root/'实验说明.md').write_text('本轮为已批准改善能力工作的第二个且最后一个有界对照。上轮多目标加权主F1仍63.53%，保持全部负结果与IO恢复记录。新轮独立恢复均匀图像损失，只增加现有主视觉投影器两个线性层的rank8 LoRA；视觉Transformer/deepstack及原权重冻结，语言LoRA初始化与原始对照完整相同。\n固定历史39图45框28日期三折、seed26、各final60。按原顺序训练共180次优化、720图片前向，3final锁后39次新生成。输入、目标、提示、学习率与原始均匀SFT一致。既有均匀SFT和专用448对照只读复用。不是独立新事件验证；没有专家真负图，也不声称通用算法创新。\n预检实际3次人工图优化，模型不作正式初始化；原始视觉主投影LoRA_B两处梯度非零，完整磁盘恢复下一步adapter/optimizer/scaler/RNG逐位相同；80偏置仅允许精确半精度等值转换，两处新wrapper只规范键名，不改变数值。正式运行绑定后不改源/协议/数据/预检；所有修复另受签保留失败。\n不做第三轮，不追阈值/提示/步数/种子。当前新增正式优化上限180；与上一阶段190实际合计370，人工合计6，新生成合计78。所有新产物D盘，原数据/旧训练/叫停图库不动。data/io_recovery_history.json为上一阶段复制的历史来源说明，本轮无重放不使用该文件控制训练。\n',encoding='utf-8')
(root/'review/后续检查说明.md').write_text('先读protocol、launch、process、results/pipeline_status、train_status/eval_status、各fold/run_status与日志。不要重复启动。绑定文件均冻结，不在运行中修改。已批准GPU和39图日期组交叉验证无需重复询问。\n本轮3人工预检+180正式上限+39生成上限，无自动第三轮。上轮实际190正式含IO失败10与重放，另根完整保留；本轮无自动重放预算。若失败先核实全部训练进程退出，保留错误/账本/日志，不能混结果或绕签名。\n训练/评估/审计均exit0后必须实际打开六预登记病例，核框/文字/尺度与结论；保存观察与最终SHA，再生成复现清单及本地验收。不声称独立P2或整个项目完成。若新轮仍无改进如实停止并汇报，不加第三轮。\n',encoding='utf-8')
files=[f for folder in ['code','data','deps'] for f in (root/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']+[root/'protocol.json',root/'实验说明.md',root/'review/后续检查说明.md',root/'review/preflight.json',root/'review/input_precheck.json',root/'review/prelaunch_checks.json',root/'review/audit_results.py']
entries=[{'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(files)]
for q in list((root/'code').glob('*.py'))+[root/'review/audit_results.py']:ast.parse(q.read_text(encoding='utf-8-sig'))
dump(root/'binding.json',{'state':'visual_main_merger_lora_frozen_before_formal_launch','files':entries,'reference_initial_language_adapter_sha256':p['reference_initial_adapter_sha256'],'new_initial_full_adapter_sha256':pre['initial_adapter_sha256'],'canonical_frozen_base_sha256':pre['frozen_state_sha256'],'formal_update_limit':180,'all_improvement_formal_actual_limit':370,'preflight_updates_actual':3,'new_generate_limit':39,'created_utc':c.utc()})
dump(root/'review/work_status.json',{'state':'ready_for_formal_launch','preflight_pass':True,'formal_actual_updates_this_trial':0,'formal_update_limit':180,'binding_sha256':sha(root/'binding.json'),'whole_improvement_formal_cap':370,'independent_P2':False})
dump(root/'review/milestones.json',{'events':[{'event':'visual_preflight_pass','time':c.utc(),'artificial_updates':3,'peak_reserved_MiB':pre['peak_reserved_MiB']}]})
print(json.dumps({'state':'ready_for_formal_launch','binding_sha256':sha(root/'binding.json'),'frozen_files':len(entries),'preflight_initial_language_same':True,'visual_gradients':pre['visual_merger_B_gradients'],'asset_files':assets['files'],'free_D_GiB':free},ensure_ascii=True),flush=True)
