from pathlib import Path
import sys,json,ast,shutil
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'code'))
from common import *
from transformers import AutoProcessor
import importlib.util
old=Path(P['reference_root']);pre=json.loads((root/'review/preflight.json').read_text(encoding='utf-8'));oldpre=json.loads((old/'review/preflight.json').read_text(encoding='utf-8'));oldmode=json.loads((old/'review/mode_transition_diagnostic.json').read_text(encoding='utf-8'))
assert pre['state']=='preflight_pass' and pre['artificial_optimizer_updates']==3
assert pre['raw_frozen_train_sha256']==oldpre['frozen_state_sha256'];assert all(pre['raw_frozen_infer_sha256']==r['inference_frozen_state_sha256'] for r in oldmode['outcomes'])
assert pre['initial_adapter_sha256']==P['reference_initial_adapter_sha256']
proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=50176,max_pixels=200704,local_files_only=True);ip=proc.image_processor;ip.min_pixels=50176;ip.max_pixels=200704;ip.size={'shortest_edge':50176,'longest_edge':200704}
rs=json.loads((root/'data/legacy39.json').read_text(encoding='utf-8'))['records'];original={r['id']:r for r in json.loads((old/'review/all39_cpu_input_precheck.json').read_text(encoding='utf-8'))['records']};checks=[]
for r in rs:
 e=prepare_record(proc,r,True);assert e['input_sha256']==original[r['id']]['input_sha256'] and e['target']==original[r['id']]['target'];checks.append({'id':r['id'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_len':e['answer_len'],'grid':e['grid']})
dump(root/'review/input_precheck.json',{'state':'all39_byte_paired_with_parent','records':checks})
outputs=json.loads((old/'review/recovered_raw_predictions.json').read_text(encoding='utf-8'))['records'];sig=[{k:r[k] for k in ['id','input_sha256','image_sha256','grid']} for r in outputs if r['arm']=='sft_qwen'];assert len(sig)==39
dump(root/'data/reference_input_signatures.json',{'records':sig,'source_path':str(old/'review/recovered_raw_predictions.json'),'source_sha256':sha(old/'review/recovered_raw_predictions.json')})
ids=[r['id'] for r in sorted(rs,key=lambda r:r['id']) if len(r['boxes'])>1];ids+=json.loads((root/'data/two_registered_cases.json').read_text(encoding='utf-8'))['ids'];ids=list(dict.fromkeys(ids));assert len(ids)==6
dump(root/'data/visual_case_ids.json',{'ids':ids,'selection':'all5 historical multi-target cases plus the original single hard case; fixed before results'})
for f in range(3):
 assert sha(root/('data/plan_fold_'+str(f)+'.json'))==sha(old/('data/plan_fold_'+str(f)+'.json'))
 tr=json.loads((root/('data/train_fold_'+str(f)+'.json')).read_text(encoding='utf-8'))['records'];te=json.loads((root/('data/eval_fold_'+str(f)+'.json')).read_text(encoding='utf-8'))['records'];assert set(r['group_id'] for r in tr).isdisjoint(r['group_id'] for r in te)
 assert len(tr)+len(te)==39 and all('boxes' not in r for r in te)
asset=verify_source_files()
spec=importlib.util.spec_from_file_location('aud',root/'review/audit_results.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
assert a.match([[0,0,10,10]],[[0,0,10,10]])['tp']==1 and a.match([[0,0,5,10]],[[0,0,10,10]])['tp']==0
assert a.match([[0,0,10,10],[0,0,10,10]],[[0,0,10,10]])['fp']==1
assert not a.parse('[100,100,200,200]',rs[0])[0] and len(a.parse('[100,100,200,200]',rs[0],True)[0])==1
sources=list((root/'code').glob('*.py'))+list((root/'data').glob('*.json'))+[root/'protocol.json',root/'review/preflight.json',root/'review/input_precheck.json',root/'review/audit_results.py']
for f in sources:
 if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8-sig'))
sources+=[f for f in (root/'deps').rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']
entries=[{'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(sources)]
dump(root/'binding.json',{'state':'frozen_before_real_training','files':entries,'old_binding_sha256':sha(old/'binding.json'),'official_assets':asset,'formal_updates_before_binding':0,'new_generation_before_binding':0,'created_utc':utc()})
dump(root/'review/prelaunch_checks.json',{'state':'pass','all39_input_and_answer_identical_to_uniform_control':True,'all720_planned_order_same':True,'old_and_new_raw_train_and_infer_frozen_states_identical':True,'exact_only80_bias_contract':True,'date_exclusion':True,'frozen_items':len(entries),'D_free_GiB':shutil.disk_usage(root).free/2**30})
dump(root/'review/work_status.json',{'state':'ready_for_launch','binding_sha256':sha(root/'binding.json'),'formal_updates':0,'new_generations':0,'preflight_artificial_updates':3})
(root/'review/后续检查说明.md').write_text('本轮用户已批准提升能力，单独验证多目标损失均衡。新目录独立，原63.53%和旧74.42%对照只读复用。每折权重=图GT数/该折训练图平均GT数，四微图加权损失仍除4；逐步图片顺序、初始化、模型、LoRA、提示、学习率和60步全部保持原对照。原3fold seed26共180新更新；最多39次新generate；不自动追加轮次或视觉适配，不做阈值/提示/权重择优。全部3final锁后统一OOF。原39图已反复开发，结果仅内部探索。\n先看launch.json、process.json、results/pipeline_status.json、train_status/eval_status、各fold/run_status和logs。driver.lock防重复，勿擅删。原绑定code/data/protocol/deps/preflight/audit不可运行中编辑或绕SHA。80已受签的bias只允许精确fp16/fp32变化，保存原始与canonical数值SHA；不能放宽数值检查。失败保存日志/receipt/实际执行数后再判断，不重复启动或隐去重放。\n完成后核验training/evaluation/local_audit_exit均0，再实际打开6个预登记病例图，保存真实观察和最终SHA/复现清单/本轮本地验收。不能冒称独立P2或整个研究项目完成。所有新产物D盘，不删旧文件。\n',encoding='utf-8')
print(json.dumps({'state':'ready','binding_sha256':sha(root/'binding.json'),'files':len(entries),'real_updates':0,'old_input_pair_checks':39,'generation_limit':39},ensure_ascii=True))
