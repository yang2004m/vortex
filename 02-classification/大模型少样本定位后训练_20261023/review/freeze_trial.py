from pathlib import Path
import sys,json,hashlib,random,ast,shutil
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'code'))
from common import *
from transformers import AutoProcessor
import importlib.util
spec=importlib.util.spec_from_file_location('local_audit',root/'review/audit_results.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
assert a.match([[0,0,10,10]],[[0,0,10,10]],0.5)['tp']==1
assert a.match([[0,0,10,10],[0,0,10,10]],[[0,0,10,10]],0.5)['fp']==1
assert a.match([[0,0,5,10]],[[0,0,10,10]],0.5)['tp']==0
assert a.pooled([{'tp':2,'fp':1,'fn':1}])['f1']==2/3
fixture={'width':440,'height':440}
assert not a.parse('[100, 200, 300, 400]',fixture)[0]
assert len(a.parse('[100, 200, 300, 400]',fixture,True)[0])==1
assert len(a.parse('[[100, 200, 300, 400]]',fixture)[0])==1
assert not a.parse('[[true, 200, 300, 400]]',fixture)[0]
assert not a.parse('[[500, 200, 300, 400]]',fixture)[0]
# Check answer-only sliced causal loss against independently masked full logits.
g=torch.Generator().manual_seed(3);z=torch.randn(1,11,17,generator=g,dtype=torch.float64);ids=torch.randint(0,17,(1,11),generator=g);labels=ids.clone();labels[:,:7]=-100
full=torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,17),labels[:,1:].reshape(-1),ignore_index=-100)
part=torch.nn.functional.cross_entropy(z[:,-5:-1].reshape(-1,17),ids[:,-4:].reshape(-1));assert torch.equal(full,part)
proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=50176,max_pixels=200704,local_files_only=True)
ip=proc.image_processor;ip.min_pixels=50176;ip.max_pixels=200704;ip.size={'shortest_edge':50176,'longest_edge':200704}
rs=json.loads((root/'data/legacy39.json').read_text())['records'];checks=[]
for r in rs:
 e=prepare_record(proc,r,True);checks.append({'id':r['id'],'grid':e['grid'],'answer_tokens':e['answer_len'],'target':e['target'],'input_sha256':e['input_sha256']})
dump(root/'review/all39_cpu_input_precheck.json',{'state':'pass','records':checks,'real_optimizer_updates':0,'image_count':39})
for f in range(3):
 rsf=json.loads((root/('data/train_fold_'+str(f)+'.json')).read_text())['records'];dump(root/('data/plan_fold_'+str(f)+'.json'),{'fold':f,'ids_by_update':plans(f,rsf)})
smoke=Path(P['source_smoke_root']);cases=json.loads((smoke/'sample_selection.json').read_text())['records'];dump(root/'data/two_registered_cases.json',{'ids':[r['id'] for r in cases],'selection':'prior smoke test first two distinct SHA dates, fixed before current results'})
asset_check=verify_source_files()
checks={'state':'prelaunch_checks_pass','parser_and_iou_fixtures_pass':True,'answer_only_causal_loss_matches_full_masked_loss':True,'all39_input_precheck_pass':True,'official_asset_full_hash_verify':asset_check,'preflight_sha256':sha(root/'review/preflight.json'),'no_real_updates_yet':True,'D_free_GiB':shutil.disk_usage(root).free/2**30}
dump(root/'review/prelaunch_checks.json',checks)
for f in list((root/'code').glob('*.py'))+[root/'review/audit_results.py']:ast.parse(f.read_text(encoding='utf-8-sig'))
files=[]
selected=list((root/'code').glob('*.py'))+list((root/'data').glob('*.json'))+[root/'protocol.json',root/'review/preflight.json',root/'review/prelaunch_checks.json',root/'review/all39_cpu_input_precheck.json',root/'review/audit_results.py']
selected+=[q for q in (root/'deps').rglob('*') if q.is_file() and '__pycache__' not in q.parts and q.suffix!='.pyc']
for q in sorted(selected):files.append({'path':q.relative_to(root).as_posix(),'bytes':q.stat().st_size,'sha256':sha(q)})
dump(root/'binding.json',{'schema':1,'state':'frozen_before_real_training','files':files,'model_path':P['model_path'],'model_revision':P['revision'],'model_asset_manifest_sha256':asset_check['asset_manifest_sha256'],'preflight_actual_updates':6,'formal_updates_before_binding':0,'created_utc':utc()})
dump(root/'review/work_status.json',{'state':'ready_for_formal_launch','binding_sha256':sha(root/'binding.json'),'preflight':'pass','real_optimizer_updates':0,'generation_calls':0})
(root/'review/后续检查说明.md').write_text('本试验为用户批准的标准LoRA少样本后训练可行性对照。正式训练前源码、数据、配置、PEFT依赖和预检已绑定，运行中禁止改动绑定文件。只训练3fold seed26各60步，共180；预检共6次人工更新，不作初始化。完整退出后评分39原始模型+39留出SFT输出，并复用旧448 seed26作实用参照。每图仅使用未训练其整日期组的模型。全部final锁后统一评估，不选权重、阈值或提示。\n进程状态看process.json、results/pipeline_status.json、train_status.json、eval_status.json和logs/。失败保留所有日志、checkpoint、计数和错误；不要重复launch或重放超预算。driver.lock是防重复标记，勿擅删。完成数值复核后实际打开两个预先登记病例的对照图，再补真实视觉观察、复现清单和本轮本地验收。不能冒称独立P2或整个项目完成。所有新产物在D盘；原数据、旧实验、原环境和教师接口测试保持只读。没有合格教师不扩大蒸馏，不自动追加轮次。\n',encoding='utf-8')
print(json.dumps({'binding_sha256':sha(root/'binding.json'),'files':len(files),'asset_files':asset_check['files'],'ready':True},ensure_ascii=True))
