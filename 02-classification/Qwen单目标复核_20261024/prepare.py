from pathlib import Path
import json,hashlib,shutil,collections,datetime,ast
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent;ORIG=BASE/'大模型少样本定位后训练_20261023';RECENT=BASE/'新标注真实极光迁移_20261023';ROBUST=BASE/'多目标均衡_IO恢复_20261023'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,x):(ROOT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
for d in ['code','data','review','results','logs','tmp','cache','reports']: (ROOT/d).mkdir(parents=True,exist_ok=True)
p=read(ORIG/'protocol.json');lock=read(ORIG/'results/finals.lock.json');legacy=read(ORIG/'data/legacy39.json')['records'];oldref=read(ORIG/'review/recovered_raw_predictions.json')['records'];oldref=[x for x in oldref if x['arm']=='sft_qwen'];assert len(oldref)==39
cases=[];held_checks=[]
for r in legacy:
 if len(r['boxes'])!=1:continue
 train=read(ORIG/('data/train_fold_'+str(r['fold'])+'.json'))['records'];assert r['group_id'] not in {x['group_id'] for x in train};cases.append({**r,'split':'legacy_single','source_fold':r['fold'],'filename':Path(r['path']).name})
assert len(cases)==34
newrefs={x['id']:x for x in read(RECENT/'data/cpu_input_manifest.json')['records'] if x['kind'].startswith('GT_free_')}
for split,n in [('dev',7),('test',5)]:
 rows=[r for r in read(RECENT/('data/labels_'+split+'.json'))['records'] if len(r['boxes'])==1];assert len(rows)==n
 source_train=read(ORIG/'data/train_fold_0.json')['records'];assert {x['group_id'] for x in rows}.isdisjoint(x['group_id'] for x in source_train)
 for r in rows:cases.append({**r,'split':'new_'+split+'_single','source_fold':0})
assert len(cases)==46 and len({x['id'] for x in cases})==46 and all(len(x['boxes'])==1 for x in cases)
for r in cases:assert sha(r['path'])==r['sha256']
for f in lock['finals']:assert sha(f['path'])==f['file_sha256']
p.update(date='2026-10-24',experiment='ordinary_Qwen_single_target_subset_rerun_no_training',authorization='User requested another run of the original single-target Qwen to inspect current numbers; this reruns GPU inference using original ordinary SFT final weights on known-single subsets, without further optimization.',reference_root=str(ORIG),recent_data_root=str(RECENT),source_finals=lock['finals'],training={'seed':26,'formal_optimizer_updates':0,'artificial_optimizer_updates':0},budget={'optimizer_updates_max':0,'generation_calls_max':46,'wall_seconds_max':3600,'new_disk_GiB':1,'free_disk_floor_GiB':20,'no_search':True,'no_automatic_additional_run':True},eval={'legacy_single':34,'new_dev_single':7,'new_test_single':5,'legacy_weight_assignment':'each historical image uses its original held-out date fold final60','new_weight_assignment':'original ordinary SFT fold0 final60 fixed by index before any new inference; not a selected best fold','task':'known-positive single-target subset evaluation, not a newly trained single-target-only model','same_original_prompt':True,'count_not_supplied':True,'multiple_predictions_not_trimmed':True,'labels_not_passed_to_generate':True,'all_original_finals_signed_before_any_inference':True},preflight={'CPU_all46_image_input_hashes':True,'GPU_optimizer_updates':0,'GPU_no_grad_fixture_forwards_only':True},limitations=['Original model was trained on all provided boxes in each legacy training fold, including multi-target images; this is not newly trained with single-target-only data.','Selected subsets each have exactly one annotated target; no negative-only or multi-target performance claim.','New7 development and5 test images were already analysed by other models; internal diagnostic reuse, not fresh blind/external-event validation.','Historical34 images repeatedly developed; old73.53% is a conditional single-target subset result, not the whole39 score.','No ensembling, no extra prompt, no second pass, no post-hoc keep-one or IoU selection.','No independent P2 or entire-project completion claim.'])
p['scoring']['comparison']='strict IoU>threshold; global maximum-IoU greedy one-to-one, pooled counts separately for legacy34,new_dev7,new_test5; never pool new dev and test into one score'
dump('protocol.json',p);dump('data/gt_cases.json',{'records':cases});dump('data/infer_cases.json',{'records':[{k:v for k,v in r.items() if k not in ['boxes','annotation_source','annotation_revision','full_image_review','human_confirmation']} for r in cases]});dump('data/reference_raw_legacy.json',{'records':[r for r in oldref if r['id'] in {x['id'] for x in cases if x['split']=='legacy_single'}]});dump('data/reference_new_inputs.json',{'records':[newrefs[r['id']] for r in cases if r['split'].startswith('new_')]});dump('data/source_finals.lock.json',lock)
for f in ['runtime_bias_contract.json']:shutil.copyfile(ROBUST/'data'/f,ROOT/'data'/f)
shutil.copytree(ROBUST/'deps',ROOT/'deps');common=(ROBUST/'code/common.py').read_text(encoding='utf-8');common=common.replace("p=Path(p);p.parent.mkdir", "p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve()),'New root writes only';p.parent.mkdir");(ROOT/'code/common.py').write_text(common,encoding='utf-8');shutil.copyfile(RECENT/'code/metrics.py',ROOT/'code/metrics.py')
orig_funcs={x.name:ast.dump(x,include_attributes=False) for x in ast.parse((ORIG/'code/common.py').read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef)};new_funcs={x.name:ast.dump(x,include_attributes=False) for x in ast.parse(common).body if isinstance(x,ast.FunctionDef)};functions=['load_model','prepare','prepare_record','processor_prefix','load_trainable','tensor_sha','state_sha'];assert all(orig_funcs[k]==new_funcs[k] for k in functions)
dump('review/source_reuse.json',{'original':str(ORIG),'runtime_guard_source':str(ROBUST),'unchanged_AST_functions':functions,'guard_change':'signed80 exact fp16/fp32 bias value guard, same as already accepted numerical fix; no changed inference computation','initial_adapter_sha256':lock['initial_adapter_sha256'],'expected_canonical_base_sha256':'55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea','expected_raw_infer_sha256':'55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea'})
(ROOT/'实验说明.md').write_text('# 原常规Qwen单目标子集复跑\n\n本轮只重新推理，不追加训练。使用原常规后训练的Qwen3-VL-4B语言LoRA final60，未加视觉投影或多目标边界损失。旧34张单目标图各用原OOF权重，新开发7张及新测试5张固定原fold0权重。三套结果分开池化计分。原提示不变，不告诉模型目标数，不删除多余预测框。\n\n这是单目标子集评估，不是重新训练纯单目标模型；不包含负图或多目标性能承诺。新测试5图已被其他模型使用，不能称新鲜盲测。冻结46次推理上限、0次优化；主IoU严格>0.5，0.3/0.7仅补充。所有新产物D盘，旧权重和数据只读。\n',encoding='utf-8')
print(json.dumps({'event':'single_target_rerun_prepared','root':str(ROOT),'cases':len(cases),'splits':dict(collections.Counter(r['split'] for r in cases)),'optimizer_updates':0},ensure_ascii=False))
