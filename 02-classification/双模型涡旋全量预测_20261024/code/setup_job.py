from job_io import *
import shutil,platform,compileall
assert not (ROOT/'binding.json').exists(),'Already frozen'
ref=Path(P['qwen']['reference_root']);shutil.copytree(ref/'deps',ROOT/'deps',dirs_exist_ok=True);shutil.copy2(ref/'data/runtime_bias_contract.json',ROOT/'data/runtime_bias_contract.json')
s=(ref/'code/common.py').read_text(encoding='utf-8-sig').replace("ROOT/'protocol.json'","ROOT/'qwen_runtime.json'");(ROOT/'code/common.py').write_text(s,encoding='utf-8');shutil.copy2(ref/'code/metrics.py',ROOT/'code/metrics.py')
flat=read(ref/'protocol.json');assert flat['prompt']==P['qwen']['prompt'] and flat['source_finals']==P['qwen']['source_finals'];flat['task']='all directory-labelled vortex images, inference only';dump(ROOT/'qwen_runtime.json',flat)
oldraw=Path(P['qwen']['source_finals'][0]['path']).parents[2]/'review/recovered_raw_predictions.json';newraw=ref/'results/raw_predictions.json';cache={};eligible={c['sha256']:c for c in cases()};cache_receipts=[]
for path in [oldraw,newraw]:
 source=entry(path);cache_receipts.append(source)
 for r in read(path)['records']:
  if r.get('arm') and r['arm']!='sft_qwen':continue
  if r['image_sha256'] not in eligible:continue
  fold=r.get('source_fold',r.get('fold'));final=next(f for f in P['qwen']['source_finals'] if f['fold']==fold);c=eligible[r['image_sha256']]
  filehash=r.get('source_file_sha256',r.get('final_file_sha256'));adapterhash=r.get('source_adapter_sha256',r.get('final_adapter_sha256'))
  assert filehash==final['file_sha256'] and adapterhash==final['adapter_state_sha256']
  if c['source_fold']!=fold:continue
  assert r['input_sha256'] and r['grid']==[[1,28,28]] and r['width']==r['height']==440
  cache[r['image_sha256']]=dict(r,source_fold=fold,source_file_sha256=filehash,source_adapter_sha256=adapterhash,cache_source=source,original_row_sha256=digest(r))
pilot=sorted([c for c in cases() if c['source_fold']==0 and c['legacy39_id'] and c['sha256'] in cache],key=lambda c:c['id'])[0]['id'];dump(ROOT/'data/qwen_cache_candidates.json',dict(records=list(cache.values()),pilot_id=pilot,recipe_verified=True,notes='Exact original ordinary SFT final60 weights; original prompt/processor/generation; input tensor SHA will be freshly checked for every reused result. Pilot deliberately rerun.'))
P['qwen']['reuse_candidate_count']=len(cache);P['qwen']['input']=flat['input'];P['qwen']['actual_requested_variant']='Original ordinary language-only LoRA SFT; trained with all existing provided boxes, not single-target-only training; all valid raw boxes retained';P['qwen']['no_reasking_on_invalid_or_empty']=True;P['output_coordinates']={'csv':'results/box_coordinates.csv','json':['results/predictions_qwen.json','results/predictions_detector.json'],'convention':'original continuous pixel xyxy, top-left origin, x right y down; all valid predictions retained; no rounding in JSON/CSV; no-box images retained separately','source_aliases':'data/source_aliases.csv'};P['deployment_status']='Inspection predictions only; not a new measured F1';dump(ROOT/'protocol.json',P)
# Bind the exact existing Qwen source/runtime assets and the detector's read-only implementation/assets.
prior=read(ref/'binding.json');files={}
for i,e in enumerate(prior['files']):
 verify_entry(e);files[str(Path(e['path']).resolve())]=e
 if i%70==0:print(json.dumps({'verified_previous_qwen_binding_entries':i}),flush=True)
for e in cache_receipts:files[e['path']]=e
native=Path(P['detector']['source_root']);bridge=native.parent/'形态到极光定位桥梁_20261018';bp=read(bridge/'protocol.json');assets=Path(bp['source_assets']);manifest=read(assets/'teacher_asset_manifest.json')
sourcepaths=[assets/'teacher_asset_manifest.json',native/'results/all_finals_lock.json',bridge/'protocol.json']
for d in [native/'code',native/'snapshots',bridge/'code',bridge/'snapshots']:
 sourcepaths.extend(p for p in d.rglob('*.py') if '__pycache__' not in p.parts)
sourcepaths.extend(assets/e['path'] for e in manifest['files']);sourcepaths.append(assets/manifest['weights'])
sourcepaths.extend(Path(s['path']) for s in P['detector']['source_finals']);sourcepaths.extend(p for p in ROOT.rglob('*') if p.is_file() and p.parts[len(ROOT.parts)] in ['code','data','deps','web'] and '__pycache__' not in p.parts and p.name!='catalog.json');sourcepaths += [ROOT/'protocol.json',ROOT/'qwen_runtime.json',ROOT/'prepare.py']
for p in sourcepaths:
 if str(p.resolve()) not in files:files[str(p.resolve())]=entry(p)
for p in (ROOT/'code').glob('*.py'):compile(p.read_text(encoding='utf-8-sig'),str(p),'exec')
dump(ROOT/'binding.json',dict(state='frozen_inference_plan',created_utc=utc(),files=sorted(files.values(),key=lambda e:e['path']),training_updates_max=0,total_cases=P['cases'],model_main_case_budget=P['cases'],actual_generation_extra_retry_limit=20,python=platform.python_version()))
refresh(exports=True);dump(ROOT/'review/setup_receipt.json',dict(state='PASS',time=utc(),bound_files=len(files),binding_sha256=sha(ROOT/'binding.json'),cached_qwen_candidates=len(cache),qwen_pilot_id=pilot,unique_images=P['cases'],source_assets_verified=True,all_new_code_syntax_valid=True,optimizer_updates=0));print(json.dumps(read(ROOT/'review/setup_receipt.json')),flush=True)
