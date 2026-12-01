from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parent

def code(n,s):(ROOT/'code'/n).write_text(s,encoding='utf-8')
code('runtime.py',r'''from common import *
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify_binding():
 b=read(ROOT/'binding.json')
 for e in b['files']:
  p=Path(e['path']);assert p.is_file() and p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],str(p)
 return sha(ROOT/'binding.json')
''')
code('precheck.py',r'''from runtime import *
from metrics import tests
import importlib.util,importlib.metadata

def main():
 assert not (ROOT/'binding.json').exists();cases=read(ROOT/'data/gt_cases.json')['records'];infer=read(ROOT/'data/infer_cases.json')['records'];assert len(cases)==len(infer)==46 and all(len(x['boxes'])==1 for x in cases) and all('boxes' not in x for x in infer)
 from transformers import AutoProcessor
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True,trust_remote_code=False);ip=proc.image_processor;ip.min_pixels=P['input']['min_pixels'];ip.max_pixels=P['input']['max_pixels'];ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
 refs={r['id']:r for r in read(ROOT/'data/reference_raw_legacy.json')['records']+read(ROOT/'data/reference_new_inputs.json')['records']};rows=[]
 for r in infer:
  e=prepare_record(proc,r,False);assert e['input_sha256']==refs[r['id']]['input_sha256'] and e['target'] is None and e['answer_len'] is None;rows.append({'id':r['id'],'split':r['split'],'source_fold':r['source_fold'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'grid':e['grid']})
 dump(ROOT/'data/cpu_input_manifest.json',{'records':rows})
 names=None;shapes=None
 for f in P['source_finals']:
  assert sha(f['path'])==f['file_sha256'];ck=torch.load(f['path'],map_location='cpu',weights_only=False);assert ck['step']==60 and ck['fold']==f['fold'] and state_sha(ck['adapter'])==f['adapter_state_sha256'];assert len(ck['adapter'])==144
  sig={k:(tuple(v.shape),str(v.dtype)) for k,v in ck['adapter'].items()}
  if shapes is None:shapes=sig
  else:assert sig==shapes
  del ck
 source=verify_source_files();runtime_files=[Path(sys.executable)];versions={}
 for pkg in ['torch','transformers','bitsandbytes','peft','accelerate','numpy','PIL']:
  spec=importlib.util.find_spec(pkg)
  if spec and spec.origin:runtime_files.append(Path(spec.origin))
  try:versions[pkg]=importlib.metadata.version('Pillow' if pkg=='PIL' else pkg)
  except importlib.metadata.PackageNotFoundError:versions[pkg]='signed local deps'
 dump(ROOT/'review/precheck.json',{'state':'precheck_pass','actual_optimizer_updates':0,'actual_generations':0,'all46_GT_free_inputs_equal_signed_references':True,'all3_original_adapter144_keys_and_state_SHA_pass':True,'model_assets':source,'metric_tests':tests(),'runtime_versions':versions,'time':utc()})
 local=list((ROOT/'code').glob('*.py'))+list((ROOT/'data').rglob('*'))+list((ROOT/'deps').rglob('*'))+[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'prepare.py',ROOT/'implement.py',ROOT/'review/source_reuse.json',ROOT/'review/precheck.json'];external=[Path(x['path']) for x in infer]+[Path(f['path']) for f in P['source_finals']]+runtime_files+[Path(P['source_smoke_root'])/'asset_manifest.json'];assets=read(Path(P['source_smoke_root'])/'asset_manifest.json');asset_entries={str((Path(P['model_path'])/x['name']).resolve()):x for x in assets['entries']};files=[]
 for p in sorted(set(x.resolve() for x in local+external if x.is_file()),key=str):files.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'scope':'local' if p.is_relative_to(ROOT) else 'external_read_only'})
 for name,e in asset_entries.items():files.append({'path':name,'bytes':e['bytes'],'sha256':e['sha256'],'scope':'external_read_only_model_already_fully_verified'})
 dump(ROOT/'binding.json',{'state':'frozen_before_46_generations','files':files,'optimizer_updates_max':0,'generation_calls_max':46,'created_utc':utc()});assert verify_binding()==sha(ROOT/'binding.json');dump(ROOT/'review/work_status.json',{'state':'precheck_and_binding_PASS_launch_pending','actual_updates':0,'actual_generations':0,'binding_sha256':sha(ROOT/'binding.json')});print(json.dumps({'event':'precheck_and_binding_pass','files':len(files),'cases':46,'optimizer_updates':0,'binding_sha256':sha(ROOT/'binding.json')}),flush=True)
if __name__=='__main__':main()
''')
code('evaluate.py',r'''from runtime import *
from transformers import StoppingCriteria,StoppingCriteriaList
import traceback
class WallStop(StoppingCriteria):
 def __init__(self,seconds):self.start=time.perf_counter();self.limit=seconds;self.hit=False
 def __call__(self,input_ids,scores,**kwargs):self.hit=time.perf_counter()-self.start>=self.limit;return self.hit

def main():
 binding=verify_binding();assert read(ROOT/'review/precheck.json')['state']=='precheck_pass';out=ROOT/'results/predictions';out.mkdir(exist_ok=True);assert not list(out.glob('*.json')),'No duplicate generation'
 status={'state':'loading','pid':os.getpid(),'started_utc':utc(),'actual_optimizer_updates':0,'generation_calls_started':0,'generation_calls_completed':0,'binding_sha256':binding,'gpu_before':gpu()};dump(ROOT/'results/eval_status.json',status);start=time.perf_counter();model,proc,info=load_model();assert state_sha(trainable(model))=='8f1ec5bfed703d6ee4f3130701fd2b196f92b743939120b0e6cdc76f56ff064d';warm_frozen(model,proc);base_sha=frozen_value_sha(model);assert base_sha==read(ROOT/'review/source_reuse.json')['expected_canonical_base_sha256'];model.gradient_checkpointing_disable();model.eval();cases=read(ROOT/'data/infer_cases.json')['records'];refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records']};outputs=[];checks=[]
 stages=[('legacy_single',i) for i in [0,1,2]]+[('new_dev_single',0),('new_test_single',0)]
 for split,fold in stages:
  final=next(f for f in P['source_finals'] if f['fold']==fold);assert sha(final['path'])==final['file_sha256'];ck=torch.load(final['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
  for r in sorted([x for x in cases if x['split']==split and x['source_fold']==fold],key=lambda x:x['id']):
   assert 'boxes' not in r and status['generation_calls_started']<46 and time.perf_counter()-start<P['budget']['wall_seconds_max'];e=prepare_record(proc,r,False);assert e['input_sha256']==refs[r['id']]['input_sha256'];inp={k:v.cuda() for k,v in e['inputs'].items()};status['generation_calls_started']+=1;status.update(state='generating',split=split,source_fold=fold,current_id=r['id']);dump(ROOT/'results/eval_status.json',status);stop=WallStop(90);torch.cuda.synchronize();t=time.perf_counter()
   with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
   torch.cuda.synchronize();tokens=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0];row={'id':r['id'],'filename':Path(r['path']).name,'split':split,'source_fold':fold,'group_id':r['group_id'],'width':r['width'],'height':r['height'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'grid':e['grid'],'raw_output':raw,'generated_tokens':int(tokens.shape[1]),'seconds':time.perf_counter()-t,'wall_stop_hit':stop.hit,'token_cap_hit':int(tokens.shape[1])>=160,'source_file_sha256':final['file_sha256'],'source_adapter_sha256':final['adapter_state_sha256'],'binding_sha256':binding,'optimizer_updates':0};dump(out/(r['id']+'.json'),row);outputs.append(row);status['generation_calls_completed']+=1;dump(ROOT/'results/eval_status.json',status);print(json.dumps({'event':'image_done','split':split,'source_fold':fold,'calls':len(outputs),'id':r['id'],'tokens':row['generated_tokens']}),flush=True);del inp,g,tokens;torch.cuda.empty_cache()
  check={'split':split,'source_fold':fold,'adapter_state_sha256':state_sha(trainable(model)),'raw_frozen_state_sha256':frozen_sha(model),'canonical_frozen_state_sha256':frozen_value_sha(model),'any_grad_present':any(p.grad is not None for p in model.parameters())};dump(ROOT/('results/state_'+split+'_fold'+str(fold)+'.json'),check);assert check['adapter_state_sha256']==final['adapter_state_sha256'] and check['raw_frozen_state_sha256']==base_sha and check['canonical_frozen_state_sha256']==base_sha and not check['any_grad_present'];checks.append(check)
 assert len(outputs)==status['generation_calls_started']==status['generation_calls_completed']==46;dump(ROOT/'results/raw_predictions.json',{'records':outputs});status.update(state='46_generations_complete_pending_local_audit',finished_utc=utc(),terminal_checks=checks,elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/eval_status.json',status)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/eval_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
''')
code('audit.py',r'''from runtime import *
from metrics import parse,match,aggregate,tests
import csv,collections

def csvout(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def independently_match(pred,gt,t):
 if not pred or not gt:return (0,len(pred),len(gt))
 a=np.asarray(pred,dtype=float);b=np.asarray(gt,dtype=float);lt=np.maximum(a[:,None,:2],b[None,:,:2]);rb=np.minimum(a[:,None,2:],b[None,:,2:]);inter=np.maximum(rb-lt,0).prod(-1);union=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter;z=inter/union;edges=sorted([(float(z[i,j]),i,j) for i in range(len(a)) for j in range(len(b))],key=lambda x:(-x[0],x[1],x[2]));usedp=set();usedg=set()
 for v,i,j in edges:
  if v>t and i not in usedp and j not in usedg:usedp.add(i);usedg.add(j)
 return len(usedp),len(a)-len(usedp),len(b)-len(usedg)

def main():
 binding=verify_binding();tests();s=read(ROOT/'results/eval_status.json');assert s['generation_calls_started']==s['generation_calls_completed']==46 and s['actual_optimizer_updates']==0 and read(ROOT/'results/evaluate_exit.json')['exit_code']==0;raw=read(ROOT/'results/raw_predictions.json')['records'];gt={r['id']:r for r in read(ROOT/'data/gt_cases.json')['records']};refs={r['id']:r for r in read(ROOT/'data/reference_raw_legacy.json')['records']};inputs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records']};assert len(raw)==len(gt)==46 and set(r['id'] for r in raw)==set(gt)
 scored=[];details=[];missed=[];differences=[];exact_raw=0
 for r in raw:
  assert r==read(ROOT/('results/predictions/'+r['id']+'.json'));g=gt[r['id']];assert r['image_sha256']==g['sha256'] and r['input_sha256']==inputs[r['id']]['input_sha256'];assert len(g['boxes'])==1;strict=parse(r['raw_output'],r['width'],r['height']);repair=parse(r['raw_output'],r['width'],r['height'],True);mm=match(strict['boxes'],g['boxes'],.5);assert tuple(mm[k] for k in ['tp','fp','fn'])==independently_match(strict['boxes'],g['boxes'],.5)
  scored.append({**r,'gt_boxes':g['boxes'],'strict_prediction':strict,'format_only_prediction':repair,'primary_match':mm});d={'split':r['split'],'id':r['id'],'filename':r['filename'],'source_fold':r['source_fold'],'gt_count':1,'pred_count':len(strict['boxes']),'tp':mm['tp'],'fp':mm['fp'],'fn':mm['fn'],'schema_ok':strict['schema_ok'],'raw_output':r['raw_output']};details.append(d)
  if mm['fn']:missed.append({**d,'gt_box':json.dumps(g['boxes'][0]),'prediction_boxes':json.dumps(strict['boxes'])})
  if r['split']=='legacy_single':
   old=refs[r['id']];assert r['input_sha256']==old['input_sha256'] and r['source_file_sha256']==old['final_file_sha256'];same=r['raw_output']==old['raw_output'];exact_raw+=same
   if not same:differences.append({'id':r['id'],'old_raw':old['raw_output'],'new_raw':r['raw_output']})
 summary=[]
 for split in ['legacy_single','new_dev_single','new_test_single']:
  ss=[r for r in scored if r['split']==split]
  for mode in ['strict','format_only']:
   for t in [.3,.5,.7]:
    counted=[]
    for r in ss:
     p=r['strict_prediction' if mode=='strict' else 'format_only_prediction'];mm=match(p['boxes'],r['gt_boxes'],t);assert tuple(mm[k] for k in ['tp','fp','fn'])==independently_match(p['boxes'],r['gt_boxes'],t);counted.append(mm)
    summary.append({'split':split,'mode':mode,'iou_strict_gt':t,**aggregate(counted),'invalid_output_images':sum(not r['strict_prediction' if mode=='strict' else 'format_only_prediction']['schema_ok'] for r in ss),'predicted_zero_images':sum(not r['strict_prediction' if mode=='strict' else 'format_only_prediction']['boxes'] for r in ss),'predicted_multiple_images':sum(len(r['strict_prediction' if mode=='strict' else 'format_only_prediction']['boxes'])>1 for r in ss)})
 assert not list((ROOT/'results').rglob('*.pt'))
 for f in P['source_finals']:assert sha(f['path'])==f['file_sha256']
 for c in s['terminal_checks']:assert not c['any_grad_present'] and c['canonical_frozen_state_sha256']=='55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea'
 primary=[r for r in summary if r['mode']=='strict' and r['iou_strict_gt']==.5];dump(ROOT/'results/metrics.json',{'records':summary});dump(ROOT/'results/scored_predictions.json',{'records':scored});csvout(ROOT/'results/metrics.csv',summary);csvout(ROOT/'results/per_image_metrics.csv',details);csvout(ROOT/'results/missed_targets.csv',missed);dump(ROOT/'results/legacy_raw_reproduction.json',{'old_images':34,'raw_output_exactly_equal':exact_raw,'differences':differences,'no_retry_to_force_old_metrics':True})
 audit={'state':'local_numeric_audit_pass','optimizer_updates':0,'generation_calls':46,'all46_raw_outputs_newly_generated':True,'input_SHA_equals_frozen_old_references':True,'all46_numpy_one_to_one_matching_checked':True,'all5_stage_adapter_and_base_states_unchanged':True,'legacy_raw_exact_matches':exact_raw,'original_checkpoint_files_unchanged':True,'strict_full144_adapter_load_confirmed':True,'primary_results':primary,'independent_P2':False,'entire_research_complete':False,'visual_QA_claimed':False,'time':utc()};dump(ROOT/'review/numeric_audit.json',audit)
 names={'legacy_single':'旧34张单目标图（原日期分组OOF）','new_dev_single':'新标注开发区7张单目标图','new_test_single':'新标注原测试区5张单目标图'};table='|图片集合|图数|TP|计分FP|FN|主F1（IoU>0.5）|\n|---|---:|---:|---:|---:|---:|\n'
 for r in primary:table+=f"|{names[r['split']]}|{r['images']}|{r['tp']}|{r['fp']}|{r['fn']}|{100*r['f1']:.2f}%|\n"
 text='# 原常规Qwen单目标复核报告\n\n本次实际重新调用GPU推理46次，优化器更新0次。固定原Qwen3-VL-4B语言q/v LoRA的final60，未采用视觉投影或多目标边界损失。旧34图按原日期分组使用各自OOF模型；新开发7图与原测试5图均固定原fold0权重。没有根据这次分数挑fold、权重或提示。\n\n'+table+'\n单目标是按已有人工标签恰好一框定义的评价子集；原模型的训练数据仍包含多目标。这不是新训练的纯单目标模型。推理提示保持原文，仍允许输出多个框，未向模型提供目标数；多余框全部计FP，未将任意一框偷偷选为“正确框”。\n\n补充IoU>0.3/>0.7和格式修复结果见metrics.csv。F1由各集合的TP/FP/FN池化计算，未把开发集与测试集混合。\n\n旧34图中有'+str(exact_raw)+'/34条新生成原始文本与旧记录逐字相同；差异全部保留，未为复现历史数字重试。所有46张GT-free输入SHA与旧签名参考一致，三个源checkpoint144个完整LoRA键严格加载，5个阶段终态的adapter及数值冻结基座均未改变。独立NumPy重算逐图匹配通过；这是同作者本地数值核验，不是独立P2，没有声称本轮图片或出版图字体审计。\n\n新开发/原测试图片已在前轮看过和计分，这次只能称内部诊断复跑；单目标子集不包含负图，也不证明多目标找全能力或部署误报率。旧73.53%若复现，也只是旧34图的条件性结果，不代表新图片恢复到同样水平。原39整体63.53%/视觉适配64.29%使用不同分母，需分开报告。\n\n原始输出、逐图TP/FP/FN、漏检名单和复现清单均留在D盘；旧权重、原始数据及标注没有改动。没有自动追加训练或再挑提示。\n'
 (ROOT/'reports/单目标复核报告.md').write_text(text,encoding='utf-8');dump(ROOT/'review/work_status.json',{'state':'inference_rerun_and_local_numeric_audit_complete','actual_updates':0,'actual_generation_calls':46,'primary_results':primary,'no_further_automatic_run':True,'entire_project_complete':False});print(json.dumps({'event':'local_numeric_audit_pass','legacy_raw_exact_matches':exact_raw,'primary_results':primary},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
''')
code('driver.py',r'''from pathlib import Path
import sys,subprocess,json,time,os,hashlib,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def dump(p,x):p=Path(p);t=p.with_name(p.name+'.writing.'+str(os.getpid()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not (ROOT/'process.json').exists(),'No duplicate driver';status={'driver_pid':os.getpid(),'python':sys.executable,'started_utc':utc()};dump(ROOT/'process.json',status)
 for stage in ['evaluate','audit']:
  out=ROOT/('logs/'+stage+'_stdout.log');err=ROOT/('logs/'+stage+'_stderr.log')
  with out.open('w',encoding='utf-8') as a,err.open('w',encoding='utf-8') as b:
   child=subprocess.Popen([sys.executable,'-B',str(ROOT/('code/'+stage+'.py'))],cwd=ROOT,stdout=a,stderr=b);status.update(stage=stage,child_pid=child.pid);dump(ROOT/'process.json',status);dump(ROOT/'results/pipeline_status.json',{'state':stage+'_running','driver_pid':os.getpid(),'child_pid':child.pid,'time':utc()});ret=child.wait()
  dump(ROOT/('results/'+stage+'_exit.json'),{'stage':stage,'pid':child.pid,'exit_code':ret,'stdout_sha256':sha(out),'stderr_sha256':sha(err),'time':utc()})
  if ret:raise RuntimeError(stage+' exited '+str(ret))
 dump(ROOT/'results/pipeline_status.json',{'state':'single_subset_rerun_complete_local_numeric_audit','optimizer_updates':0,'generation_calls':46,'time':utc(),'entire_project_complete':False});dump(ROOT/'results/launcher_exit.json',{'exit_code':0,'driver_pid':os.getpid(),'time':utc()})
 entries=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='reproduction_manifest.json' and '.writing.' not in p.name];binding=json.loads((ROOT/'binding.json').read_text(encoding='utf-8'));dump(ROOT/'reproduction_manifest.json',{'local_entries':entries,'external_read_only_entries':[e for e in binding['files'] if e['scope']!='local'],'actual_optimizer_updates':0,'actual_generation_calls':46,'time':utc(),'independent_P2':False,'entire_research_complete':False})
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/driver_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});dump(ROOT/'results/launcher_exit.json',{'exit_code':1,'time':utc()});raise
''')
for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
print('evaluation/precheck/audit/driver code syntax PASS')
