from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parent
(ROOT/'code/audit.py').write_text(r'''from runtime import *
from metrics import parse,match,aggregate,tests,iou
import csv,collections,traceback

def csvout(path,rows):
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def independent_counts(pred,gt,t):
 if not len(pred) or not len(gt):return (0,len(pred),len(gt))
 a=np.asarray(pred,dtype=np.float64);b=np.asarray(gt,dtype=np.float64);left=np.maximum(a[:,None,:2],b[None,:,:2]);right=np.minimum(a[:,None,2:],b[None,:,2:]);inter=np.maximum(right-left,0).prod(axis=-1);areas=(a[:,2:]-a[:,:2]).prod(axis=-1);areab=(b[:,2:]-b[:,:2]).prod(axis=-1);m=inter/(areas[:,None]+areab[None,:]-inter);cand=[(float(m[i,j]),i,j) for i in range(len(pred)) for j in range(len(gt))];cand.sort(key=lambda x:(-x[0],x[1],x[2]));ps=set();gs=set()
 for v,i,j in cand:
  if v>t and i not in ps and j not in gs:ps.add(i);gs.add(j)
 return len(ps),len(pred)-len(ps),len(gt)-len(gs)

def main():
 binding=verify_binding();tests();lock=read(ROOT/'results/finals.lock.json');pre=read(ROOT/'review/preflight.json');train=read(ROOT/'results/train_status.json');ev=read(ROOT/'results/eval_status.json');assert train['optimizer_updates_started']==train['optimizer_updates_completed']==lock['optimizer_updates']==120 and ev['generation_calls_started']==ev['generation_calls_completed']==60;assert pre['actual_artificial_started']==pre['actual_artificial_completed']==3 and pre['real_optimizer_updates']==0 and all(pre['exact_next_update_after_disk_resume'].values())
 assert read(ROOT/'results/train_exit.json')['exit_code']==read(ROOT/'results/evaluate_exit.json')['exit_code']==0
 source=source_state();param_names=set(pre['model_info']['trainable_names']);assert set(source)==param_names and len(source)==148
 for f in lock['finals']:
  assert sha(f['path'])==f['file_sha256'];ck=torch.load(f['path'],map_location='cpu',weights_only=False);assert set(ck['adapter'])==set(source) and ck['step']==60 and ck['protocol_sha256']==sha(ROOT/'protocol.json')
  assert all(ck['adapter'][k].dtype==source[k].dtype and ck['adapter'][k].shape==source[k].shape for k in source);assert state_sha(ck['adapter'])==f['adapter_state_sha256'];assert ck['frozen_state_sha256']==lock['frozen_state_sha256'];assert any(not torch.equal(v,source[k]) for k,v in ck['adapter'].items())
  assert read(ROOT/('results/state_test_'+f['arm']+'.json'))['adapter_state_sha256']==state_sha(ck['adapter']);del ck
 rows=[json.loads(s) for s in (ROOT/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines()];assert len(rows)==240 and sum(x['event']=='started' for x in rows)==sum(x['event']=='completed' for x in rows)==120
 byid={r['id']:r for r in all_train()};refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records']};plans={a:read(ROOT/('data/plan_'+a+'.json'))['ids_by_update'] for a in P['arms']};negative_exposure=0
 for arm in P['arms']:
  st=[r for r in rows if r['event']=='started' and r['arm']==arm];done=[r for r in rows if r['event']=='completed' and r['arm']==arm];assert [r['step'] for r in st]==[r['step'] for r in done]==list(range(1,61))
  for i,(a,b) in enumerate(zip(st,done)):
   assert a['ids']==b['ids']==plans[arm][i] and a['input_sha256']==[refs[k]['input_sha256'] for k in a['ids']] and a['groups']==[byid[k]['group_id'] for k in a['ids']]
   assert all(math.isfinite(b[k]) for k in ['loss','unweighted_loss','grad_norm','seconds']) and len(b['image_losses'])==4 and b['image_weights']==[1.,1.,1.,1.]
   assert abs(b['loss']-sum(b['image_losses'])/4)<1e-10
   negative_exposure+=sum(not byid[k]['boxes'] for k in a['ids'])
 assert negative_exposure==17
 for i in range(60):assert plans['legacy_replay'][i][:2]==plans['new_label_replay'][i][:2]
 from transformers import AutoProcessor
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True,trust_remote_code=False);ip=proc.image_processor;ip.min_pixels=P['input']['min_pixels'];ip.max_pixels=P['input']['max_pixels'];ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
 rebuilt=cpu_inputs(proc);assert rebuilt==read(ROOT/'data/cpu_input_manifest.json')
 raw=read(ROOT/'results/raw_predictions.json')['records'];assert len(raw)==60 and len({(r['split'],r['arm'],r['id']) for r in raw})==60
 assert all(r['split']=='dev' for r in raw[:27]) and all(r['split']=='test' for r in raw[27:]);assert read(ROOT/'results/test_release.json')['locked_final_sha256']==sha(ROOT/'results/finals.lock.json')
 labels={s:{r['id']:r for r in read(ROOT/('data/labels_'+s+'.json'))['records']} for s in ['dev','test']};held={r['group_id'] for s in labels.values() for r in s.values()};assert held.isdisjoint(r['group_id'] for r in byid.values())
 details=[];missed=[];fp_rows=[];summaries=[];scored=[]
 for r in raw:
  assert r==read(ROOT/('results/predictions/'+r['split']+'_'+r['arm']+'_'+r['id']+'.json'));gt=labels[r['split']][r['id']];assert r['image_sha256']==gt['sha256'] and r['input_sha256']==refs[r['id']]['input_sha256'];pr=parse(r['raw_output'],r['width'],r['height']);pr2=parse(r['raw_output'],r['width'],r['height'],True)
  mm=match(pr['boxes'],gt['boxes'],.5);assert tuple(mm[k] for k in ['tp','fp','fn'])==independent_counts(pr['boxes'],gt['boxes'],.5)
  scored.append({**r,'gt_boxes':gt['boxes'],'strict_prediction':pr,'format_only_prediction':pr2,'primary_match':mm})
  detail={'split':r['split'],'arm':r['arm'],'id':r['id'],'filename':r['filename'],'gt_count':len(gt['boxes']),'prediction_count':len(pr['boxes']),'schema_ok':pr['schema_ok'],'tp':mm['tp'],'fp':mm['fp'],'fn':mm['fn'],'generated_tokens':r['generated_tokens'],'token_cap_hit':r['token_cap_hit'],'wall_stop_hit':r['wall_stop_hit']};details.append(detail)
  for j in mm['missed_gt']:
   all_iou=[iou(b,gt['boxes'][j]) for b in pr['boxes']];missed.append({'split':r['split'],'arm':r['arm'],'id':r['id'],'filename':r['filename'],'gt_index':j,'gt_box':json.dumps(gt['boxes'][j]),'best_prediction_iou':max(all_iou,default=0.),'predicted_boxes':json.dumps(pr['boxes'])})
  for j in mm['unmatched_pred']:fp_rows.append({'split':r['split'],'arm':r['arm'],'id':r['id'],'filename':r['filename'],'prediction_index':j,'prediction_box':json.dumps(pr['boxes'][j]),'best_gt_iou':max([iou(pr['boxes'][j],b) for b in gt['boxes']],default=0.),'confirmed_negative_image':not gt['boxes']})
 for split in ['dev','test']:
  for arm in ['frozen_source_fold0']+P['arms']:
   rr=[r for r in scored if r['split']==split and r['arm']==arm];assert len(rr)==len(labels[split])
   for mode in ['strict','format_only']:
    for threshold in [.3,.5,.7]:
     for subset in ['all','single','multi','negative']:
      ss=[r for r in rr if subset=='all' or subset=='single' and len(r['gt_boxes'])==1 or subset=='multi' and len(r['gt_boxes'])>1 or subset=='negative' and len(r['gt_boxes'])==0];computed=[]
      for r in ss:
       pp=r['strict_prediction' if mode=='strict' else 'format_only_prediction'];mm=match(pp['boxes'],r['gt_boxes'],threshold);assert tuple(mm[k] for k in ['tp','fp','fn'])==independent_counts(pp['boxes'],r['gt_boxes'],threshold);computed.append(mm)
      metric=aggregate(computed);summaries.append({'split':split,'arm':arm,'mode':mode,'iou_strict_gt':threshold,'subset':subset,**metric,'invalid_output_images':sum(not r['strict_prediction' if mode=='strict' else 'format_only_prediction']['schema_ok'] for r in ss),'fp_per_image':metric['fp']/len(ss) if ss else None,'valid_empty_outputs':sum(r['strict_prediction' if mode=='strict' else 'format_only_prediction']['schema_ok'] and not r['strict_prediction' if mode=='strict' else 'format_only_prediction']['boxes'] for r in ss)})
 primary=[m for m in summaries if m['mode']=='strict' and m['iou_strict_gt']==.5 and m['subset']=='all'];dump(ROOT/'results/scored_predictions.json',{'records':scored});dump(ROOT/'results/metrics.json',{'records':summaries});csvout(ROOT/'results/metrics.csv',summaries);csvout(ROOT/'results/per_image_metrics.csv',details);csvout(ROOT/'results/missed_targets.csv',missed);csvout(ROOT/'results/unmatched_predictions.csv',fp_rows)
 audit={'state':'local_numeric_audit_pass','binding_sha256':binding,'actual_formal_started':120,'actual_formal_completed':120,'actual_artificial_started':3,'actual_artificial_completed':3,'actual_generation_started':60,'actual_generation_completed':60,'source148_keys_cpu_exact_and_gpu_strict_eval_checks':True,'all480_training_exposures_order_source_input_SHA_checked':True,'paired120_shared_old_exposures_checked':True,'negative_training_exposures':17,'all68_CPU_input_tensors_rebuilt_exact':True,'all60_raw_outputs_reparsed_and_numpy_matching_recomputed':True,'all6_eval_terminal_states_unchanged':True,'uncertain_not_trained_or_scored':True,'date_split_overlap':0,'preflight_exact_restore':True,'metric_tests':tests(),'primary_results':primary,'independent_P2':False,'whole_research_project_complete':False,'time':utc()};dump(ROOT/'review/numeric_audit.json',audit)
 table='|分区|版本|TP|计分FP|FN|F1|\n|---|---|---:|---:|---:|---:|\n'
 names={'frozen_source_fold0':'既有共同源（不再训练）','legacy_replay':'继续旧数据回放60步','new_label_replay':'加入新标注回放60步'}
 for q in primary:table+=f"|{q['split']}|{names[q['arm']]}|{q['tp']}|{q['fp']}|{q['fn']}|{100*q['f1']:.2f}%|\n"
 test={m['arm']:m for m in primary if m['split']=='test'};b=test['new_label_replay'];c=test['legacy_replay'];conclusion={'test_delta_f1_vs_equal_step_control':b['f1']-c['f1'],'test_delta_fn':b['fn']-c['fn'],'test_delta_fp':b['fp']-c['fp'],'test_f1_new_labels':b['f1'],'no_automatic_further_training':True,'no_claim_of_external_validation':True};dump(ROOT/'results/conclusion.json',conclusion)
 text='# 新完整标注对照报告\n\n48图均已由用户审核：42图完成、6图不确定。保留原24/12/12分区，实际可用训练22图26框、开发9图11框、测试11图14框；训练有3张确认负图，测试有2张，开发无确认负图。不确定6图未进入训练或计分。\n\n## 设计与结果\n\n固定已有视觉投影LoRA fold0 final60为共同源，该权重此前仅在历史26图上训练。两个新模型从相同权重、重新初始化的AdamW出发，各60步、学习率5e-5、每批4图；每步前2张旧图完全相同，后2张在控制组继续用旧图，在处理组用新训练标注。正式120更新、人工合成恢复预检3更新、实际生成60次。所有新final60先锁SHA，再评估开发9图，最后测试11图；无模型、阈值、种子或提示搜索。\n\n'+table+'\n主指标严格IoU>0.5，一对一全局最大IoU贪心匹配后池化TP/FP/FN，F1=2TP/(2TP+FP+FN)。IoU>0.3及>0.7、格式修复补充结果与单/多目标/确认负图分层见metrics.csv。纯负图recall/F1为null；计分FP不自动等于专家认定的自然误检。\n\n测试集变化：'+json.dumps(conclusion,ensure_ascii=False)+'。原历史39图74.42%专用模型或64.29%VLM是不同数据与OOF口径，不与此新测试F1直接排名。\n\n## 可复核与限制\n\n全部原始文本、逐图计分、漏检GT与未匹配预测清单保留；空目标只来自明确整图人工确认，不从旧图级0/1或未审核图推断。空答案[]、多框答案和断点下一步模型/优化器/scaler/RNG均预检，正式每步输入SHA与配对顺序已审计。局部数值审计不是独立P2。\n\n新48图取自原train4380候选，虽然日期不与历史39重叠，仍不等于外部新事件盲测，也不能排除过去无监督或通用预训练曝光。标注者y为用户，不伪称独立专家一致性。测试仅14个目标与2张负图，单个TP变化会显著影响F1；只有一个微调seed。模型只更新原语言LoRA与既有主视觉merger LoRA，视觉主干仍冻结。本轮验证新增人工数据的实际收益，不声称新的学习算法或顶会创新。\n\n人工工作台仍保留可编辑原记录，本轮仅消费签名快照；后续修订必须另立版本。没有自动追加训练，未标整个研究项目完成。\n'
 (ROOT/'reports/新完整标注对照报告.md').write_text(text,encoding='utf-8');(ROOT/'review/work_status.json').write_text(json.dumps({'state':'bounded_training_eval_numeric_audit_complete_visual_review_pending','primary_results':primary,'whole_project_complete':False,'independent_P2':False},ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'event':'local_numeric_audit_pass','primary_results':primary},ensure_ascii=False),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('review/audit_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
''',encoding='utf-8')
(ROOT/'code/driver.py').write_text(r'''from pathlib import Path
import subprocess,sys,json,time,os,hashlib,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def dump(p,x):p=Path(p);t=p.with_name(p.name+'.writing.'+str(os.getpid()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert not (ROOT/'process.json').exists(),'No duplicate driver';process={'driver_pid':os.getpid(),'python':sys.executable,'started_utc':utc(),'root':str(ROOT)};dump(ROOT/'process.json',process)
 for stage in ['train','evaluate','audit']:
  stdout=ROOT/('logs/'+stage+'_stdout.log');stderr=ROOT/('logs/'+stage+'_stderr.log');command=[sys.executable,'-B',str(ROOT/('code/'+stage+'.py'))]
  with stdout.open('w',encoding='utf-8') as a,stderr.open('w',encoding='utf-8') as b:
   child=subprocess.Popen(command,stdout=a,stderr=b,cwd=str(ROOT));process.update(stage=stage,child_pid=child.pid);dump(ROOT/'process.json',process);dump(ROOT/'results/pipeline_status.json',{'state':stage+'_running','driver_pid':os.getpid(),'child_pid':child.pid,'time':utc()});ret=child.wait()
  dump(ROOT/('results/'+stage+'_exit.json'),{'stage':stage,'pid':child.pid,'exit_code':ret,'time':utc(),'stdout_sha256':sha(stdout),'stderr_sha256':sha(stderr)})
  if ret:raise RuntimeError(stage+' exited '+str(ret))
 dump(ROOT/'results/pipeline_status.json',{'state':'bounded_training_eval_numeric_audit_complete_visual_review_pending','driver_pid':os.getpid(),'finished_utc':utc(),'entire_project_complete':False});dump(ROOT/'results/launcher_exit.json',{'exit_code':0,'driver_pid':os.getpid(),'time':utc()})
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/driver_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});dump(ROOT/'results/launcher_exit.json',{'exit_code':1,'driver_pid':os.getpid(),'time':utc()});raise
''',encoding='utf-8')
for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
print('audit and driver syntax pass')
