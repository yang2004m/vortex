from runtime import *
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
