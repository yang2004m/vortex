from pathlib import Path
import sys,json,math,csv,time,traceback,collections
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from common import sha,dump,utc,verify_binding,state_sha,P,equal_tree
import numpy as np,torch
from metrics import parse,match,aggregate

def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def decode(raw,w,h):
 try:v=json.loads(raw.strip())
 except Exception:return [],False
 if not isinstance(v,list):return [],False
 out=[];ok=True
 for b in v:
  good=isinstance(b,list) and len(b)==4 and all(type(x) in (float,int) and math.isfinite(x) for x in b)
  good=good and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000
  if good:out.append([b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000])
  else:ok=False
 return out,ok

def matching(pred,gt,t):
 p=np.array(pred,dtype=float).reshape(-1,4);g=np.array(gt,dtype=float).reshape(-1,4)
 if len(p) and len(g):
  xy=np.maximum(p[:,None,:2],g[None,:,:2]);xy2=np.minimum(p[:,None,2:],g[None,:,2:]);inter=np.maximum(xy2-xy,0).prod(2);pa=(p[:,2:]-p[:,:2]).prod(1);ga=(g[:,2:]-g[:,:2]).prod(1);mat=inter/(pa[:,None]+ga[None,:]-inter)
 else:mat=np.zeros((len(p),len(g)))
 pairs=sorted((-float(mat[i,j]),i,j) for i in range(len(p)) for j in range(len(g)));ps=set();gs=set();hits=[]
 for nv,i,j in pairs:
  if -nv>t and i not in ps and j not in gs:ps.add(i);gs.add(j);hits.append((i,j,-nv))
 return {'tp':len(hits),'fp':len(p)-len(hits),'fn':len(g)-len(hits),'missed_gt':[j for j in range(len(g)) if j not in gs],'unmatched_pred':[i for i in range(len(p)) if i not in ps]},mat

def anyhit(m,pred):
 hit=m['tp']>0
 return {'tp':int(hit),'fp':int(bool(pred) and not hit),'fn':int(not hit)}

def tests():
 assert decode('[[0,0,1000,1000]]',440,440)==([[0.,0.,440.,440.]],True)
 assert decode('[]',440,440)==([],True)
 for bad in ('[1,2,3,4]','{}','not json','[[0,0,1001,2]]','[[false,0,2,3]]','[[0,0,NaN,3]]'):assert not decode(bad,440,440)[1]
 gt=[[0,0,1,1],[3,3,4,4]]
 m,_=matching([[0,0,2,1]],gt,.5);assert m['tp']==0
 m,_=matching([[3,3,4,4],[9,9,10,10]],gt,.5);assert anyhit(m,[[3,3,4,4],[9,9,10,10]])=={'tp':1,'fp':0,'fn':0}
 m,_=matching([],gt,.5);assert anyhit(m,[])=={'tp':0,'fp':0,'fn':1}
 m,_=matching([[9,9,10,10]],gt,.5);assert anyhit(m,[[9,9,10,10]])=={'tp':0,'fp':1,'fn':1}
 for pred in ([],[[0,0,1,1]],[[3,3,4,4],[3,3,4,4]],[[8,8,9,9]]):
  for t in (.3,.5,.7):
   a,_=matching(pred,gt,t);b=match(pred,gt,t)
   for k in a:assert a[k]==b[k]
 assert aggregate([{'tp':0,'fp':0,'fn':0}])['f1'] is None
 return {'state':'PASS','decoder_fixtures':8,'matching_cross_checks':12,'any_hit_fixtures':3,'strict_IoU_equal_boundary_rejected':True,'negative_F1_null':True}

def csvout(path,rs,fields=None):
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rs[0]));w.writeheader();w.writerows(rs)

def audit():
 b=verify_binding(full=True);st=rd(R/'results/computation_receipt.json');assert st['state']=='computations_complete_pending_local_audit'
 launch=rd(R/'launch.json');ex=rd(R/'results'/('launcher_exit_%d.json'%launch['supervisor_pid']));assert ex['exit_code']==0
 for f in rd(R/'review/audit_source_binding.json')['files']:assert sha(R/f['path'])==f['sha256']
 pre=rd(R/'review/preflight.json');assert pre['state']=='PASS' and pre['real_optimizer_updates']==0 and pre['artificial_optimizer_updates_completed']==3 and pre['artificial_generations']==0
 train=rd(R/'data/train.json')['records'];evalr=rd(R/'data/eval_labels.json')['records'];trainid={z['id']:z for z in train};plan=rd(R/'data/order.json')['ids_by_update'];refs=rd(R/'data/input_manifest.json')['arms'];src=rd(R/'data/continuation_sources.json')['sources'];S=Path(P['source_long_root'])
 assert len(plan)==2400 and plan[:1200]==rd(R/'data/source_order_1200.json')['ids_by_update']
 assert {d for z in train for d in z['dates']}.isdisjoint(d for z in evalr for d in z['dates'])
 for r in train+evalr:assert sha(r['path'])==r['sha256']
 js=lines(R/'results/optimizer_journal.jsonl');starts=[z for z in js if z['event']=='started'];done=[z for z in js if z['event']=='completed'];assert len(starts)<=3840 and len(starts)==st['new_optimizer_updates_started'] and len(done)==st['new_optimizer_updates_completed']
 expected_pairs={(arm,step) for arm in P['arms'] for step in range(1201,2401)};assert {(z['arm'],z['step']) for z in done}==expected_pairs
 sk={(z['attempt'],z['arm'],z['absolute_step']):z for z in starts};dk={(z['attempt'],z['arm'],z['step']):z for z in done};assert len(sk)==len(starts) and len(dk)==len(done) and set(dk)<=set(sk)
 for z in starts:
  ids=plan[z['absolute_step']-1];assert z['ids']==ids and z['groups']==[trainid[i]['group_id'] for i in ids]
  ref={x['id']:x for x in refs[z['arm']]};assert z['input_sha256']==[ref[i]['input_sha256'] for i in ids]
 for z in done:assert math.isfinite(z['loss']) and math.isfinite(z['grad_norm']) and z['nonzero_gradient_tensors']>0 and z['ids']==plan[z['step']-1]
 replay=collections.defaultdict(list)
 for z in done:replay[(z['arm'],z['step'])].append(z)
 for zz in replay.values():
  for z in zz[1:]:
   for key in ('ids','loss','image_losses','grad_norm','nonzero_gradient_tensors','amp_scale'):assert z[key]==zz[0][key],('Replay mismatch',key,z['arm'],z['step'])
 # Any unmatched start must be explicitly preserved as an uncertain old attempt, never silently counted as completed.
 unmatched=sorted(set(sk)-set(dk))
 if unmatched:
  recovery=rd(R/'review/recovery_accounting.json');assert recovery['state']=='PASS' and sorted(tuple(z) for z in recovery['unmatched_start_keys'])==unmatched
 idx=rd(R/'results/checkpoint_index.json')['records'];source_by={z['arm']:z for z in src};cp={}
 for rec in idx:
  assert sha(rec['path'])==rec['file_sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=False);orig=torch.load(source_by[rec['arm']]['path'],map_location='cpu',weights_only=False)
  assert ck['step']==rec['step'] and ck['fold']==P['arms'].index(rec['arm']) and set(ck['adapter'])==set(orig['adapter']) and len(ck['adapter'])==144
  for k,v in ck['adapter'].items():assert v.shape==orig['adapter'][k].shape and v.dtype==orig['adapter'][k].dtype and torch.isfinite(v).all()
  assert state_sha(ck['adapter'])==rec['adapter_state_sha256'] and ck['order_sha256']==sha(R/'data/order.json') and ck['protocol_sha256']==sha(R/'protocol.json') and ck['initial_adapter_sha256']==pre['initial_adapter_sha256'] and ck['frozen_state_sha256']==pre['frozen_training_raw_sha256']
  assert len(ck['optimizer']['state'])==144 and all(int(v['step'])==rec['step'] for v in ck['optimizer']['state'].values())
  for v in ck['optimizer']['state'].values():assert all(not isinstance(x,torch.Tensor) or torch.isfinite(x).all() for x in v.values())
  assert set(ck['rng'])=={'python','numpy','torch','cuda'} and ck['scaler']['scale']>0
  cp[(rec['arm'],rec['step'])]=rec;del ck,orig
 assert {(a,t) for a in P['arms'] for t in P['training']['checkpoints']}<=set(cp)
 for arm in P['arms']:
  hh=rd(R/'results/runs'/arm/'training_history.json');prior=rd(S/'results/runs'/arm/'training_history.json');assert hh[:1200]==prior and len(hh)==2400
  expected={z['step']:z for z in done if z['arm']==arm}
  for z in hh[1200:]:assert z==expected[z['step']] and z['ids']==plan[z['step']-1]
 lock=rd(R/'results/stages.lock.json');assert lock['new_generation_calls_before_lock']==0 and len(lock['stages'])==6 and lock['binding_sha256']==b
 assert {(z['arm'],z['step']) for z in lock['stages']}=={(arm,step) for arm in P['arms'] for step in P['evaluation']['new_stages']}
 gj=lines(R/'results/generation_journal.jsonl');gs=[z for z in gj if z['event']=='started'];gd=[z for z in gj if z['event']=='completed'];assert len(gs)==len(gd)==276 and min(z['time'] for z in gs)>=lock['time']
 assert {(z['arm'],z['step'],z['id']) for z in gd}=={(arm,step,r['id']) for arm in P['arms'] for step in P['evaluation']['new_stages'] for r in evalr}
 for z in gd:assert sha(R/'results/predictions'/('step_%04d'%z['step'])/z['arm']/(z['id']+'.json'))==z['output_sha256']
 baseline=rd(R/'data/baseline_stage_outputs.json')['records'];assert len(baseline)==690
 baseline_by={(z['step'],z['arm'],z['id']):z for z in baseline};assert len(baseline_by)==690
 allrows=[];summary=[];grouped=[];miss=[];fps=[];coordinates=[];gallery={};loss=[]
 for step in P['evaluation']['stages']:
  for arm in P['arms']:
   ref={x['id']:x for x in refs[arm] if x['split']=='evaluation'};is_new=step in P['evaluation']['new_stages'];rec=cp[(arm,step)] if is_new else None;base=R/'results/predictions'/('step_%04d'%step)/arm if is_new else Path(baseline_by[(step,arm,evalr[0]['id'])]['path']).parent
   assert len([p for p in base.glob('*.json') if p.name!='terminal.json'])==46
   for r in evalr:
    outpath=base/(r['id']+'.json');out=rd(outpath);assert out['image_sha256']==r['sha256'] and out['input_sha256']==ref[r['id']]['input_sha256']
    if is_new:
     assert out['checkpoint_file_sha256']==rec['file_sha256'] and out['binding_sha256']==b and out['stages_lock_sha256']==sha(R/'results/stages.lock.json') and out['optimizer_updates_during_generation']==0
    else:
     entry=baseline_by[(step,arm,r['id'])];assert sha(outpath)==entry['sha256'] and out['final_file_sha256' if step==120 else 'checkpoint_file_sha256']==entry['checkpoint_sha256']
    pred,valid=decode(out['raw_output'],r['width'],r['height']);other=parse(out['raw_output'],r['width'],r['height'],repair=False);assert pred==other['boxes'] and valid==other['schema_ok']
    for t in (.3,.5,.7):
     m,mat=matching(pred,r['boxes'],t);other=match(pred,r['boxes'],t)
     for k in m:assert m[k]==other[k]
     n=len(r['boxes']);ah=anyhit(m,pred) if n>=2 else {'tp':None,'fp':None,'fn':None}
     row={'step':step,'arm':arm,'id':r['id'],'filename':r['filename'],'group_id':r['group_id'],'iou':t,'gt_count':n,'pred_count':len(pred),'tp':m['tp'],'fp':m['fp'],'fn':m['fn'],'any_tp':ah['tp'],'any_fp':ah['fp'],'any_fn':ah['fn'],'format_valid':valid,'seconds':out['seconds']};allrows.append(row)
     if t==.5:
      gallery.setdefault((step,r['id']),{'id':r['id'],'filename':r['filename'],'step':step,'gt':r['boxes'],'models':{}})['models'][arm]={'boxes':pred,'metrics':row,'raw_output':out['raw_output']}
      for j in m['missed_gt']:miss.append({'step':step,'arm':arm,'id':r['id'],'filename':r['filename'],'gt_index':j+1,'box_json':json.dumps(r['boxes'][j]),'best_final_prediction_iou':float(mat[:,j].max()) if pred else 0})
      for j in m['unmatched_pred']:fps.append({'step':step,'arm':arm,'id':r['id'],'filename':r['filename'],'prediction_index':j+1,'box_json':json.dumps(pred[j]),'best_GT_iou':float(mat[j].max()) if n else 0})
    for j,bb in enumerate(pred,1):coordinates.append({'step':step,'arm':arm,'id':r['id'],'filename':r['filename'],'box_index':j,'x1':bb[0],'y1':bb[1],'x2':bb[2],'y2':bb[3]})
   for t in (.3,.5,.7):
    rr=[z for z in allrows if z['step']==step and z['arm']==arm and z['iou']==t];neg=[z for z in rr if z['gt_count']==0];single=[z for z in rr if z['gt_count']==1];multi=[z for z in rr if z['gt_count']>=2];a=aggregate(rr)
    summary.append({'step':step,'arm':arm,'iou':t,**a,'invalid_format_images':sum(not z['format_valid'] for z in rr),'negative_FP_per_image':sum(z['fp'] for z in neg)/len(neg)})
    for name,xx in [('single_box_F1',single),('multiple_any_hit_F1',[{'tp':z['any_tp'],'fp':z['any_fp'],'fn':z['any_fn']} for z in multi]),('multiple_all_box_F1',multi)]:grouped.append({'step':step,'arm':arm,'iou':t,'metric':name,**aggregate(xx)})
   if is_new:
    term=rd(base/'terminal.json');assert term['adapter_sha256']==rec['adapter_state_sha256'] and term['frozen_numeric_sha256']==pre['frozen_numeric_sha256'] and not term['any_grad_present']
   h=rd(R/'results/runs'/arm/'training_history.json');loss.append({'step':step,'arm':arm,'mean_last50_loss':sum(z['loss'] for z in h[step-50:step])/50,'mean_last20_loss':sum(z['loss'] for z in h[step-20:step])/20,'image_presentations':step*4,'equivalent_dataset_passes':step*4/275})
 prior_summary=rd(S/'results/summary.json')
 for key,newrows in [('all_target_curve',summary),('grouped_curve',grouped)]:
  for z in newrows:
   if z['step']<=1200:
    oldrow=next(x for x in prior_summary[key] if x['arm']==z['arm'] and x['step']==z['step'] and x['iou']==z['iou'] and (key=='all_target_curve' or x['metric']==z['metric']))
    for k in oldrow:assert z[k]==oldrow[k],('Prior metric changed',key,z['step'],z['arm'],k)
 from audit_development_loss import audit_development_loss
 audit_development_loss()
 csvout(R/'results/learning_curve.csv',summary);csvout(R/'results/grouped_learning_curve.csv',grouped);csvout(R/'results/training_loss_curve.csv',loss);csvout(R/'results/per_image_metrics.csv',allrows);csvout(R/'results/missed_targets.csv',miss,['step','arm','id','filename','gt_index','box_json','best_final_prediction_iou']);csvout(R/'results/scoring_false_positives.csv',fps,['step','arm','id','filename','prediction_index','box_json','best_GT_iou']);csvout(R/'results/prediction_coordinates.csv',coordinates,['step','arm','id','filename','box_index','x1','y1','x2','y2'])
 # Date-group bootstrap is descriptive development uncertainty, not fresh-test inference.
 ci=[];groups=sorted({r['group_id'] for r in evalr})
 for step in P['evaluation']['stages']:
  cc={a:np.array([[sum(z[k] for z in allrows if z['step']==step and z['arm']==a and z['iou']==.5 and z['group_id']==g) for k in ('tp','fp','fn')] for g in groups]) for a in P['arms']}
  def f(v):return 2*v[0]/(2*v[0]+v[1]+v[2]) if sum(v)>0 else np.nan
  for other in ('A_basic','C_unrelated_length_control'):
   rng=np.random.default_rng(20261024);ds=[]
   for _ in range(2000):
    ix=rng.integers(0,len(groups),len(groups));dv=f(cc['B_knowledge'][ix].sum(0))-f(cc[other][ix].sum(0))
    if np.isfinite(dv):ds.append(dv)
   ci.append({'step':step,'comparison':'B_minus_'+other,'CI95':[float(x) for x in np.quantile(ds,[.025,.975])],'resamples':len(ds),'unit':'paired date component; repeated development set'})
 dump(R/'results/summary.json',{'all_target_curve':summary,'grouped_curve':grouped,'training_loss':loss,'paired_date_bootstrap':ci,'endpoint':2400,'select_best_checkpoint':False,'scope':'repeated internal development curves, not new blind test'})
 dump(R/'results/gallery_data.json',{'records':list(gallery.values()),'arms':P['arms'],'stages':P['evaluation']['stages']})
 names={'A_basic':'基础指令','B_knowledge':'极光知识','C_unrelated_length_control':'等长度无关文字'}
 report=['# 三组2400步续训验证结果','','各组从固定1200完整权重、优化器、scaler和RNG继续到固定2400。训练275图，开发46图；相同配对样本顺序、冻结视觉和语言q/v LoRA。新唯一更新3600；旧3600步轨迹复用。46图已经看过，属于开发曲线，不是新的盲测。','','|步数|组别|全目标F1|单框F1|多框任一命中F1|多框命中图数|TP/FP/FN|负图FP/图|末50步损失|','|---:|---|---:|---:|---:|---:|---|---:|---:|']
 for step in P['evaluation']['stages']:
  for arm in names:
   z=next(z for z in summary if z['step']==step and z['arm']==arm and z['iou']==.5);gr={z['metric']:z for z in grouped if z['step']==step and z['arm']==arm and z['iou']==.5};ll=next(z for z in loss if z['step']==step and z['arm']==arm)
   report.append('|%d|%s|%.2f%%|%.2f%%|%.2f%%|%d/6|%d/%d/%d|%.2f|%.4f|'%(step,names[arm],100*z['f1'],100*gr['single_box_F1']['f1'],100*gr['multiple_any_hit_F1']['f1'],gr['multiple_any_hit_F1']['tp'],z['tp'],z['fp'],z['fn'],z['negative_FP_per_image'],ll['mean_last50_loss']))
 report+=['','固定最终2400，不取中间最高分替代终点。所有新阶段统一锁定后才推理。单框36张普通逐框F1；多框6张任意框命中图级F1（命中后额外框不扣分）；负图4张单独FP/图；全目标46图48目标逐框F1。不得把两种F1平均。','知识文字仍是一段固定形态提示，不是大量论文全文预训练；C为同187个文本token的无关内容。这里只改变预算。','旧约64%来自旧39图/45框，其中64.29%版本另更新视觉投影。旧模型在当前46图参考53.06%，不直接排名。旧1200执行过13步恢复重放，仍保留在源项目中，不混入本轮新执行数。',f'本轮优化器开始{len(starts)}次/完成{len(done)}次，3600唯一完成步骤，已知完成重放{len(done)-3600}次，未完成/结局不确定开始{len(unmatched)}次。本轮新生成276条、复用690条旧原始回答；预检3次合成更新/0真实更新/0生成。','本地核验为同作者，非独立P2或专家验收；真实读图须另外完成4个预选病例×人工/三组固定2400输出。固定2400完成后不自动续训或换提示。']
 dev=rd(R/'results/development_loss.json')
 report+=['','## 验证集答案损失','','验证损失为46张已看过开发图的答案token CE，仅无梯度前向；与框IoU/F1不同。三个1200基线及1800、2400均在训练结束、所有新评估检查点锁定之后统一计算，0次参数更新。','','|步数|组别|验证图像平均CE|验证token加权CE|','|---:|---|---:|---:|']
 for d in dev['summary']:
  if d['group']=='all':report.append('|%d|%s|%.6f|%.6f|'%(d['step'],names[d['arm']],d['image_mean_loss'],d['token_mean_loss']))
 report+=['','同时报告训练末50步损失、验证损失及单框/多框/全目标指标。不能仅凭训练损失下降断定定位提高，也不依据最优中间分数更改固定2400终点。414次验证前向单列，不计入276次新生成。']
 (R/'2400步验证报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 receipt={'state':'PASS','time':utc(),'binding_sha256':b,'same_author_local_audit':True,'independent_reviewer':False,'source1200_strict144key_restore_preflight':True,'all_saved_checkpoint_144keys_optimizer_steps_finite_checked':len(idx),'all3600_unique_paired_step_order_checked':True,'new_update_starts':len(starts),'new_update_completions':len(done),'new_unique_updates':3600,'replayed_completed_steps':len(done)-3600,'unmatched_start_keys':unmatched,'all276_new_and690_cached_raw_outputs_independent_numpy_decoded':True,'new_generations':276,'reused_generations':690,'all321_source_image_SHA_checked':True,'fixture_tests':tests(),'all_prior_stage_metrics_exactly_reproduced':True,'development_loss_forward_calls':414,'development_loss_audit':'review/development_loss_audit.json','actual_visual_checks_pending':True,'automatic_further_trial':False}
 dump(R/'review/numeric_audit.json',receipt);dump(R/'review/audit_status.json',{'state':'numeric_complete_visual_pending','time':utc()});print(json.dumps({'event':'numeric_audit_PASS','new_updates':len(done),'new_generations':276,'reused':690,'stages':7}),flush=True)
if __name__=='__main__':
 try:
  if '--test' in sys.argv:print(json.dumps(tests()));sys.exit(0)
  if '--wait' in sys.argv:
   while True:
    p=R/'launch.json'
    if p.exists():
     l=rd(p);e=R/'results'/('launcher_exit_%d.json'%l['supervisor_pid'])
     if e.exists():assert rd(e)['exit_code']==0,'Preserve failed run; do not score partial curve';break
    time.sleep(20)
  audit()
 except Exception as e:
  dump(R/'review/audit_failure.json',{'state':'FAIL','error':repr(e),'traceback':traceback.format_exc(),'time':utc()});traceback.print_exc();sys.exit(1)
