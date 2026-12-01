from pathlib import Path
import sys,json,math,csv,time,traceback,collections
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from common import sha,dump,utc,verify_binding,state_sha,P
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
 b=verify_binding(full=True);st=rd(R/'results/pipeline_status.json');assert st['state']=='computations_complete_pending_local_audit'
 launch=rd(R/'launch.json');ex=rd(R/'results'/('launcher_exit_%d.json'%launch['supervisor_pid']));assert ex['exit_code']==0
 for f in rd(R/'review/audit_source_binding.json')['files']:assert sha(R/f['path'])==f['sha256']
 pre=rd(R/'review/preflight.json');assert pre['state']=='PASS' and pre['real_optimizer_updates']==0 and pre['artificial_optimizer_updates_completed']==3 and pre['artificial_generations']==0
 train=rd(R/'data/train.json')['records'];evalr=rd(R/'data/eval_labels.json')['records'];byid={z['id']:z for z in evalr};trainid={z['id']:z for z in train};plan=rd(R/'data/order.json')['ids_by_update'];refs=rd(R/'data/input_manifest.json')['arms'];src=rd(R/'data/continuation_sources.json')['sources'];S=Path(P['source_pilot_root'])
 assert {d for z in train for d in z['dates']}.isdisjoint(d for z in evalr for d in z['dates'])
 for r in train+evalr:assert sha(r['path'])==r['sha256']
 js=lines(R/'results/optimizer_journal.jsonl');starts=[z for z in js if z['event']=='started'];done=[z for z in js if z['event']=='completed'];assert len(starts)<=3480 and len(starts)==st['new_optimizer_updates_started'] and len(done)==st['new_optimizer_updates_completed']
 assert len({(z['arm'],z['step']) for z in done})==3240
 for z in starts:
  ids=plan[z['absolute_step']-1];assert z['ids']==ids and z['groups']==[trainid[i]['group_id'] for i in ids]
  ref={x['id']:x for x in refs[z['arm']]};assert z['input_sha256']==[ref[i]['input_sha256'] for i in ids]
 for z in done:assert math.isfinite(z['loss']) and math.isfinite(z['grad_norm']) and z['nonzero_gradient_tensors']>0
 idx=rd(R/'results/checkpoint_index.json')['records'];source_by={z['arm']:z for z in src};cp={}
 for rec in idx:
  assert sha(rec['path'])==rec['file_sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=False);orig=torch.load(source_by[rec['arm']]['path'],map_location='cpu',weights_only=False)
  assert ck['step']==rec['step'] and set(ck['adapter'])==set(orig['adapter']) and len(ck['adapter'])==144
  for k,v in ck['adapter'].items():assert v.shape==orig['adapter'][k].shape and v.dtype==orig['adapter'][k].dtype and torch.isfinite(v).all()
  assert state_sha(ck['adapter'])==rec['adapter_state_sha256'] and ck['order_sha256']==sha(R/'data/order.json') and ck['initial_adapter_sha256']==pre['initial_adapter_sha256'] and ck['frozen_state_sha256']==pre['frozen_training_raw_sha256']
  assert len(ck['optimizer']['state'])==144 and all(int(v['step'])==rec['step'] for v in ck['optimizer']['state'].values())
  for v in ck['optimizer']['state'].values():assert all(not isinstance(x,torch.Tensor) or torch.isfinite(x).all() for x in v.values())
  cp[(rec['arm'],rec['step'])]=rec;del ck,orig
 for arm in P['arms']:
  hh=rd(R/'results/runs'/arm/'training_history.json');old=rd(S/'results/runs'/arm/'training_history.json');assert hh[:120]==old and len(hh)==1200
  expected={z['step']:z for z in done if z['arm']==arm}
  for z in hh[120:]:assert z==expected[z['step']] and z['ids']==plan[z['step']-1]
 lock=rd(R/'results/stages.lock.json');assert lock['new_generation_calls_before_lock']==0 and len(lock['stages'])==12 and lock['binding_sha256']==b
 gj=lines(R/'results/generation_journal.jsonl');gs=[z for z in gj if z['event']=='started'];gd=[z for z in gj if z['event']=='completed'];assert len(gs)==len(gd)==552 and min(z['time'] for z in gs)>=lock['time']
 assert len({(z['arm'],z['step'],z['id']) for z in gd})==552
 for z in gd:assert sha(R/'results/predictions'/('step_%04d'%z['step'])/z['arm']/(z['id']+'.json'))==z['output_sha256']
 allrows=[];summary=[];grouped=[];miss=[];fps=[];coordinates=[];gallery={};loss=[]
 for step in P['evaluation']['stages']:
  for arm in P['arms']:
   ref={x['id']:x for x in refs[arm] if x['split']=='evaluation'};rec=source_by[arm] if step==120 else cp[(arm,step)];base=S/'results/predictions'/arm if step==120 else R/'results/predictions'/('step_%04d'%step)/arm
   assert len([p for p in base.glob('*.json') if p.name!='terminal.json'])==46
   for r in evalr:
    out=rd(base/(r['id']+'.json'));assert out['image_sha256']==r['sha256'] and out['input_sha256']==ref[r['id']]['input_sha256']
    assert out['final_file_sha256' if step==120 else 'checkpoint_file_sha256']==rec['sha256' if step==120 else 'file_sha256']
    if step!=120:assert out['binding_sha256']==b and out['stages_lock_sha256']==sha(R/'results/stages.lock.json') and out['optimizer_updates_during_generation']==0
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
   if step!=120:
    term=rd(base/'terminal.json');assert term['adapter_sha256']==rec['adapter_state_sha256'] and term['frozen_numeric_sha256']==pre['frozen_numeric_sha256'] and not term['any_grad_present']
   h=rd(R/'results/runs'/arm/'training_history.json');loss.append({'step':step,'arm':arm,'mean_last50_loss':sum(z['loss'] for z in h[step-50:step])/50,'mean_last20_loss':sum(z['loss'] for z in h[step-20:step])/20,'image_presentations':step*4,'equivalent_dataset_passes':step*4/275})
 pilot=rd(S/'results/summary.json')
 for z in summary:
  if z['step']==120:
   old=next(x for x in pilot['all_iou'] if x['arm']==z['arm'] and x['iou_threshold']==z['iou'])
   assert all(z[k]==old[k] for k in ('tp','fp','fn','f1'))
 csvout(R/'results/learning_curve.csv',summary);csvout(R/'results/grouped_learning_curve.csv',grouped);csvout(R/'results/training_loss_curve.csv',loss);csvout(R/'results/per_image_metrics.csv',allrows);csvout(R/'results/missed_targets.csv',miss);csvout(R/'results/scoring_false_positives.csv',fps);csvout(R/'results/prediction_coordinates.csv',coordinates)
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
 dump(R/'results/summary.json',{'all_target_curve':summary,'grouped_curve':grouped,'training_loss':loss,'paired_date_bootstrap':ci,'endpoint':1200,'select_best_checkpoint':False,'scope':'repeated internal development curves, not new blind test'})
 dump(R/'results/gallery_data.json',{'records':list(gallery.values()),'arms':P['arms'],'stages':P['evaluation']['stages']})
 names={'A_basic':'基础指令','B_knowledge':'极光知识','C_unrelated_length_control':'等长度无关文字'}
 report=['# 长程训练预算对照结果','','从原120步完整状态继续至1200步；训练275图，开发46图。单个种子、同批次顺序、相同优化器、相同冻结视觉主干。只增加训练预算。46图已看过，属于开发曲线，不是新的独立测试。','','|步数|组别|全目标F1|单框F1|多框任一命中F1|多框命中图数|TP/FP/FN|末50步损失|','|---:|---|---:|---:|---:|---:|---|---:|']
 for step in P['evaluation']['stages']:
  for arm in names:
   z=next(z for z in summary if z['step']==step and z['arm']==arm and z['iou']==.5);gr={z['metric']:z for z in grouped if z['step']==step and z['arm']==arm and z['iou']==.5};ll=next(z for z in loss if z['step']==step and z['arm']==arm)
   report.append('|%d|%s|%.2f%%|%.2f%%|%.2f%%|%d/6|%d/%d/%d|%.4f|'%(step,names[arm],100*z['f1'],100*gr['single_box_F1']['f1'],100*gr['multiple_any_hit_F1']['f1'],gr['multiple_any_hit_F1']['tp'],z['tp'],z['fp'],z['fn'],ll['mean_last50_loss']))
 report+=['','固定最终结果为1200步。其他阶段作为学习曲线完整展示，不取最高值替代最终成绩。三组在同一步数内比较；变化可能受过拟合、标注定义及新图像分布影响，训练损失下降不等于定位F1一定提高。','原64%左右是旧39图的结果，原语言LoRA63.53%，加入视觉投影适配64.29%。旧语言模型在本轮同46图的缓存参考53.06%，原120步基础组51.76%。旧每模型25–27图/60步/batch4约9遍，而本轮275图/120步仅1.75遍；1200步约17.45遍。不同数据与架构的成绩不能视为连续退步趋势。','','开发样本单框36图、多框6图、负图4图。多框命中后多余框不扣分，衡量至少一个目标定位；全目标F1仍衡量找全与误检。所有IoU>.3/.5/.7、负图指标、逐图原始回答、漏检及计分FP清单保留。','本地核验为同作者数值/文件核验；实际读图需另存visual_acceptance，不冒称独立专家或顶会方法创新。','执行计数：新优化器开始%d次/完成%d次，唯一训练步3240；旧360步复用；本轮预检3次合成更新/0次真实预检/0次合成生成；本轮552次真实生成，旧138次缓存复用。'%(len(starts),len(done))]
 (R/'长程验证报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 receipt={'state':'PASS','time':utc(),'binding_sha256':b,'same_author_local_audit':True,'independent_reviewer':False,'source120_strict144key_restore_preflight':True,'all_saved_checkpoint_144keys_optimizer_steps_finite_checked':len(idx),'all3240_unique_paired_step_order_checked':True,'new_update_starts':len(starts),'new_update_completions':len(done),'all552_new_outputs_and138_pilot_outputs_independent_numpy_decoded':True,'new_generations':552,'reused_generations':138,'all321_source_image_SHA_checked':True,'fixture_tests':tests(),'all_pilot_metrics_exactly_reproduced':True,'actual_visual_checks_pending':True,'automatic_additional_trial':False}
 dump(R/'review/numeric_audit.json',receipt);dump(R/'review/audit_status.json',{'state':'numeric_complete_visual_pending','time':utc()});print(json.dumps({'event':'long_numeric_audit_PASS','new_updates':len(done),'new_generations':552,'stages':5}),flush=True)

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
 except BaseException as e:
  dump(R/'review/audit_failure.json',{'state':'FAIL','error':repr(e),'traceback':traceback.format_exc(),'time':utc()});traceback.print_exc();sys.exit(1)
