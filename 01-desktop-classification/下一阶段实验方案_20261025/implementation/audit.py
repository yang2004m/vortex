import collections,csv,hashlib,json,pathlib,sys,time
import numpy as np
import torch
from common import ROOT,read,dump,sha,verify_binding,now

def numpy_score(gt,pred):
    vals=[]
    for i,a in enumerate(gt):
        for j,b in enumerate(pred):
            xx=max(0,min(a[2],b[2])-max(a[0],b[0]));yy=max(0,min(a[3],b[3])-max(a[1],b[1]))
            inter=xx*yy;union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
            vals.append((inter/union if union>0 else 0,i,j))
    vals.sort(reverse=True);gs=set();ps=set();tp=0
    for ov,i,j in vals:
        if ov>.5 and i not in gs and j not in ps:gs.add(i);ps.add(j);tp+=1
    hit=any(v[0]>.5 for v in vals)
    return dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp,any_tp=int(hit),any_fp=int(not hit and bool(pred)),any_fn=int(not hit),gt_count=len(gt),pred_count=len(pred))

binding=verify_binding();pre=read('review/preflight.json');assert pre['state']=='PASS' and pre['synthetic_optimizer_updates']==3
compute=read('results/computation_receipt.json');assert compute['state']=='COMPUTATION_COMPLETE_PENDING_AUDIT'
events=[]
with (ROOT/'results/events.jsonl').open(encoding='utf-8') as f:
    for line in f:events.append(json.loads(line))
def key(e):return (e.get('component'),e.get('regime'),e.get('method'),e.get('step'))
starts=[e for e in events if e['kind']=='update_start'];done=[e for e in events if e['kind']=='update_complete']
assert len(starts)==len(done) and len({key(e) for e in starts})==len(starts)
assert [key(e) for e in starts]==[key(e) for e in done]
assert all(np.isfinite(e['loss']) and np.isfinite(e['grad_norm']) for e in done)
cfg=read('protocol.json');expected_detector=cfg['budget']['unique_detector_updates_max']
assert sum(e['component']=='detector' for e in done)==expected_detector
for regime in ['few','full']:
    receipt=read(f'results/{regime}_feature_receipt.json')
    cache=torch.load(ROOT/receipt['path'],map_location='cpu',weights_only=False)
    assert sha(ROOT/receipt['path'])==receipt['sha256']
    assert all(not x['ground_truth_training_candidates_added'] and len(x['boxes'])==x['original_proposals'] for x in cache.values() if x['split']=='development')
    if receipt['knowledge_stage_allowed']:
        sequences=[]
        for method in cfg['heads']['methods']:
            ss=[e for e in starts if e['component']=='head' and e['regime']==regime and e['method']==method]
            assert [e['step'] for e in ss]==list(range(1,401))
            sequences.append([e['ids'] for e in ss])
        assert sequences[0]==sequences[1]==sequences[2]
checkpoint_count=0
for e in events:
    if e['kind']!='checkpoint':continue
    p=ROOT/e['path'];assert sha(p)==e['sha256'];d=torch.load(p,map_location='cpu',weights_only=False)
    assert 'model' in d and d['model']
    for v in d['model'].values():
        if torch.is_tensor(v) and v.is_floating_point():assert torch.isfinite(v).all()
    if 'optimizer' in d:
        for state in d['optimizer']['state'].values():
            for name,value in state.items():
                if torch.is_tensor(value) and value.is_floating_point():assert torch.isfinite(value).all()
    checkpoint_count+=1
dev={r['id']:r for r in read('data/development_labels.json')['records']}
predictions=0;summary=[];coordinates=[]
for p in sorted((ROOT/'results/head_predictions').glob('*.json')) if (ROOT/'results/head_predictions').exists() else []:
    data=json.loads(p.read_text(encoding='utf-8'))
    for condition,obj in data['conditions'].items():
        assert len(obj['records'])==46
        totals=dict(tp=0,fp=0,fn=0)
        for r in obj['records']:
            gt=dev[r['id']];sc=numpy_score(gt['boxes'],r['boxes'])
            for k,v in sc.items():assert r[k]==v,(p,k,r['id'])
            assert all(0<=b[0]<b[2]<=gt['width']+.001 and 0<=b[1]<b[3]<=gt['height']+.001 for b in r['boxes'])
            for k in totals:totals[k]+=sc[k]
            for bi,(b,s) in enumerate(zip(r['boxes'],r['scores'])):coordinates.append(dict(regime=data['regime'],method=data['method'],condition=condition,id=r['id'],box=bi,x1=b[0],y1=b[1],x2=b[2],y2=b[3],score=s))
            predictions+=1
        den=2*totals['tp']+totals['fp']+totals['fn'];f1=2*totals['tp']/den if den else 0
        assert abs(f1-obj['metrics']['all']['f1'])<1e-12
        summary.append(dict(regime=data['regime'],method=data['method'],condition=condition,F1=f1,**totals,single_F1=obj['metrics']['single']['f1'],multi_any_F1=obj['metrics']['multi']['any_f1'],negative_FP_per_image=obj['metrics']['negative']['fp_per_image']))
def write_csv(rel,rows,fields=None):
    if not rows and not fields:return
    with (ROOT/rel).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields or list(rows[0]));wr.writeheader();wr.writerows(rows)
write_csv('results/comparison.csv',summary)
write_csv('results/prediction_coordinates.csv',coordinates)
write_csv('results/training_loss.csv',[{k:e.get(k) for k in ['component','regime','method','step','loss','grad_norm','time']} for e in done])
history=read('review/previous_attempt.json') if (ROOT/'review/previous_attempt.json').exists() else dict(completed_optimizer_updates=0,started_batches=0,skipped_amp_batches=0)
replayed=history['completed_optimizer_updates']
amp_skips=sum(e['kind']=='amp_skipped_update' for e in events)
if replayed:
    old=[json.loads(l) for l in pathlib.Path(history['events_path']).read_text(encoding='utf-8').splitlines()]
    olddone=[e for e in old if e['kind']=='update_complete']
    assert [e['ids'] for e in [e for e in old if e['kind']=='update_start'][:replayed]]==[e['ids'] for e in starts[:replayed]]
dump('review/numeric_audit.json',dict(state='PASS',time=now(),binding_sha256=binding,current_attempt_update_starts=len(starts),current_attempt_update_completions=len(done),all_attempt_actual_completed_updates=len(done)+replayed,unique_updates=len(done),replayed_completed_updates=replayed,current_attempt_amp_skips=amp_skips,prior_attempt_amp_skipped_batches=history['skipped_amp_batches'],prior_failed_attempt_started_batches=history['started_batches'],prior_failed_attempt_completed_updates=replayed,replay_weight_bitwise_check=False,current_attempt_unmatched_starts=0,detector_updates=sum(e['component']=='detector' for e in done),head_updates=sum(e['component']=='head' for e in done),preflight_synthetic_updates=3,real_preflight_updates=0,generations=0,checkpoint_count=checkpoint_count,head_prediction_records=predictions,numpy_counts_matched=True,all_source_images_verified=True,same_author_local_audit=True,independent_reviewer=False,actual_visual_pending=True),exclusive=True)
lines=['# 知识选择性利用：第一轮可行性结果','', '本轮为单种子、已使用开发集的工程筛查，不是独立盲测；数值审核为同作者本地核验。', '', '|训练档|方法|文本|全目标F1|TP/FP/FN|单框F1|多框任意命中F1|负图FP/图|','|---|---|---|---:|---|---:|---:|---:|']
for r in summary:lines.append(f"|{r['regime']}|{r['method']}|{r['condition']}|{r['F1']:.2%}|{r['tp']}/{r['fp']}/{r['fn']}|{r['single_F1']:.2%}|{r['multi_any_F1']:.2%}|{r['negative_FP_per_image']}|")
decision=read('results/engineering_decision.json')
lines+=['','## 预定继续条件','',json.dumps(decision,ensure_ascii=False,indent=2),'','未获逐图知识适用性标注，不声称模型已理解物理。独立测试和人工核实尚待完成。','',f"本次完成{len(done)}次唯一步骤；所有尝试实际完成{len(done)+replayed}次更新，包含失败原轮重放{replayed}次。原轮{history['started_batches']}次批次开始、{replayed}完成、{history['skipped_amp_batches']}次AMP跳步保留；本次AMP跳步{amp_skips}次均重试同批次且不增加唯一步数。不声称重放权重逐位一致。合成预检3次单列，生成0次。人工读图验收仍待执行。"]
(ROOT/'可行性实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
dump('review/audit_receipt.json',dict(state='NUMERIC_PASS_VISUAL_PENDING',time=now(),comparison_rows=len(summary),coordinate_rows=len(coordinates),requires_actual_browser_review=True),exclusive=True)
print(json.dumps(dict(state='NUMERIC_PASS',updates=len(done),prediction_records=predictions,checkpoint_count=checkpoint_count)),flush=True)
