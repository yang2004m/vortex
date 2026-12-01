from shared import *
import collections,csv
import numpy as np

def matrix_match(pred,gt,threshold):
    a=np.asarray(pred,dtype=np.float64).reshape(-1,4);b=np.asarray(gt,dtype=np.float64).reshape(-1,4)
    if not len(a) or not len(b):return {'tp':0,'fp':len(a),'fn':len(b),'matched_pred':[],'missed_gt':list(range(len(b)))}
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
    union=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter
    ov=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    order=sorted([(-float(ov[i,j]),i,j) for i in range(len(a)) for j in range(len(b))])
    pi,gi=set(),set()
    for neg,i,j in order:
        if -neg>threshold and i not in pi and j not in gi:pi.add(i);gi.add(j)
    return {'tp':len(pi),'fp':len(a)-len(pi),'fn':len(b)-len(gi),'matched_pred':sorted(pi),'missed_gt':[j for j in range(len(b)) if j not in gi]}

def independently_parse(raw,w,h):
    value=json.loads(raw,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    assert isinstance(value,list)
    boxes=[]
    for row in value:
        if (not isinstance(row,list) or len(row)!=4 or any(type(v) not in (int,float) for v in row)):continue
        v=np.asarray(row,dtype=float)
        if np.isfinite(v).all() and 0<=v[0]<v[2]<=1000 and 0<=v[1]<v[3]<=1000:
            boxes.append((v*np.array([w,h,w,h])/1000).tolist())
    return boxes

def csvout(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'results'/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def main():
    p=read(ROOT/'protocol.json');binding=verify_binding(full=True)
    assert read(ROOT/'review/worker_exit.json')['exit_code']==0
    receipt=read(ROOT/'results/inference_receipt.json')
    assert receipt['new_optimizer_updates']==0 and receipt['all_parameters_unchanged'] and not receipt['any_grad']
    journal=events();starts=[x for x in journal if x['event']=='generation_start'];ends=[x for x in journal if x['event']=='generation_complete']
    tasks={t['task_id']:t for t in read(ROOT/'data/tasks.json')['records']}
    assert len(starts)==len(ends)==len(tasks)==receipt['new_generations']
    assert [x['task_id'] for x in starts]==[x['task_id'] for x in ends]
    assert len({x['task_id'] for x in starts})==len(tasks)
    assert set(tasks)=={x['task_id'] for x in starts}
    assert sum(x['event']=='gpu_preflight_PASS' for x in journal)==1
    assert sum(x['event']=='actor_terminal' for x in journal)==4
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(p['model_path'],local_files_only=True,trust_remote_code=False)
    rawrows={};input_tokens=set()
    for end in ends:
        file=ROOT/'results/raw'/(end['task_id']+'.json');r=read(file);t=tasks[end['task_id']]
        assert sha(file)==end['raw_sha256']
        assert r['binding_sha256']==binding and r['optimizer_updates']==0
        assert tokenizer.decode(r['output_token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==r['raw_output']
        assert r['candidate_ids']==t['candidate_ids'] and r['actor']==t['actor'] and r['condition']==t['condition']
        assert r['parsed']==decision(r['raw_output'],r['token_cap_hit'],r['wall_stop_hit'])
        input_tokens.add(r['input']['input_tokens']);rawrows[r['task_id']]=r
    assert len(input_tokens)==1
    labels=read(ROOT/'data/eval_labels.json')['records'];byid={r['id']:r for r in labels}
    base=read(ROOT/'data/baseline.json')['records'];candidates=read(ROOT/'data/candidates.json')['records']
    candidate_by_key={(c['arm'],c['id'],c['prediction_index']):c for c in candidates}
    assert len(labels)==46 and len(base)==138 and len(candidates)==138
    old=read(Path(p['source_root'])/'review/completion_receipt.json')
    for b in base:
        r=byid[b['id']]
        assert sha(r['path'])==r['sha256'] and sha(b['source_path'])==b['source_sha256']
        independently=independently_parse(read(b['source_path'])['raw_output'],r['width'],r['height'])
        assert np.array_equal(np.asarray(independently),np.asarray(b['boxes']))
    summary,per_image,decisions,coordinates,gallery=[],[],[],[],[]
    for arm in p['arms']:
        for condition in p['conditions']:
            policies=['reject_only'] if condition=='baseline' else ['reject_only','support_only_sensitivity']
            for policy in policies:
                for threshold in p['evaluation']['iou']:
                    rows=[];singles=[];multi=[];negfp=[];label_counts=collections.Counter();lost_matched=0;removed_unmatched=0
                    for b in [x for x in base if x['arm']==arm]:
                        gt=byid[b['id']]['boxes'];selected=[];selected_indices=[]
                        initial=matrix_match(b['boxes'],gt,threshold)
                        for k,box in enumerate(b['boxes']):
                            c=candidate_by_key[(arm,b['id'],k)]
                            row=rawrows[c['task_ids'][condition]] if condition!='baseline' else None
                            label=row['parsed']['decision'] if row else 'baseline'
                            include=condition=='baseline' or keep(label,policy)
                            label_counts[label]+=1
                            if include:selected.append(box);selected_indices.append(k)
                            if not include:
                                if k in initial['matched_pred']:lost_matched+=1
                                else:removed_unmatched+=1
                            if threshold==.5:
                                coordinates.append({'arm':arm,'condition':condition,'policy':policy,'id':b['id'],
                                    'prediction_index':k,'x1':box[0],'y1':box[1],'x2':box[2],'y2':box[3],'decision':label,'retained':include,
                                    'task_id':c['task_ids'].get(condition),'evidence':row['parsed']['evidence'] if row else '',
                                    'reference_matched_before':k in initial['matched_pred'], 'reference_incomplete_possible':True})
                        measured=matrix_match(selected,gt,threshold);prod=match(selected,gt,threshold)
                        assert all(measured[k]==prod[k] for k in ['tp','fp','fn'])
                        rows.append(measured)
                        if len(gt)==1:singles.append(measured)
                        if len(gt)>=2:multi.append({'tp':int(measured['tp']>0),'fp':int(measured['tp']==0 and bool(selected)),'fn':int(measured['tp']==0)})
                        if not gt:negfp.append(len(selected))
                        per_image.append({'arm':arm,'condition':condition,'policy':policy,'iou':threshold,'id':b['id'],
                            'filename':byid[b['id']]['filename'],'group': 'negative' if not gt else 'single' if len(gt)==1 else 'multi',
                            'reference_targets':len(gt),'baseline_boxes':len(b['boxes']),'retained_boxes':len(selected),
                            **{k:measured[k] for k in ['tp','fp','fn']},'baseline_tp':initial['tp'],'baseline_fp':initial['fp'],
                            'scoring_fp_not_expert_verified':True})
                        if threshold==.5 and policy=='reject_only':gallery.append({'arm':arm,'condition':condition,'id':b['id'],'boxes':selected,'source_prediction_indices':selected_indices})
                    allm=aggregate(rows);single=aggregate(singles);multim=aggregate(multi)
                    negative_fp=sum(negfp)/len(negfp)
                    if condition=='baseline' and threshold==.5:
                        previous=next(x for x in old['final_metrics'] if x['arm']==arm)
                        assert all(allm[k]==previous[k] for k in ['tp','fp','fn'])
                        assert abs(allm['f1']-previous['f1'])<1e-14
                    summary.append({'arm':arm,'condition':condition,'policy':policy,'iou':threshold,**allm,
                        'single_f1':single['f1'],'multi_any_f1':multim['f1'],'multi_hit_images':multim['tp'],
                        'negative_fp_per_image':negative_fp,'removed_reference_matched_boxes':lost_matched,
                        'removed_reference_unmatched_boxes':removed_unmatched,
                        'support':label_counts['support'],'reject':label_counts['reject'],'uncertain':label_counts['uncertain'],
                        'invalid':label_counts['invalid'],'reference_version':'unchanged old human annotation, possibly incomplete'})
    for c in candidates:
        for condition in ['same_global','same_local','base_local']:
            row=rawrows[c['task_ids'][condition]]
            decisions.append({'candidate_id':c['candidate_id'],'arm':c['arm'],'id':c['id'],'prediction_index':c['prediction_index'],
                'condition':condition,'task_id':row['task_id'],'decision':row['parsed']['decision'],'valid':row['parsed']['valid'],
                'evidence':row['parsed']['evidence'],'raw_output':row['raw_output'],'seconds':row['seconds'],
                'generated_tokens':row['generated_tokens'],'token_cap_hit':row['token_cap_hit'],'wall_stop_hit':row['wall_stop_hit']})
    csvout('comparison.csv',summary);csvout('per_image_metrics.csv',per_image);csvout('decisions.csv',decisions);csvout('original_coordinates.csv',coordinates)
    caseinputs=read(ROOT/'data/eval_inputs.json')['records']
    put(ROOT/'results/gallery.json',{'images':caseinputs,'reference_labels':labels,'predictions':gallery,'candidates':candidates,
        'decisions':decisions,'preselected_cases':read(ROOT/'data/visual_cases.json'),'reference_warning':'Existing annotation may omit true objects; neither model agreement nor these scoring counts establishes expert truth.'})
    group_counts=collections.Counter((r['actor'],r['condition'],r['parsed']['decision']) for r in rawrows.values())
    elapsed=sum(r['seconds'] for r in rawrows.values())
    result={'state':'NUMERIC_PASS_VISUAL_REVIEW_PENDING','time':utc(),'binding_sha256':binding,'metrics':summary,
        'new_training_updates':0,'reused_checkpoint_step':1200,'reused_baseline_outputs':138,'candidate_boxes':138,
        'unique_new_generations':len(tasks),'candidate_decisions_with_exact_input_reuse':len(decisions),
        'exact_input_cache_reuse':len(decisions)-len(tasks),'synthetic_forwards':2,'preflight_generations':0,
        'generation_seconds_total':elapsed,'input_tokens_each':next(iter(input_tokens)),
        'decision_groups':[{'actor':a,'condition':c,'decision':d,'count':n} for (a,c,d),n in sorted(group_counts.items())],
        'reference_incomplete_possible':True,'human_reannotation_done':False,'independent_test':False,
        'same_author_local_audit':True,'independent_expert_review':False,'no_further_training_authorized_by_this_run':True}
    put(ROOT/'results/summary.json',result)
    lines=['# 1200步候选框局部复核对照报告','',
        '三组正式1200步检查点与138份旧定位输出严格复用。本轮新训练更新0次；不重跑定位，不改变或新增候选框。',
        '旧46张开发图已多次使用，原标注可能漏标；下表的FP仅指未匹配参考标注，不能等同经专家确认的错误目标。',
        '', '|组别|复核方法|全目标F1|单框F1|多框任意命中F1|TP/计分FP/FN|负图FP/图|', '|---|---|---:|---:|---:|---|---:|']
    fmt=lambda v:'—' if v is None else f'{100*v:.2f}%'
    for row in summary:
        if row['iou']!=.5 or row['policy']!='reject_only':continue
        lines.append(f"|{row['arm']}|{row['condition']}|{fmt(row['f1'])}|{fmt(row['single_f1'])}|{fmt(row['multi_any_f1'])}|{row['tp']}/{row['fp']}/{row['fn']}|{row['negative_fp_per_image']:.2f}|")
    lines+=['','主规则：只有合法且未触及生成上限的明确reject才删除；support/uncertain/invalid均保留。另列support-only敏感性结果，不能据其较高值替代主规则。',
        '同模型整图对照重复同一整图两次；局部对照使用整图与1.5倍扩边局部。每张视图均等比例置于448×448，均有相同候选标记，文本完全相同，图像token数与输入token数相同。放大不创造原图信息。',
        '所有二次复核采用同一形态指导，包括A/C，故原结果到复核结果的变化不等于裁剪的纯效应；same_global与same_local比较更接近检验视图变化。base_local关闭LoRA，仍共享预训练骨干，不是独立专家或独立真值。',
        '初次定位未提出的目标不能由本次筛框找回。必须同时检查计分FP下降与已标注真目标损失，原框的matched/unmatched状态仅作诊断；漏标复核可改变两类归属。',
        '',f"实际新生成{len(tasks)}次，含精确相同输入复用后对应{len(decisions)}次候选判定；旧定位138份；预检2次合成前向、生成0、更新0；本轮真实更新0。", 
        '保留全部原始回答、token IDs、视图SHA、checkpoint SHA、逐次开始/完成日志及原图连续坐标。无重问、追框、阈值/seed/提示选优。',
        '本地同作者数值核验通过；真实浏览器读图尚待完成，未声明独立专家审核。']
    (ROOT/'1200步局部复核报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit={'state':'PASS','time':utc(),'binding_sha256':binding,'unique_calls':len(tasks),'start_complete_pairs':True,
        'raw_token_decode_reproduced':True,'baseline_matches_previous_counts':True,'independent_numpy_matching':True,
        'old_original_coordinate_sha_and_image_sha_verified':True,'view_token_budget_equal':True,'no_optimizer_updates':True,
        'terminal_no_grad_and_parameters_unchanged':True,'reference_truth_complete_claim':False,'visual_review':'PENDING'}
    put(ROOT/'review/numeric_audit.json',audit)
    print(json.dumps({'state':'NUMERIC_PASS','calls':len(tasks),'rows':len(summary)}),flush=True)

if __name__=='__main__':main()
