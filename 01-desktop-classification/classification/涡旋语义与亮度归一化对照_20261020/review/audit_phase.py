"""Second implementation of cache decoding/counting; same author, not independent P2.

Run only after the phase's durable supervisor exit0. This file is separately signed,
outside the frozen training source. It cannot change a model, threshold, or label.
"""
import sys,csv,traceback,uuid
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).absolute().parent.parent/'code'))
from study import *
from photometry import transform
from semantic_shapes import make_group
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

def iou(a,b):
    a=np.asarray(a,np.float64).reshape(-1,4);b=np.asarray(b,np.float64).reshape(-1,4)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    aa=np.maximum(a[:,2:]-a[:,:2],0).prod(-1);bb=np.maximum(b[:,2:]-b[:,:2],0).prod(-1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)
def match(predictions,boxes,threshold=.5):
    p=[[x[k] for k in ('x1','y1','x2','y2')] for x in predictions];overlap=iou(p,boxes);npred,ngt=overlap.shape
    pairs=[]
    if npred and ngt:
        rewards=np.zeros((npred+ngt,npred+ngt));rewards[:npred,:ngt]=np.where(overlap>threshold,min(npred,ngt)+1+overlap,-1)
        ii,jj=linear_sum_assignment(rewards,maximize=True)
        pairs=[(int(a),int(b)) for a,b in zip(ii,jj) if a<npred and b<ngt and overlap[a,b]>threshold]
    return dict(tp=len(pairs),fp=npred-len(pairs),fn=ngt-len(pairs),gt_count=ngt,
        fp_prediction_indices=[i for i in range(npred) if i not in {x[0] for x in pairs}],
        fn_gt_indices=[i for i in range(ngt) if i not in {x[1] for x in pairs}])
def pool(rows):
    tp,fp,fn,gt=(sum(r[k] for r in rows) for k in ('tp','fp','fn','gt_count'))
    return dict(tp=tp,fp=fp,fn=fn,gt_count=gt,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/gt if gt else None,f1=2*tp/(2*tp+fp+fn) if gt else None)
def decode(logits,widths,offsets,size,threshold=.3,nms=.3):
    logits=np.asarray(logits,np.float32).reshape(size//4,size//4);g=len(logits)
    probability=(1/(1+np.exp(-np.clip(logits,-80,80)))).astype(np.float32)
    peaks=probability==maximum_filter(probability,size=5 if size==448 else 3,mode='constant',cval=-np.inf)
    active=np.flatnonzero(peaks.ravel()&(probability.ravel()>=threshold))
    ordered=active[np.argsort(-probability.ravel()[active],kind='stable')[:10]];kept=[];bb=[]
    for flat in ordered:
        y,x=divmod(int(flat),g);center=(np.array([x,y],np.float32)+offsets[:,y,x])*np.float32(4)
        wh=widths[:,y,x]*np.float32(size/224)
        b=np.clip(np.r_[center-wh/2,center+wh/2],0,size)
        if np.any(b[2:]<=b[:2]):continue
        if bb and np.any(iou([b],bb)[0]>nms):continue
        bb.append(b);kept.append(dict(zip(('x1','y1','x2','y2'),map(float,b)),score=float(probability[y,x])))
    return kept
def compare_preds(a,b,tolerance=3e-4):
    assert len(a)==len(b),(len(a),len(b))
    for x,y in zip(a,b):
        assert all(abs(x[k]-y[k])<tolerance for k in ('x1','y1','x2','y2')),(x,y)
        assert abs(x['score']-y['score'])<3e-7,(x,y)
def decode_record(r):
    with np.load(r['center_heatmap'],allow_pickle=False) as z:
        for k in ('center_logits','wh','offset','center_probability','curve_logits','tangent'):
            assert np.isfinite(z[k]).all(),(r['id'],k)
        assert int(z['input_size'])==448 and str(z['image_sha256'])==r['image_sha256'] and str(z['final_sha256'])==r['final_sha256']
        assert (z['wh']>=0).all() and (z['offset']>=0).all() and (z['offset']<=1).all()
        pred=decode(z['center_logits'],z['wh'],z['offset'],448)
        raw=decode(z['center_logits'],z['wh'],z['offset'],448,0.,1.)
    def native(pp):
        result=[]
        for p in pp:
            q=dict(p)
            for k in ('x1','x2'):q[k]*=r['width']/448
            for k in ('y1','y2'):q[k]*=r['height']/448
            result.append(q)
        return result
    compare_preds(native(pred),r['predictions_native']);compare_preds(native(raw),r['top10_candidates_before_threshold_and_nms_native'])
    counts=match(native(pred),r['ground_truth_boxes_native'])
    for k in counts:assert counts[k]==r[k],(r['id'],r['arm'],k,counts[k],r[k])
    return counts

def audit_training(finals,binding):
    samples=0;sampled_pixels=0;actual=0
    aux_index=base.cache_index();rr=records();refs=read(ROOT/'data/control_references.json')['runs']
    for final in finals:
        verify(final);directory=Path(final['path']).parent.parent;index=base.engine.verify_checkpoint_index(directory/'checkpoints')
        assert [x['step'] for x in index['checkpoints']]==[200,400,600]
        assert sha(final['path'])==index['checkpoints'][-1]['sha256']==index['final']['sha256']
        saved=torch.load(final['path'],map_location='cpu',weights_only=False)
        assert saved['protocol']==cfg() and saved['binding_sha256']==binding and saved['completed_optimizer_steps']==600
        assert saved['arm']==final['arm'] and saved['source_sha256']==base.SOURCE_SHA
        model=base.new_model(torch.device('cpu'));assert base.model_state_hash(model)==saved['initial_model_state_sha256']
        strict_reconstruct(model,saved);assert base.model_state_hash(model)==final['model_state_sha256']
        ref=next(x for x in refs if x['fold']==final['fold'] and x['seed']==final['seed']);verify(ref['plan']);plan=read(ref['plan']['path'])['plans']
        assert saved['initial_model_state_sha256']==ref['initial_model_state_sha256'] and saved['encoder_sha256']==ref['encoder_sha256']
        training=[r for r in rr if r['fold']!=final['fold']];held_dates={r['group_id'] for r in rr if r['fold']==final['fold']}
        assert len(saved['history'])==600
        for p,h in zip(plan,saved['history']):
            chosen=base.engine.batch_records(training,final['seed'],p['step'],4)
            assert [r['id'] for r in chosen]==h['sample_ids']==p['sample_ids'] and not held_dates&{r['group_id'] for r in chosen}
            assert h['aux_cache_sha256']==p['aux_cache_sha256']==aux_index[(final['seed'],p['step'])]['sha256']
            assert h['normalization']==is_lcn(final['arm'])
            assert all(np.isfinite(v) for k,v in h.items() if isinstance(v,(int,float)))
            if is_semantic(final['arm']):
                for hk,pk in (('semantic_image_sha256','image_sha256'),('semantic_target_sha256','target_sha256'),('semantic_metadata_sha256','metadata_sha256')):
                    assert h[hk]==p['semantic'][pk]
            else:assert h['semantic_image_sha256'] is None and h['semantic_detection_loss']==0
            if p['step'] in (1,200,400,600):
                real=base.make_batch(chosen,448);aux=base.cache_batch(final['seed'],p['step'],aux_index)
                assert tensor_hash(transform(real['image'],is_lcn(final['arm'])))==h['actual_real_input_sha256']
                assert tensor_hash(transform(aux['image'],is_lcn(final['arm'])))==h['actual_aux_input_sha256']
                if is_semantic(final['arm']):
                    g=make_group(final['seed'],p['step']);assert tensor_hash(transform(g['image'],is_lcn(final['arm'])))==h['actual_semantic_input_sha256']
                sampled_pixels+=1
            samples+=1
        executions=[json.loads(x) for x in (directory/'optimizer_executions.jsonl').read_text('utf-8').splitlines()]
        assert len(executions)>=600
        for h in executions:assert h['binding_sha256']==binding and h['arm']==final['arm'] and 1<=h['step']<=600 and np.isfinite(h['loss'])
        actual+=len(executions)
        lock=read(directory/'final_lock.json');assert digest(lock['payload'])==lock['payload_sha256'] and lock['payload']['final']==final
        receipt=read(directory/'evaluation/complete.json');assert receipt['binding_sha256']==binding and receipt['final_sha256']==final['sha256']
        for e in receipt['files']:verify(e)
        del saved,model
    return dict(finals_strict_reconstructed=len(finals),full_state_SHA_verified=True,step_histories_checked=samples,
        actual_optimizer_executions=actual,pixel_reconstruction_run_steps=sampled_pixels,pixel_reconstruction_steps=[1,200,400,600],
        pixel_scope='All sample-ID/aux provenance/metadata plans checked; actual pixel tensors reconstructed only at4predeclared steps perrun, not all training pixels.')

def audit_diagnostic(phase):
    directory=ROOT/f'results/{phase}/synthetic_diagnostic';count=0
    for path in directory.glob('*.json'):
        tx=read(path);assert digest(tx['payload'])==tx['payload_sha256'];v=tx['payload']
        assert v['model_unchanged'] and v['training_updates']==0
        for f in v['files']:verify(f)
        with np.load(v['files'][0]['path'],allow_pickle=False) as z:
            assert str(z['final_sha256'])==v['final_sha256']
            for k in ('center_logits','wh','offset'):assert np.isfinite(z[k]).all() and z[k].shape[:2]==(32,4)
            for r in v['records']:
                i,j=r['group_step']-1,r['image_index'];pred=decode(z['center_logits'][i,j],z['wh'][i,j],z['offset'][i,j],224)
                compare_preds(pred,r['predictions']);m=match(pred,r['boxes'])
                for k in m:assert m[k]==r[k]
                if not r['positive']:assert pool([m])['recall'] is None and pool([m])['f1'] is None
                count+=1
    return dict(synthetic_images_decoded=count,synthetic_negative_F1_recall_null_verified=True)

def missed_and_false(rows):
    misses=[];fps=[]
    for r in rows:
        m=match(r['predictions_native'],r['ground_truth_boxes_native']);boxes=r['ground_truth_boxes_native']
        accepted=r['predictions_native'];raw=r['top10_candidates_before_threshold_and_nms_native']
        raw_b=[[p[k] for k in ('x1','y1','x2','y2')] for p in raw]
        for gi in m['fn_gt_indices']:
            overlaps=iou(raw_b,[boxes[gi]])[:,0]
            max_raw=float(overlaps.max()) if len(overlaps) else 0
            eligible=[p['score'] for p,o in zip(raw,overlaps) if o>.5]
            reason='raw_top10_contains_IoU_compatible_box' if eligible else 'raw_top10_has_no_IoU_compatible_box'
            misses.append(dict(arm=r['arm'],seed=r['seed'],fold=r['fold'],id=r['id'],gt_index=gi,box=boxes[gi],
                raw_max_iou=max_raw,best_compatible_raw_score=max(eligible) if eligible else None,diagnosis=reason,
                note='Availability diagnosis, not proof of visual non-detection or complete natural truth.'))
        for pi in m['fp_prediction_indices']:
            p=accepted[pi];overlaps=iou([[p[k] for k in ('x1','y1','x2','y2')]],boxes)[0]
            fps.append(dict(arm=r['arm'],seed=r['seed'],fold=r['fold'],id=r['id'],prediction_index=pi,prediction=p,
                max_iou_to_provided_GT=float(overlaps.max()) if len(overlaps) else 0,
                note='Scored unmatched prediction; not expert-confirmed natural false target.'))
    return misses,fps

def audit(phase):
    assert phase in ('screen','confirmation');launch=read(ROOT/'launch.json');assert launch['phase']==phase
    exit_path=ROOT/f"results/{phase}/launcher_exit_{launch['child_pid']}.json";exit_receipt=read(exit_path)
    assert exit_receipt['exit_code']==0 and exit_receipt['child_pid']==launch['child_pid']
    binding=verify_binding();summary_path=ROOT/f'results/{phase}/summary.json';summary=read(summary_path)
    assert summary['state']=='computations_complete_pending_local_audit' and summary['binding_sha256']==binding
    lock=read(ROOT/f'results/{phase}/all_finals_lock.json');assert digest(lock['payload'])==lock['payload_sha256']
    assert lock['payload']['finals']==summary['finals'] and lock['payload']['all_phase_finals_locked_before_heldout']
    training=audit_training(summary['finals'],binding)
    rows=read(ROOT/f'results/{phase}/oof_records.json')['records'];rr={r['id']:r for r in records()};seen=set()
    for r in rows:
        original=rr[r['id']];key=(r['arm'],r['seed'],r['id']);assert key not in seen;seen.add(key)
        assert r['ground_truth_boxes_native']==original['boxes'] and r['fold']==original['fold'] and r['group_id']==original['group_id']
        assert r['image_sha256']==original['sha256'] and sha(original['path'])==original['sha256']
        decode_record(r)
    recalculated=[]
    for metric in summary['seed_metrics']:
        selected=[r for r in rows if r['arm']==metric['arm'] and r['seed']==metric['seed']]
        assert len(selected)==39 and sum(len(r['ground_truth_boxes_native']) for r in selected)==45
        actual=pool([match(r['predictions_native'],r['ground_truth_boxes_native']) for r in selected])
        for k in actual:
            assert actual[k]==metric[k],(metric['arm'],metric['seed'],k,actual[k],metric[k])
        recalculated.append(dict(arm=metric['arm'],seed=metric['seed'],**actual))
    for r in summary['supplementary_iou_metrics']:
        mm=pool([match(x['predictions_native'],x['ground_truth_boxes_native'],r['strict_iou']) for x in rows if x['arm']==r['arm'] and x['seed']==r['seed']])
        for k in mm:assert mm[k]==r[k]
    diagnostic=audit_diagnostic(phase);misses,fps=missed_and_false(rows)
    csvfile(ROOT/f'review/{phase}_missed_GT.csv',misses);csvfile(ROOT/f'review/{phase}_scored_FP.csv',fps)
    actual_total=sum(len(p.read_text('utf-8').splitlines()) for p in (ROOT/'results/runs').glob('*/*/*/*/optimizer_executions.jsonl'))
    assert actual_total<=9000
    result=dict(status='PASS',phase=phase,updated_utc=utc_now(),binding_sha256=binding,same_author=True,independent_P2=False,
        cached_real_records_numpy_decoded=len(rows),recalculated_seed_metrics=recalculated,training=training,diagnostic=diagnostic,
        actual_total_optimizer_executions=actual_total,summary=entry(summary_path),all_finals_lock=entry(ROOT/f'results/{phase}/all_finals_lock.json'),
        durable_supervisor_exit=entry(exit_path),audit_source=entry(Path(__file__)),no_new_model_inference=True,
        no_new_report_images_generated=True,scope=SCOPE)
    audit_path=ROOT/f'review/{phase}_numeric_audit.json';immutable(audit_path,result)
    decision=None
    if phase=='screen':
        c=next(x for x in recalculated if x['arm']==CONTROL);n=next(x for x in recalculated if x['arm']==CANDIDATE)
        conditions=dict(f1_gain=n['f1']-c['f1']>=.02,FN_no_increase=n['fn']<=c['fn'],FP_increase_at_most1=n['fp']<=c['fp']+1,
            remaining_actual_budget_sufficient=actual_total+3600<=9000)
        decision=dict(status='QUALIFIED_AFTER_LOCAL_AUDIT' if all(conditions.values()) else 'NOT_QUALIFIED_STOP',candidate=CANDIDATE,
            conditions=conditions,audit=entry(audit_path),summary=entry(summary_path),binding_sha256=binding,other_arms_cannot_replace=True,scope=SCOPE)
        immutable(ROOT/'review/screen_decision.json',decision)
    # Human-readable evidence is written even for an unsuccessful trial.
    text=['# 本轮可核验阶段结果','',f'阶段：{phase}；同作者本地数值复核PASS，非独立P2。','',
        '|组别|微调seed|TP|FP|FN|precision|recall|F1|','|---|---:|---:|---:|---:|---:|---:|---:|']
    def number(v):return 'null' if v is None else f'{v:.4f}'
    for m in recalculated:text.append(f"|{m['arm']}|{m['seed']}|{m['tp']}|{m['fp']}|{m['fn']}|{number(m['precision'])}|{number(m['recall'])}|{number(m['f1'])}|")
    text += ['',f'实际本阶段优化执行{training["actual_optimizer_executions"]}次；全实验累计{actual_total}次。',
        f'已从缓存重新解码{len(rows)}条真实OOF及{diagnostic["synthetic_images_decoded"]}条程序诊断预测；所有新final完整严格重建。',
        '全部样本顺序/aux来源与日期排除已检查；像素输入仅重建每run第1/200/400/600步，不能称全像素重建。',
        '历史39图45框反复开发，仍非新事件或负图部署验证。计分FP不等于专家确认的自然误检。',
        '本轮没有继续生成额外预测图库或报告图。原IoU与不同版本结果全部保留。','']
    if decision:text += ['确认决策：'+decision['status']+'；仅联合组可进确认，其余消融不替代。','']
    report=ROOT/f'review/{phase}_阶段报告.md';report.write_text('\n'.join(text),encoding='utf-8')
    files=[entry(p) for p in (ROOT/f'results/{phase}').rglob('*') if p.is_file()]
    files += [entry(audit_path),entry(report),entry(ROOT/f'review/{phase}_missed_GT.csv'),entry(ROOT/f'review/{phase}_scored_FP.csv')]
    immutable(ROOT/f'results/{phase}/reproduction_manifest.json',dict(binding=entry(ROOT/'results/binding.json'),protocol=entry(ROOT/'protocol.json'),files=files,
        command=f'{sys.executable} -B code/supervise.py --phase {phase}',source_sha256=base.SOURCE_SHA,scope=SCOPE))
    atomic_json(ROOT/'review/work_status.json',dict(state='local_audit_passed',phase=phase,decision=decision,updated_utc=utc_now(),independent_P2=False))
    print(json.dumps(dict(status='PASS',phase=phase,metrics=recalculated,decision=decision),ensure_ascii=False),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    try:audit(sys.argv[1])
    except BaseException as exc:
        atomic_json(ROOT/'review/audit_errors'/f'{uuid.uuid4().hex}.json',dict(error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),phase=sys.argv[1]))
        raise
