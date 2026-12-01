"""Bounded phase runner; all phase finals lock before any heldout forward."""
import argparse,time,traceback,uuid
from study import *
from photometry import transform
from semantic_shapes import make_group,detection_batch
from objectives import update

def run_directory(phase,arm,fold,seed):return ROOT/f'results/runs/{phase}/{arm}/fold_{fold}/seed_{seed}'
def control_for(fold,seed):return next(x for x in read(ROOT/'data/control_references.json')['runs'] if x['fold']==fold and x['seed']==seed)

def train(phase,arm,fold,seed,binding,completed,total_runs):
    directory=run_directory(phase,arm,fold,seed);cpdir=directory/'checkpoints';cpdir.mkdir(parents=True,exist_ok=True)
    index=base.engine.verify_checkpoint_index(cpdir);control=control_for(fold,seed)
    verify(control['plan']);plan=read(control['plan']['path'])['plans'];trainrecords=[r for r in records() if r['fold']!=fold]
    base.seed_all(seed);model=base.new_model(torch.device('cuda'))
    initial=base.model_state_hash(model);encoder=base.model_state_hash(model.encoder)
    assert initial==control['initial_model_state_sha256'] and encoder==control['encoder_sha256']
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    base.seed_all(seed);history=[];start=0
    def validate(saved):
        assert saved['binding_sha256']==binding and saved['protocol']==cfg() and saved['arm']==arm and saved['phase']==phase
        assert saved['seed']==seed and saved['fold']==fold and saved['source_sha256']==base.SOURCE_SHA
        assert saved['initial_model_state_sha256']==initial and saved['encoder_sha256']==encoder
        assert len(saved['history'])==saved['completed_optimizer_steps']<=600
        for i,h in enumerate(saved['history']):
            p=plan[i];assert h['step']==p['step'] and h['sample_ids']==p['sample_ids'] and h['aux_cache_sha256']==p['aux_cache_sha256']
            assert h['semantic_image_sha256']==(p['semantic']['image_sha256'] if is_semantic(arm) else None)
            assert h['normalization']==is_lcn(arm) and all(np.isfinite(h[k]) for k in ('loss','real_detection_loss','aux_curve','aux_axial','semantic_detection_loss'))
    if index['checkpoints']:
        saved=torch.load(cpdir/index['checkpoints'][-1]['file'],map_location='cpu',weights_only=False);validate(saved)
        strict_reconstruct(model,saved);optimizer.load_state_dict(saved['optimizer']);base.restore_rng(saved['rng'])
        start=saved['completed_optimizer_steps'];history=saved['history'];del saved
    aux_index=base.cache_index();started=time.perf_counter()
    actual_total=sum(len(p.read_text('utf-8').splitlines()) for p in (ROOT/'results/runs').glob('*/*/*/*/optimizer_executions.jsonl'))
    with (directory/'optimizer_executions.jsonl').open('a',encoding='utf-8',newline='\n') as journal:
        for step in range(start+1,601):
            p=plan[step-1];rr=base.engine.batch_records(trainrecords,seed,step,4)
            assert [r['id'] for r in rr]==p['sample_ids']
            real=base.make_batch(rr,448);aux=base.cache_batch(seed,step,aux_index)
            group=make_group(seed,step) if is_semantic(arm) else None
            if group is not None:
                assert all(group[k]==p['semantic'][k] for k in ('image_sha256','target_sha256','metadata_sha256'))
            # Hash the actual transformed tensors, not merely the untransformed source.
            real_input_sha=tensor_hash(transform(real['image'],is_lcn(arm)))
            aux_input_sha=tensor_hash(transform(aux['image'],is_lcn(arm)))
            semantic_input_sha=tensor_hash(transform(group['image'],is_lcn(arm))) if group is not None else None
            if actual_total>=9000:raise RuntimeError('Actual optimizer-execution ceiling9000 reached, including any resume replays')
            metrics=update(model,optimizer,real,aux,detection_batch(group) if group is not None else None,torch.device('cuda'),arm)
            actual_total+=1
            h=dict(step=step,sample_ids=p['sample_ids'],aux_cache_sha256=p['aux_cache_sha256'],normalization=is_lcn(arm),
                semantic_image_sha256=group['image_sha256'] if group else None,semantic_target_sha256=group['target_sha256'] if group else None,
                semantic_metadata_sha256=group['metadata_sha256'] if group else None,actual_real_input_sha256=real_input_sha,
                actual_aux_input_sha256=aux_input_sha,actual_semantic_input_sha256=semantic_input_sha,**metrics)
            history.append(h)
            journal.write(json.dumps(dict(pid=os.getpid(),phase=phase,arm=arm,fold=fold,seed=seed,step=step,utc=utc_now(),binding_sha256=binding,loss=metrics['loss']))+'\n')
            journal.flush();os.fsync(journal.fileno())
            if step%25==0:
                require_space();stamp=dict(state='training',phase=phase,arm=arm,fold=fold,seed=seed,step=step,total=600,metrics=metrics,
                    elapsed_seconds=time.perf_counter()-started,binding_sha256=binding,updated_utc=utc_now())
                atomic_json(directory/'run_status.json',stamp)
                status('training',phase=phase,arm=arm,fold=fold,seed=seed,run_step=step,completed_runs=completed,total_runs=total_runs,
                    phase_logical_updates=completed*600+step,metrics=metrics,binding_sha256=binding)
            if step in (200,400,600):
                verify_binding(False);require_space();assert base.model_state_hash(model.encoder)==encoder
                saved=dict(schema_version=1,formal_training=True,phase=phase,arm=arm,fold=fold,seed=seed,protocol=cfg(),source_sha256=base.SOURCE_SHA,
                    binding_sha256=binding,initial_model_state_sha256=initial,encoder_sha256=encoder,completed_optimizer_steps=step,history=history,
                    model=delta_state(model),checkpoint_format='exact_nonencoder_delta_v1',optimizer=optimizer.state_dict(),rng=base.rng_state(),
                    model_state_sha256=base.model_state_hash(model),created_utc=utc_now(),device='cuda',amp_scaler=None,scheduler=None)
                base.engine.save_checkpoint_once(cpdir,saved,index)
    assert index['checkpoints'][-1]['step']==600
    last=cpdir/index['checkpoints'][-1]['file'];target=cpdir/'final.pt'
    if not target.exists():
        require_space();temp=target.with_name('final.pt.tmp-'+uuid.uuid4().hex);shutil.copyfile(last,temp);os.replace(temp,target)
    assert sha(target)==index['checkpoints'][-1]['sha256']
    if 'final' not in index:index['final']=dict(sha256=sha(target),step=600);atomic_json(cpdir/'resume.json',index)
    final=torch.load(target,map_location='cpu',weights_only=False);validate(final);strict_reconstruct(model,final)
    result=dict(fold=fold,seed=seed,arm=arm,phase=phase,**entry(target),source_sha256=base.SOURCE_SHA,completed_optimizer_steps=600,
        initial_model_state_sha256=initial,model_state_sha256=final['model_state_sha256'],encoder_sha256=encoder,
        control_final_sha256=control['final']['sha256'],plan_sha256=control['plan']['sha256'],encoder_unchanged=True)
    commit(directory/'final_lock.json',dict(final=result,binding_sha256=binding,inference=cfg()['inference']))
    atomic_json(directory/'run_status.json',dict(state='trained_final_locked',step=600,final=result,updated_utc=utc_now()))
    del model,optimizer,final;torch.cuda.empty_cache();return result

def load_final(final,binding):
    verify(final);model=base.new_model(torch.device('cuda'));saved=torch.load(final['path'],map_location='cpu',weights_only=False)
    assert saved['source_sha256']==base.SOURCE_SHA and saved['completed_optimizer_steps']==600
    if final['arm']==CONTROL:
        model.load_state_dict(saved['model'],strict=True)
        assert base.model_state_hash(model)==saved['model_state_sha256']
    else:
        assert saved['protocol']==cfg() and saved['binding_sha256']==binding and saved['arm']==final['arm']
        strict_reconstruct(model,saved)
    assert base.model_state_hash(model)==final['model_state_sha256']
    model.eval();del saved;return model

def evaluate(final,binding):
    directory=run_directory(final['phase'],final['arm'],final['fold'],final['seed'])/'evaluation';directory.mkdir(exist_ok=True)
    receipt=directory/'complete.json'
    if receipt.exists():
        v=read(receipt);assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding
        for x in v['files']:verify(x)
        return read(directory/'records.json')['records']
    model=load_final(final,binding);before=base.model_state_hash(model);rows=[];files=[]
    for r in [r for r in records() if r['fold']==final['fold']]:
        path=directory/(r['id']+'.json');npz=path.with_suffix('.npz')
        if path.exists():
            tx=read(path);assert digest(tx['payload'])==tx['payload_sha256'];v=tx['payload']
            assert v['binding_sha256']==binding and v['final_sha256']==final['sha256']
            assert v['record']['image_sha256']==r['sha256'] and v['record']['ground_truth_boxes_native']==r['boxes']
            for f in v['files']:verify(f)
            rows.append(v['record']);files+=v['files']+[entry(path)];continue
        image=transform(base.record_image(r,448).unsqueeze(0),is_lcn(final['arm']))
        imagehash=tensor_hash(image)
        with torch.inference_mode():
            out=model(image.cuda())
            predicted=detector.decode(out,448,score_threshold=.3,nms_iou=.3,topk=10)[0]
            raw=detector.decode(out,448,score_threshold=0.,nms_iou=1.,topk=10)[0]
            arrays={k:out[k][0].float().cpu().numpy() for k in ('center_logits','curve_logits','tangent','wh','offset')}
            arrays['center_probability']=out['center_logits'][0,0].sigmoid().cpu().numpy()
        npzentry=save_npz(npz,**arrays,input_size=448,wh_reference_size=224,original_width=r['width'],original_height=r['height'],
            binding_sha256=binding,final_sha256=final['sha256'],image_sha256=r['sha256'],actual_input_sha256=imagehash)
        native=base.original_predictions(predicted,r['width'],r['height'],448);native_raw=base.original_predictions(raw,r['width'],r['height'],448)
        row=dict(id=r['id'],fold=r['fold'],seed=final['seed'],arm=final['arm'],phase=final['phase'],image_path=r['path'],image_sha256=r['sha256'],
            group_id=r['group_id'],width=r['width'],height=r['height'],ground_truth_boxes_native=r['boxes'],predictions_native=native,
            predictions_input448=predicted,top10_candidates_before_threshold_and_nms_native=native_raw,center_heatmap=str(npz),
            gt_region_scores=detector.gt_region_scores(arrays['center_probability'],r['boxes'],r['width'],r['height']),
            final_sha256=final['sha256'],source_sha256=base.SOURCE_SHA,binding_sha256=binding,input_size=448,actual_input_sha256=imagehash,
            normalization=is_lcn(final['arm']),peak_window=5,scope=SCOPE,**base.engine.match_one_to_one(native,r['boxes'],.5))
        commit(path,dict(record=row,files=[npzentry],binding_sha256=binding,final_sha256=final['sha256']))
        rows.append(row);files += [npzentry,entry(path)]
    assert before==base.model_state_hash(model)
    immutable(directory/'records.json',dict(records=rows,metrics=base.engine.pooled_metrics(rows),model_unchanged=True))
    files.append(entry(directory/'records.json'));atomic_json(receipt,dict(final_sha256=final['sha256'],binding_sha256=binding,files=files))
    del model;torch.cuda.empty_cache();return rows

def diagnostic(phase,finals,binding,seeds):
    directory=ROOT/f'results/{phase}/synthetic_diagnostic';directory.mkdir(parents=True,exist_ok=True)
    controls=[dict(x['final'],arm=CONTROL,fold=x['fold'],seed=x['seed'],phase=phase) for x in read(ROOT/'data/control_references.json')['runs'] if x['seed'] in seeds]
    manifest=read(ROOT/'data/diagnostic_manifest.json')['records'];allrows=[];files=[]
    for final in controls+finals:
        path=directory/f"{final['arm']}_fold{final['fold']}_seed{final['seed']}.json"
        if path.exists():
            tx=read(path);assert digest(tx['payload'])==tx['payload_sha256'];v=tx['payload']
            assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding
            for f in v['files']:verify(f)
            allrows+=v['records'];files+=v['files']+[entry(path)];continue
        model=load_final(final,binding);before=base.model_state_hash(model);rows=[];maps={k:[] for k in ('center_logits','wh','offset')}
        with torch.inference_mode():
            for item in manifest:
                g=make_group(90317,item['step'],'diagnostic')
                assert all(g[k]==item[k] for k in ('image_sha256','target_sha256','metadata_sha256'))
                images=transform(g['image'],is_lcn(final['arm']));preds=[]
                group_maps={k:[] for k in maps}
                for start in (0,2):
                    out=model(images[start:start+2].cuda());preds+=detector.decode(out,224,score_threshold=.3,nms_iou=.3,topk=10)
                    for k in maps:group_maps[k].append(out[k].float().cpu().numpy())
                for k in maps:maps[k].append(np.concatenate(group_maps[k],axis=0))
                for j,p in enumerate(preds):
                    rows.append(dict(arm=final['arm'],fold=final['fold'],seed=final['seed'],group_step=item['step'],image_index=j,
                        positive=j in (0,2),view='dim' if j<2 else 'bright',positive_family=g['metadata']['positive_family'],
                        negative_family=g['metadata']['negative_family'],predictions=p,boxes=g['boxes'][j],final_sha256=final['sha256'],
                        **base.engine.match_one_to_one(p,g['boxes'][j],.5)))
        assert before==base.model_state_hash(model)
        npz=save_npz(path.with_suffix('.npz'),**{k:np.stack(v) for k,v in maps.items()},binding_sha256=binding,
            final_sha256=final['sha256'],manifest_sha256=sha(ROOT/'data/diagnostic_manifest.json'),input_size=224)
        commit(path,dict(records=rows,binding_sha256=binding,final_sha256=final['sha256'],model_unchanged=True,training_updates=0,files=[npz]))
        allrows+=rows;files+=[npz,entry(path)];del model;torch.cuda.empty_cache()
    summary=[]
    for arm in sorted({r['arm'] for r in allrows}):
        for seed in seeds:
            for view in ('dim','bright'):
                rr=[r for r in allrows if r['arm']==arm and r['seed']==seed and r['view']==view]
                if not rr:continue
                negatives=[r for r in rr if not r['positive']]
                summary.append(dict(arm=arm,seed=seed,view=view,**base.engine.pooled_metrics(rr),
                    negative_images=len(negatives),negative_fp_per_image=sum(r['fp'] for r in negatives)/len(negatives),negative_recall=None,negative_f1=None))
    immutable(ROOT/f'results/{phase}/synthetic_diagnostic.json',dict(summary=summary,files=files,scope='Fixed same-family procedural diagnostic, no natural generalization or selection. Fold repeats dependent.'))
    csvfile(ROOT/f'results/{phase}/synthetic_diagnostic.csv',summary)

def aggregate(phase,new_rows,finals,binding,seeds):
    directory=ROOT/f'results/{phase}';directory.mkdir(exist_ok=True);refs=read(ROOT/'data/control_references.json');verify(refs['oof_records'])
    controls=[dict(r,arm=CONTROL,original_arm=r['arm']) for r in read(refs['oof_records']['path'])['records'] if r['arm']=='geometry_replay448' and r['seed'] in seeds]
    rows=controls+new_rows;arms=(CONTROL,)+ (ARMS if phase=='screen' else (CANDIDATE,))
    assert len(rows)==39*len(arms)*len(seeds)
    metrics=[];folds=[];ious=[]
    for arm in arms:
        for seed in seeds:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed];assert len(rr)==39 and sum(len(r['ground_truth_boxes_native']) for r in rr)==45
            metrics.append(dict(arm=arm,seed=seed,images=39,**base.engine.pooled_metrics(rr)))
            for fold in range(3):folds.append(dict(arm=arm,seed=seed,fold=fold,**base.engine.pooled_metrics([r for r in rr if r['fold']==fold])))
            for threshold in (.1,.2,.3,.4,.5,.6,.7,.75,.8,.9):
                ious.append(dict(arm=arm,seed=seed,strict_iou=threshold,**base.engine.pooled_metrics([base.engine.match_one_to_one(r['predictions_native'],r['ground_truth_boxes_native'],threshold) for r in rr])))
    immutable(directory/'oof_records.json',dict(records=rows,scope=SCOPE))
    for name,data in (('seed_metrics',metrics),('fold_metrics',folds),('iou_metrics',ious)):
        csvfile(directory/f'{name}.csv',data)
    csvfile(directory/'oof_source.csv',[dict(id=r['id'],arm=r['arm'],seed=r['seed'],fold=r['fold'],tp=r['tp'],fp=r['fp'],fn=r['fn'],
        ground_truth=r['ground_truth_boxes_native'],predictions=r['predictions_native'],raw_top10=r['top10_candidates_before_threshold_and_nms_native'],
        final_sha256=r['final_sha256'],image_sha256=r['image_sha256'],center_heatmap=r['center_heatmap']) for r in rows])
    actual=sum(len(p.read_text('utf-8').splitlines()) for p in (ROOT/f'results/runs/{phase}').glob('*/*/*/optimizer_executions.jsonl'))
    result=dict(state='computations_complete_pending_local_audit',phase=phase,completed_utc=utc_now(),seed_metrics=metrics,fold_metrics=folds,
        supplementary_iou_metrics=ious,finals=finals,binding_sha256=binding,formal_logical_updates=len(finals)*600,actual_optimizer_executions=actual,
        source_sha256=base.SOURCE_SHA,new_models=len(finals),reused_controls=3*len(seeds),independent_P2=False,scope=SCOPE)
    if phase=='screen':
        c=next(r for r in metrics if r['arm']==CONTROL);n=next(r for r in metrics if r['arm']==CANDIDATE)
        conditions=dict(f1=n['f1']-c['f1']>=.02,fn=n['fn']<=c['fn'],fp=n['fp']<=c['fp']+1)
        result['preliminary_confirmation_gate']=dict(candidate=CANDIDATE,conditions=conditions,numeric_eligible=all(conditions.values()),
            final_decision_requires_local_audit=True,other_cells_cannot_replace_candidate=True)
    immutable(directory/'summary.json',result)
    status(result['state'],phase=phase,completed_runs=len(finals),phase_logical_updates=len(finals)*600,actual_optimizer_executions=actual,metrics=metrics,binding_sha256=binding)

def run(phase):
    binding=verify_binding();require_space();seeds=(26,) if phase=='screen' else (42,2026)
    if phase=='confirmation':
        decision=read(ROOT/'review/screen_decision.json');assert decision['status']=='QUALIFIED_AFTER_LOCAL_AUDIT'
        verify(decision['audit']);verify(decision['summary']);assert decision['binding_sha256']==binding and decision['candidate']==CANDIDATE
        assert read(decision['audit']['path'])['status']=='PASS'
    jobs=[(arm,fold,seed) for fold in range(3) for seed in seeds for arm in (ARMS if phase=='screen' else (CANDIDATE,))]
    finals=[]
    for arm,fold,seed in jobs:
        status('starting_or_resuming_run',phase=phase,arm=arm,fold=fold,seed=seed,completed_runs=len(finals),total_runs=len(jobs),binding_sha256=binding)
        finals.append(train(phase,arm,fold,seed,binding,len(finals),len(jobs)))
    commit(ROOT/f'results/{phase}/all_finals_lock.json',dict(binding_sha256=binding,finals=finals,inference=cfg()['inference'],all_phase_finals_locked_before_heldout=True))
    rows=[]
    for final in finals:
        rows+=evaluate(final,binding)
        status('evaluating_locked_real',phase=phase,completed_runs=len(finals),completed_images=len(rows),total_images=39*len(seeds)*(3 if phase=='screen' else 1),binding_sha256=binding)
    diagnostic(phase,finals,binding,seeds);verify_binding();aggregate(phase,rows,finals,binding,seeds)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['screen','confirmation'],default='screen');args=parser.parse_args()
    torch.set_num_threads(4);owns=False
    try:
        with base.ref.ProcessLock(ROOT) as lock:
            owns=True;atomic_json(ROOT/'process.json',dict(lock.identity,phase=args.phase));run(args.phase)
    except BaseException as exc:
        v=dict(utc=utc_now(),phase=args.phase,error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),owns_process_lock=owns)
        p=ROOT/'results/errors'/f'run_{uuid.uuid4().hex}.json';atomic_json(p,v)
        if owns:status('failed',phase=args.phase,error=entry(p))
        print(json.dumps(v,ensure_ascii=False),file=sys.stderr,flush=True);raise SystemExit(1)
