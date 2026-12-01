"""Nine fixed shape-pair runs. No heldout inference until all finals lock."""
import argparse,time,traceback,uuid
from study import *
from shape_pairs import make_pair,update
from diagnostic import run_diagnostic
from torch.nn import functional as F


def train(fold,seed,binding,completed):
    directory=ROOT/f'results/runs/fold_{fold}/seed_{seed}';cpdir=directory/'checkpoints';cpdir.mkdir(parents=True,exist_ok=True)
    index=base.engine.verify_checkpoint_index(cpdir)
    control=next(x for x in read(ROOT/'data/control_references.json')['runs'] if x['fold']==fold and x['seed']==seed)
    plan=read(control['plan']['path'])['plans'];verify(control['plan'])
    trainrecords=[r for r in records() if r['fold']!=fold]
    base.seed_all(seed);model=base.new_model(torch.device('cuda'))
    initial=base.model_state_hash(model);encoder=base.model_state_hash(model.encoder)
    assert initial==control['initial_model_state_sha256'] and encoder==control['encoder_sha256']
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    base.seed_all(seed);history=[];start=0

    def validate(saved):
        assert saved['binding_sha256']==binding and saved['protocol']==cfg() and saved['arm']==ARM
        assert saved['checkpoint_format']=='exact_nonencoder_delta_v1'
        assert saved['seed']==seed and saved['fold']==fold and saved['source_sha256']==base.SOURCE_SHA
        assert saved['initial_model_state_sha256']==initial and saved['encoder_sha256']==encoder
        assert len(saved['history'])==saved['completed_optimizer_steps']<=600
        for i,h in enumerate(saved['history']):
            p=plan[i]
            assert h['step']==p['step'] and h['sample_ids']==p['sample_ids'] and h['aux_cache_sha256']==p['aux_cache_sha256']
            assert h['pair_image_sha256']==p['pair']['image_sha256'] and h['pair_grid_sha256']==p['pair']['grid_sha256'] and h['pair_metadata_sha256']==p['pair']['metadata_sha256']
            assert all(np.isfinite(h[k]) for k in ('loss','real_detection_loss','aux_curve','aux_axial'))
    if index['checkpoints']:
        saved=torch.load(cpdir/index['checkpoints'][-1]['file'],map_location='cpu',weights_only=False);validate(saved)
        strict_reconstruct(model,saved);assert base.model_state_hash(model)==saved['model_state_sha256']
        optimizer.load_state_dict(saved['optimizer']);base.restore_rng(saved['rng'])
        start=saved['completed_optimizer_steps'];history=saved['history'];del saved
    aux_index=base.cache_index();started=time.perf_counter()
    with (directory/'optimizer_executions.jsonl').open('a',encoding='utf-8',newline='\n') as journal:
        for step in range(start+1,601):
            p=plan[step-1];rr=base.engine.batch_records(trainrecords,seed,step,4)
            assert [r['id'] for r in rr]==p['sample_ids']
            real=base.make_batch(rr,448);aux=base.cache_batch(seed,step,aux_index)
            pair=make_pair(seed,step)
            assert all(pair[k]==p['pair'][k] for k in ('image_sha256','grid_sha256','metadata_sha256'))
            imagehash=tensor_hash(real['image'])
            metrics=update(model,optimizer,real,aux,pair,torch.device('cuda'))
            h=dict(step=step,sample_ids=p['sample_ids'],aux_cache_sha256=p['aux_cache_sha256'],
                pair_image_sha256=pair['image_sha256'],pair_grid_sha256=pair['grid_sha256'],pair_metadata_sha256=pair['metadata_sha256'],actual_real_image_tensor_sha256=imagehash,**metrics)
            history.append(h)
            journal.write(json.dumps(dict(pid=os.getpid(),step=step,utc=utc_now(),binding_sha256=binding,loss=metrics['loss']))+'\n');journal.flush();os.fsync(journal.fileno())
            if step%25==0:
                require_space();stamp=dict(state='training',fold=fold,seed=seed,step=step,total=600,metrics=metrics,
                    elapsed_seconds=time.perf_counter()-started,binding_sha256=binding,updated_utc=utc_now())
                atomic_json(directory/'run_status.json',stamp)
                status('training',fold=fold,seed=seed,run_step=step,completed_runs=completed,
                    completed_logical_updates=completed*600+step,metrics=metrics,binding_sha256=binding)
            if step in (200,400,600):
                verify_binding(False);require_space()
                assert base.model_state_hash(model.encoder)==encoder
                saved=dict(schema_version=1,formal_training=True,arm=ARM,fold=fold,seed=seed,protocol=cfg(),source_sha256=base.SOURCE_SHA,
                    binding_sha256=binding,initial_model_state_sha256=initial,encoder_sha256=encoder,
                    completed_optimizer_steps=step,history=history,model=delta_state(model),checkpoint_format='exact_nonencoder_delta_v1',optimizer=optimizer.state_dict(),
                    rng=base.rng_state(),model_state_sha256=base.model_state_hash(model),created_utc=utc_now(),device='cuda',scheduler=None,amp_scaler=None)
                base.engine.save_checkpoint_once(cpdir,saved,index)
    assert index['checkpoints'][-1]['step']==600
    last=cpdir/index['checkpoints'][-1]['file'];target=cpdir/'final.pt'
    if not target.exists():
        require_space();temp=target.with_name('final.pt.tmp-'+uuid.uuid4().hex);shutil.copyfile(last,temp);os.replace(temp,target)
    assert sha(target)==index['checkpoints'][-1]['sha256']
    if 'final' not in index:index['final']=dict(sha256=sha(target),step=600);atomic_json(cpdir/'resume.json',index)
    final=torch.load(target,map_location='cpu',weights_only=False);validate(final)
    strict_reconstruct(model,final);assert base.model_state_hash(model)==final['model_state_sha256']
    result=dict(fold=fold,seed=seed,arm=ARM,**entry(target),source_sha256=base.SOURCE_SHA,completed_optimizer_steps=600,
        initial_model_state_sha256=initial,model_state_sha256=final['model_state_sha256'],encoder_sha256=encoder,
        control_final_sha256=control['final']['sha256'],plan_sha256=control['plan']['sha256'],encoder_unchanged=True)
    commit(directory/'final_lock.json',dict(final=result,binding_sha256=binding,inference=cfg()['inference']))
    atomic_json(directory/'run_status.json',dict(state='trained_final_locked',step=600,final=result,updated_utc=utc_now()))
    del model,optimizer,final;torch.cuda.empty_cache();return result


def load_final(final):
    verify(final);model=base.new_model(torch.device('cuda'))
    saved=torch.load(final['path'],map_location='cpu',weights_only=False)
    assert saved['formal_training'] and saved['completed_optimizer_steps']==600 and saved['protocol']==cfg()
    strict_reconstruct(model,saved);assert base.model_state_hash(model)==saved['model_state_sha256']==final['model_state_sha256']
    assert base.model_state_hash(model.encoder)==final['encoder_sha256']
    model.eval();return model


def evaluate(final,binding):
    directory=ROOT/f"results/runs/fold_{final['fold']}/seed_{final['seed']}/evaluation";directory.mkdir(exist_ok=True)
    receipt=directory/'complete.json'
    if receipt.exists():
        v=read(receipt);assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding
        for x in v['files']:verify(x)
        return read(directory/'records.json')['records']
    model=load_final(final);before=base.model_state_hash(model);rows=[];files=[]
    for record in [r for r in records() if r['fold']==final['fold']]:
        path=directory/(record['id']+'.json');npz=path.with_suffix('.npz')
        if path.exists():
            tx=read(path);assert digest(tx['payload'])==tx['payload_sha256'];v=tx['payload']
            assert v['final_sha256']==final['sha256'] and v['binding_sha256']==binding
            assert v['record']['ground_truth_boxes_native']==record['boxes'] and v['record']['image_sha256']==record['sha256']
            for x in v['files']:verify(x)
            rows.append(v['record']);files+=v['files']+[entry(path)];continue
        with torch.inference_mode():
            out=model(base.record_image(record,448).unsqueeze(0).cuda())
            predicted=detector.decode(out,448,score_threshold=.3,nms_iou=.3,topk=10)[0]
            raw=detector.decode(out,448,score_threshold=0.,nms_iou=1.,topk=10)[0]
            arrays={k:out[k][0].float().cpu().numpy() for k in ('center_logits','curve_logits','tangent','wh','offset')}
            arrays['center_probability']=out['center_logits'][0,0].sigmoid().cpu().numpy()
        npzentry=save_npz(npz,**arrays,input_size=448,wh_reference_size=224,original_width=record['width'],original_height=record['height'],
            binding_sha256=binding,final_sha256=final['sha256'],image_sha256=record['sha256'])
        native=base.original_predictions(predicted,record['width'],record['height'],448)
        native_raw=base.original_predictions(raw,record['width'],record['height'],448)
        row=dict(id=record['id'],fold=record['fold'],seed=final['seed'],arm=ARM,image_path=record['path'],image_sha256=record['sha256'],
            group_id=record['group_id'],width=record['width'],height=record['height'],ground_truth_boxes_native=record['boxes'],
            predictions_native=native,predictions_input448=predicted,top10_candidates_before_threshold_and_nms_native=native_raw,
            center_heatmap=str(npz),gt_region_scores=detector.gt_region_scores(arrays['center_probability'],record['boxes'],record['width'],record['height']),
            final_sha256=final['sha256'],source_sha256=base.SOURCE_SHA,binding_sha256=binding,input_size=448,peak_window=5,scope=SCOPE,
            **base.engine.match_one_to_one(native,record['boxes'],.5))
        commit(path,dict(record=row,files=[npzentry],binding_sha256=binding,final_sha256=final['sha256']))
        rows.append(row);files += [npzentry,entry(path)]
    assert before==base.model_state_hash(model)
    immutable(directory/'records.json',dict(records=rows,metrics=base.engine.pooled_metrics(rows),model_unchanged=True))
    files.append(entry(directory/'records.json'))
    atomic_json(receipt,dict(final_sha256=final['sha256'],binding_sha256=binding,files=files))
    del model;torch.cuda.empty_cache();return rows


def aggregate(new_rows,finals,binding):
    controls=[]
    refs=read(ROOT/'data/control_references.json');verify(refs['oof_records'])
    for r in read(refs['oof_records']['path'])['records']:
        if r['arm']=='geometry_replay448':
            controls.append(dict(r,arm=CONTROL,original_arm=r['arm']))
    rows=controls+new_rows;assert len(rows)==234
    metrics=[];folds=[];ious=[];centers=[];stats={}
    from scipy.optimize import linear_sum_assignment
    for arm in (CONTROL,ARM):
        for seed in SEEDS:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed]
            assert len(rr)==39 and sum(r['gt_count'] for r in rr)==45
            metrics.append(dict(arm=arm,seed=seed,images=39,**base.engine.pooled_metrics(rr)))
            for fold in range(3):folds.append(dict(arm=arm,seed=seed,fold=fold,**base.engine.pooled_metrics([r for r in rr if r['fold']==fold])))
            for threshold in (.1,.2,.3,.4,.5,.6,.7,.75,.8,.9):
                mm=[base.engine.match_one_to_one(r['predictions_native'],r['ground_truth_boxes_native'],threshold) for r in rr]
                ious.append(dict(arm=arm,seed=seed,strict_iou=threshold,**base.engine.pooled_metrics(mm)))
            counts=[]
            for r in rr:
                pp=np.asarray([[p[k] for k in ('x1','y1','x2','y2')] for p in r['predictions_native']]).reshape(-1,4)
                gt=np.asarray(r['ground_truth_boxes_native']);cc=(pp[:,:2]+pp[:,2:])/2
                valid=(cc[:,None,:]>=gt[None,:,:2]).all(-1)&(cc[:,None,:]<=gt[None,:,2:]).all(-1)
                tp=0
                if len(pp):
                    ii,jj=linear_sum_assignment(np.where(valid,min(len(pp),len(gt))+1.,-1.),maximize=True);tp=int(valid[ii,jj].sum())
                counts.append(dict(tp=tp,fp=len(pp)-tp,fn=len(gt)-tp,gt_count=len(gt)))
            centers.append(dict(arm=arm,seed=seed,**base.engine.pooled_metrics(counts)))
        stats[arm]={k:dict(mean=float(np.mean([r[k] for r in metrics if r['arm']==arm])),sample_sd=float(np.std([r[k] for r in metrics if r['arm']==arm],ddof=1))) for k in ('f1','precision','recall')}
    paired=[]
    for seed in SEEDS:
        control=next(x for x in metrics if x['arm']==CONTROL and x['seed']==seed);new=next(x for x in metrics if x['arm']==ARM and x['seed']==seed)
        paired.append(dict(seed=seed,f1_change=new['f1']-control['f1'],tp_change=new['tp']-control['tp'],fp_change=new['fp']-control['fp'],fn_change=new['fn']-control['fn']))
    actual=sum(len(p.read_text('utf-8').splitlines()) for p in (ROOT/'results/runs').glob('fold_*/seed_*/optimizer_executions.jsonl'))
    immutable(ROOT/'results/oof_records.json',dict(records=rows,scope=SCOPE))
    for name,data in [('seed_metrics',metrics),('fold_metrics',folds),('iou_metrics',ious),('center_metrics',centers),('paired_differences',paired)]:csvfile(ROOT/f'results/{name}.csv',data)
    csvfile(ROOT/'results/oof_source.csv',[dict(id=r['id'],arm=r['arm'],seed=r['seed'],fold=r['fold'],tp=r['tp'],fp=r['fp'],fn=r['fn'],
        ground_truth=r['ground_truth_boxes_native'],predictions=r['predictions_native'],raw_top10=r['top10_candidates_before_threshold_and_nms_native'],
        final_sha256=r['final_sha256'],image_sha256=r['image_sha256'],center_heatmap=r['center_heatmap']) for r in rows])
    value=dict(state='computations_complete_pending_local_numeric_visual_audit',completed_utc=utc_now(),binding_sha256=binding,
        mean_and_sample_sd=stats,seed_metrics=metrics,fold_metrics=folds,paired_differences=paired,supplementary_iou_metrics=ious,
        supplementary_center_metrics=centers,finals=finals,formal_logical_updates=5400,actual_optimizer_executions=actual,
        source_sha256=base.SOURCE_SHA,new_models=9,controls_reused=9,scope=SCOPE,independent_P2=False,
        no_threshold_or_checkpoint_selection=True,shape_pair_is_only_added_training_objective=True)
    immutable(ROOT/'results/summary.json',value)
    status(value['state'],completed_runs=9,completed_logical_updates=5400,actual_optimizer_executions=actual,metrics=stats,binding_sha256=binding)


def run():
    binding=verify_binding();assert cfg()['steps']==600 and cfg()['seeds']==list(SEEDS)
    require_space();finals=[]
    for fold in range(3):
        for seed in SEEDS:
            status('starting_or_resuming_run',fold=fold,seed=seed,completed_runs=len(finals),binding_sha256=binding)
            finals.append(train(fold,seed,binding,len(finals)))
    commit(ROOT/'results/all_finals_lock.json',dict(binding_sha256=binding,finals=finals,inference=cfg()['inference'],all9_locked_before_heldout=True))
    rows=[]
    for final in finals:
        rows+=evaluate(final,binding)
        status('evaluating_locked_real',completed_runs=9,completed_images=len(rows),total_images=117,binding_sha256=binding)
    run_diagnostic(finals,binding)
    verify_binding();aggregate(rows,finals,binding)


if __name__=='__main__':
    torch.set_num_threads(4);owns=False
    try:
        with base.ref.ProcessLock(ROOT) as lock:
            owns=True;atomic_json(ROOT/'process.json',lock.identity);run()
    except BaseException as exc:
        value=dict(utc=utc_now(),error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),owns_process_lock=owns)
        p=ROOT/'results/errors'/f'run_{uuid.uuid4().hex}.json';atomic_json(p,value)
        if owns:status('failed',error=entry(p))
        print(json.dumps(value,ensure_ascii=False),file=sys.stderr,flush=True);raise SystemExit(1)
