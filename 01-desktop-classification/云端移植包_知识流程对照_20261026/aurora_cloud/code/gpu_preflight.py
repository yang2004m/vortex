from runtime import *
import traceback


def main():
    limits()
    binding=verify_binding(full=True)
    anchor=ROOT/'review/gpu_budget_anchor.json'
    assert not anchor.exists(), 'Preflight cannot silently repeat; preserve old attempt first'
    dump(anchor,{'started_unix':time.time(),'time':utc(),'scope':'All GPU preflight/real training/evaluation attempts, authorized wall total'},new=True)
    event('gpu_preflight_start',pid=os.getpid(),binding_sha256=binding,real_updates=0)
    model,proc,info=load_model()
    warmup=warm(model,proc)
    initial=adapter_state(model);initial_sha=state_sha(initial);base=frozen_value_sha(model)
    opt=optimizer(model);scale=scaler();initial_rng=rng_state()
    initial_record=checkpoint(ROOT/'review/initial_state.pt',model,opt,scale,'BASE',0,initial_sha,base)
    cpu=read(ROOT/'review/cpu_preflight.json')
    max_tokens=max(r['input_tokens'] for r in cpu['maxima'].values())
    im=Image.new('RGB',(448,448),(15,15,15));ImageDraw.Draw(im).rectangle([110,110,330,330],outline=(20,220,245),width=1)
    auxiliary='这是合成测试：先检查连续轮廓，再检查局部弯折；不把亮度或位置当作确定标签。'
    example=prepare_images(proc,[im,im],'region','{"decision":"non_target"}',auxiliary)
    while example['metadata']['input_tokens']<max_tokens:
        auxiliary+='仅用于合成测试。'
        example=prepare_images(proc,[im,im],'region','{"decision":"non_target"}',auxiliary)
    example['task_id']='synthetic_max_length'
    assert example['metadata']['input_tokens']<=P['training']['max_sequence_tokens']
    examples=[example]*4
    outcomes=[]
    torch.cuda.reset_peak_memory_stats()
    def do(index):
        event('synthetic_update_start',index=index)
        started=time.perf_counter()
        row=update(model,opt,scale,examples,{'phase':'synthetic','arm':'FIXTURE','step':index})
        torch.cuda.synchronize();row['seconds']=time.perf_counter()-started
        outcomes.append(row);event('synthetic_update_complete',index=index,**row)
    do(1)
    rec=checkpoint(ROOT/'review/synthetic_resume.pt',model,opt,scale,'FIXTURE',1,initial_sha,base)
    do(2);expected=snapshot(model,opt,scale)
    restored=torch.load(ROOT/rec['path'],map_location='cpu',weights_only=False)
    restore(model,opt,scale,restored);do(3);actual=snapshot(model,opt,scale)
    exact={k:equal_tree(expected[k],actual[k]) for k in expected}
    assert all(exact.values()),exact
    assert frozen_value_sha(model)==base
    del expected,actual,restored;model.zero_grad(set_to_none=True)
    seed_state=torch.load(ROOT/initial_record['path'],map_location='cpu',weights_only=False)
    restore(model,opt,scale,seed_state)
    assert equal_tree(snapshot(model,opt,scale),{k:seed_state[k] for k in ['adapter','optimizer','scaler','rng']})
    # One two-token synthetic call exercises the same autocast inference transition as formal evaluation.
    model.eval();model.gradient_checkpointing_disable()
    plain=prepare_images(proc,[im],'global')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        tokens=model.generate(**{k:v.cuda() for k,v in plain['inputs'].items()},max_new_tokens=2,
                              do_sample=False,num_beams=1,use_cache=True)
    event('synthetic_generation_complete',calls=1,tokens=int(tokens.shape[1]-plain['inputs']['input_ids'].shape[1]))
    assert frozen_value_sha(model)==base and state_sha(adapter_state(model))==initial_sha
    assert all(p.grad is None for p in model.parameters())
    steps=[r['seconds'] for r in outcomes]
    estimated_training=max(steps)*3600
    # A measured worst-length synthetic batch is conservative; reserve time for generation/audit.
    remaining=P['budget']['wall_seconds_max']-(time.time()-read(anchor)['started_unix'])
    forecast={'max_synthetic_batch_seconds':max(steps),'worst_length_training_seconds':estimated_training,
              'reserve_seconds':3600,'remaining_wall_seconds':remaining,
              'fits_authorized_wall_budget':estimated_training+3600<remaining}
    report={'state':'PASS','time':utc(),'binding_sha256':binding,'model_info':info,'warmup':warmup,
        'initial_record':initial_record,'initial_adapter_sha256':initial_sha,'frozen_numeric_sha256':base,
        'exact_disk_resume_next_step':exact,'synthetic_updates_started':3,'synthetic_updates_completed':3,
        'real_model_forwards':0,'real_optimizer_updates':0,'real_generations':0,
        'synthetic_generation_calls':1,'synthetic_generation_tokens':2,
        'maximum_real_input_tokens':max_tokens,'synthetic_input_tokens':example['metadata']['input_tokens'],
        'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'synthetic_metrics':outcomes,'forecast':forecast}
    dump(ROOT/'review/gpu_preflight.json',report,new=True)
    event('gpu_preflight_complete',peak_reserved_MiB=report['peak_reserved_MiB'],forecast=forecast)
    print(json.dumps({'event':'GPU_PREFLIGHT_PASS','synthetic_updates':3,'peak_reserved_MiB':report['peak_reserved_MiB'],'forecast':forecast}),flush=True)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        failure={'state':'FAIL','time':utc(),'pid':os.getpid(),'error':repr(error),'traceback':traceback.format_exc()}
        dump(ROOT/'review'/('gpu_preflight_failure_'+str(os.getpid())+'.json'),failure,new=True)
        event('gpu_preflight_failed',**failure)
        traceback.print_exc();sys.exit(1)
