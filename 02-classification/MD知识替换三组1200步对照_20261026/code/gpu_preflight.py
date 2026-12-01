from runtime import *
import traceback


def main():
    limits();binding=verify_binding(full=True)
    anchor=ROOT/'review/gpu_budget_anchor.json';assert not anchor.exists(),'No silent repeat of GPU preflight'
    dump(anchor,{'time':utc(),'started_unix':time.time(),'scope':'All GPU preflight/training/evaluation attempts,24h total'},new=True)
    event('gpu_preflight_start',pid=os.getpid(),binding_sha256=binding,real_updates=0)
    model,proc,info=load_model();select_arm('A_basic');warmup=warm(model,proc)
    initial_sha=state_sha(adapter_state(model));base=frozen_value_sha(model)
    opt=optimizer(model);scale=scaler()
    initial_record=checkpoint(ROOT/'review/initial_state.pt',model,opt,scale,'BASE',0,initial_sha,base)
    maximum=max(x['input_tokens'] for x in read(ROOT/'review/cpu_preflight.json')['maxima'].values())
    im=Image.new('RGB',(440,440),(15,15,15));ImageDraw.Draw(im).rectangle([110,110,330,330],outline=(180,180,180),width=7)
    select_arm('B_knowledge');boxes=[]
    while True:
        i=len(boxes);boxes.append([100+i,100+i,700+i,700+i])
        example=prepare_images(proc,[im],'global',json.dumps(boxes,separators=(', ',': ')))
        if example['metadata']['input_tokens']>=maximum:break
    example['task_id']='synthetic_max_length';examples=[example]*4;outcomes=[]
    torch.cuda.reset_peak_memory_stats()
    def do(i):
        limits();event('synthetic_update_start',index=i)
        began=time.perf_counter();row=update(model,opt,scale,examples,{'phase':'synthetic','arm':'FIXTURE','step':i})
        torch.cuda.synchronize();row['seconds']=time.perf_counter()-began;outcomes.append(row)
        event('synthetic_update_complete',index=i,**row)
    do(1);resume=checkpoint(ROOT/'review/synthetic_resume.pt',model,opt,scale,'FIXTURE',1,initial_sha,base)
    do(2);expected=snapshot(model,opt,scale)
    restore(model,opt,scale,torch.load(ROOT/resume['path'],map_location='cpu',weights_only=False));do(3)
    actual=snapshot(model,opt,scale);exact={k:equal_tree(expected[k],actual[k]) for k in expected};assert all(exact.values()),exact
    del expected,actual
    seed_state=torch.load(ROOT/initial_record['path'],map_location='cpu',weights_only=False);restore(model,opt,scale,seed_state)
    assert equal_tree(snapshot(model,opt,scale),{k:seed_state[k] for k in ['adapter','optimizer','scaler','rng']})
    assert frozen_value_sha(model)==base
    model.gradient_checkpointing_disable();model.eval();model.zero_grad(set_to_none=True)
    plain=prepare_images(proc,[im],'global')
    with torch.inference_mode():
        generated=model.generate(**{k:v.cuda() for k,v in plain['inputs'].items()},max_new_tokens=2,do_sample=False,num_beams=1,use_cache=True)
    event('synthetic_generation_complete',calls=1,tokens=int(generated.shape[1]-plain['inputs']['input_ids'].shape[1]))
    assert frozen_value_sha(model)==base and state_sha(adapter_state(model))==initial_sha
    assert all(p.grad is None for p in model.parameters())
    remaining=P['budget']['wall_seconds_max']-(time.time()-read(anchor)['started_unix'])
    forecast={'max_synthetic_batch_seconds':max(r['seconds'] for r in outcomes),'worst_length_training_seconds':max(r['seconds'] for r in outcomes)*3600,
        'reserve_seconds':3600,'remaining_wall_seconds':remaining,'scope':'All four samples use longest knowledge prompt; A is actually shorter',
        'fits_authorized_wall_budget':max(r['seconds'] for r in outcomes)*3600+3600<remaining}
    result={'state':'PASS','time':utc(),'binding_sha256':binding,'model_info':info,'warmup':warmup,'initial_record':initial_record,
        'initial_adapter_sha256':initial_sha,'frozen_numeric_sha256':base,'exact_disk_resume_next_step':exact,
        'synthetic_updates_started':3,'synthetic_updates_completed':3,'real_model_forwards':0,'real_optimizer_updates':0,'real_generations':0,
        'synthetic_generation_calls':1,'maximum_real_input_tokens':maximum,'synthetic_input_tokens':example['metadata']['input_tokens'],
        'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'synthetic_metrics':outcomes,'forecast':forecast}
    dump(ROOT/'review/gpu_preflight.json',result,new=True);event('gpu_preflight_complete',forecast=forecast,peak_reserved_MiB=result['peak_reserved_MiB'])
    print(json.dumps({'state':'GPU_PREFLIGHT_PASS','forecast':forecast,'peak_reserved_MiB':result['peak_reserved_MiB']}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        failure={'state':'FAIL','time':utc(),'pid':os.getpid(),'error':repr(error),'traceback':traceback.format_exc()}
        dump(ROOT/'review'/('gpu_preflight_failure_'+str(os.getpid())+'.json'),failure,new=True)
        event('gpu_preflight_failed',**failure);traceback.print_exc();sys.exit(1)
