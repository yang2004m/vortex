from runtime import *
import contextlib,shutil,traceback
from transformers import StoppingCriteria,StoppingCriteriaList

class WallStop(StoppingCriteria):
    def __init__(self,seconds):self.start=time.perf_counter();self.seconds=seconds;self.hit=False
    def __call__(self,input_ids,scores,**kwargs):
        self.hit=time.perf_counter()-self.start>=self.seconds
        return self.hit

def main():
    binding=verify_binding(full=True)
    assert not (ROOT/'results/events.jsonl').exists(), 'No automatic resume or repeated generation'
    assert read(ROOT/'review/contract_tests.json')['state']=='PASS'
    assert read(ROOT/'data/cpu_contract.json')['state']=='PASS'
    start=time.monotonic();tasks=read(ROOT/'data/tasks.json')['records']
    ck={c['arm']:c for c in read(ROOT/'data/checkpoints.json')['records']}
    def limits():
        assert time.monotonic()-start < P['budget']['wall_seconds']
        assert shutil.disk_usage(ROOT).free>=P['budget']['free_floor_bytes']
        assert sum(p.stat().st_size for sub in ['results','logs','data/views','cache'] for p in (ROOT/sub).rglob('*') if p.is_file())<=P['budget']['new_bytes_max']
    event({'event':'run_start','pid':os.getpid(),'binding_sha256':binding,'tasks':len(tasks),'optimizer_updates':0})
    limits();model,proc=load_model();warmup=warm(model,proc)
    original=read(Path(P['source_root'])/'review/preflight.json')
    assert warmup['frozen_sha256']==original['frozen_training_raw_sha256'], 'Reconstructed frozen base differs from original1200 runtime'
    put(ROOT/'review/gpu_preflight.json',dict(warmup,state='PASS',time=utc(),binding_sha256=binding,
        protocol_sha256=sha(ROOT/'protocol.json'),runtime_sha256=sha(ROOT/'code/runtime.py')))
    event({'event':'gpu_preflight_PASS','synthetic_forwards':2,'real_forwards':0,'updates':0,'generations':0})
    actor=None;completed=0;counted=[];initial_adapter=None
    for task in tasks:
        limits()
        if task['actor'] != actor:
            if actor is not None:
                if actor!='base':assert state_sha(adapter_state(model))==ck[actor]['adapter_state_sha256']
                assert frozen_digest(model)==warmup['frozen_sha256']
                assert all(p.grad is None and not p.requires_grad for p in model.parameters())
                event({'event':'actor_terminal','actor':actor,'parameters_unchanged':True,'any_grad':False})
            actor=task['actor']
            if actor!='base':load_adapter(model,ck[actor])
            initial_adapter=state_sha(adapter_state(model))
        inputs,meta=prepare_task(proc,task)
        counted.append(meta['input_tokens']);assert len(set(counted))==1,'Unequal input budget'
        inputs={k:v.cuda() for k,v in inputs.items()}
        stop=WallStop(P['generation']['max_seconds_each'])
        model.requires_grad_(False);model.eval();model.zero_grad(set_to_none=True)
        event({'event':'generation_start','task_id':task['task_id'],'actor':actor,'condition':task['condition'],
               'input':meta,'candidate_ids':task['candidate_ids'],'checkpoint_sha256':ck[actor]['file_sha256'] if actor!='base' else None})
        torch.cuda.synchronize();tick=time.perf_counter()
        with (model.disable_adapter() if actor=='base' else contextlib.nullcontext()):
            with torch.inference_mode():
                generated=model.generate(**inputs,max_new_tokens=P['generation']['max_new_tokens'],do_sample=False,
                    num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
        model.requires_grad_(False)
        torch.cuda.synchronize();seconds=time.perf_counter()-tick
        tokens=generated[:,inputs['input_ids'].shape[1]:]
        raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        capped=int(tokens.shape[1])>=P['generation']['max_new_tokens']
        parsed=decision(raw,capped,stop.hit)
        row={'task_id':task['task_id'],'actor':actor,'condition':task['condition'],'candidate_ids':task['candidate_ids'],
             'input':meta,'raw_output':raw,'output_token_ids':tokens[0].detach().cpu().tolist(),
             'generated_tokens':int(tokens.shape[1]),'token_cap_hit':capped,'wall_stop_hit':stop.hit,
             'seconds':seconds,'parsed':parsed,'binding_sha256':binding,'optimizer_updates':0,
             'adapter_sha256':initial_adapter,'checkpoint_file_sha256':ck[actor]['file_sha256'] if actor!='base' else None,
             'adapter_disabled':actor=='base','time':utc()}
        out=ROOT/'results/raw'/(task['task_id']+'.json');assert not out.exists();put(out,row)
        event({'event':'generation_complete','task_id':task['task_id'],'actor':actor,'condition':task['condition'],
               'decision':parsed['decision'],'raw_sha256':sha(out),'seconds':seconds,'generated_tokens':row['generated_tokens']})
        completed+=1
        if completed%10==0:print(json.dumps({'event':'progress','complete':completed,'total':len(tasks),'actor':actor,'condition':task['condition'],'last_decision':parsed['decision']}),flush=True)
        assert all(p.grad is None for p in model.parameters())
        del inputs,generated,tokens;torch.cuda.empty_cache()
    assert completed==len(tasks)
    if actor!='base':assert state_sha(adapter_state(model))==ck[actor]['adapter_state_sha256']
    assert frozen_digest(model)==warmup['frozen_sha256']
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    event({'event':'actor_terminal','actor':actor,'parameters_unchanged':True,'any_grad':False})
    assert verify_binding(full=False)==binding
    result={'state':'INFERENCE_COMPLETE_PENDING_CPU_AUDIT','time':utc(),'new_generations':completed,
        'cached_baseline_outputs':138,'candidate_decisions':P['counts']['candidate_decisions_with_cache_reuse'],
        'synthetic_forwards':2,'preflight_generations':0,'real_preflight_forwards':0,'new_optimizer_updates':0,
        'all_parameters_unchanged':True,'any_grad':False,'elapsed_seconds':time.monotonic()-start,
        'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'input_tokens_each':counted[0]}
    put(ROOT/'results/inference_receipt.json',result);event({'event':'inference_complete',**result})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        put(ROOT/'results'/('failure_'+str(os.getpid())+'.json'),{'state':'FAILED','time':utc(),'pid':os.getpid(),'error':repr(e),'traceback':traceback.format_exc()})
        if (ROOT/'results/events.jsonl').exists():event({'event':'failure','pid':os.getpid(),'error':repr(e)})
        traceback.print_exc();sys.exit(1)
