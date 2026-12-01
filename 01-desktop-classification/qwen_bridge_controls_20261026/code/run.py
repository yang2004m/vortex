from shared import *
import sys,traceback,gc

def global_example(proc,record,supervised,arm):
    from runtime import prepare_task
    task={'task_id':record['id'],'kind':'global','image_id':record['id'],'aux_by_arm':{arm:''}}
    if supervised:
        task['primary_target']=json.dumps([[round(b[0]*1000/record['width']),round(b[1]*1000/record['height']),
             round(b[2]*1000/record['width']),round(b[3]*1000/record['height'])] for b in sorted(record['boxes'],key=tuple)],separators=(', ',': '))
    return prepare_task(proc,task,{record['id']:record},arm,supervised)

def main():
    from gates import all_gates
    gate=all_gates(True);assert gate['ready'],gate
    assert not any(r['event']=='worker_started' for r in journal()),'No duplicate worker or automatic resume'
    binding=verify_binding(True);p=read(ROOT/'protocol.json');pre=read(ROOT/'review/gpu_preflight.json')
    assert pre['state']=='PASS' and pre['binding_sha256']==binding and pre['forecast']['fits_budget']
    import runtime as rt
    import torch
    from formats import decode_boxes
    from transformers import StoppingCriteria,StoppingCriteriaList
    class WallStop(StoppingCriteria):
        def __init__(self):self.started=time.perf_counter();self.wall_hit=False
        def __call__(self,input_ids,scores,**kwargs):
            self.wall_hit=time.perf_counter()-self.started>=p['evaluation']['generation_max_seconds'];return self.wall_hit
    event('worker_started',pid=os.getpid(),binding_sha256=binding)
    tasks=read(ROOT/'data/tasks.json')['tasks'];bytask={x['task_id']:x for x in tasks}
    records={x['id']:x for x in read(ROOT/'data/train.json')['records']}
    order=read(ROOT/'data/order.json')['updates'];manifest=read(ROOT/'data/input_manifest.json');checkpoints=[]
    for arm in p['arms']:
        limits();model,proc,info=rt.load_model(arm);warm=rt.warm(model,proc)
        proof=pre['arms'][arm];initial=ROOT/proof['initial_record']['path']
        assert sha(initial)==proof['initial_record']['file_sha256']
        state=torch.load(initial,map_location='cpu',weights_only=False)
        opt=rt.optimizer(model);scale=rt.scaler();rt.restore(model,opt,scale,state)
        assert not opt.state_dict()['state'] and rt.frozen_value_sha(model)==proof['frozen_numeric_sha256']
        event('arm_initialized',arm=arm,initial_state_sha256=sha(initial),model_info=info,warm=warm)
        refs={x['task_id']:x for x in manifest['arms'][arm]};cache={};before=rt.rng_state()
        for task in tasks:
            e=rt.prepare_task(proc,task,records,arm)
            assert e['metadata']=={k:v for k,v in refs[task['task_id']].items() if k not in ['task_id','image_id','kind']}
            cache[task['task_id']]=e
        assert rt.equal_tree(before,rt.rng_state())
        torch.cuda.reset_peak_memory_stats()
        for batch in order:
            step=batch['step'];examples=[cache[t] for t in batch['tasks']]
            event('update_start',arm=arm,step=step,task_ids=batch['tasks'],
                  input_sha256=[e['metadata']['input_sha256'] for e in examples])
            started=time.perf_counter();outcome=rt.update(model,opt,scale,examples,{'phase':'real','arm':arm,'step':step})
            torch.cuda.synchronize();assert outcome['optimizer_step']==step
            event('update_complete',arm=arm,step=step,task_ids=batch['tasks'],seconds=time.perf_counter()-started,
                  peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,**outcome)
            if step in p['training']['checkpoints']:
                rec=rt.checkpoint(ROOT/'results/runs'/arm/f'step_{step:04d}.pt',model,opt,scale,arm,step,
                     proof['initial_adapter_sha256'],proof['frozen_numeric_sha256'])
                checkpoints.append(rec);event('checkpoint_saved',**rec)
            if step%25==0:print(json.dumps({'arm':arm,'step':step,'loss':outcome['loss']}),flush=True)
        model.zero_grad(set_to_none=True);assert rt.frozen_value_sha(model)==proof['frozen_numeric_sha256']
        event('arm_training_complete',arm=arm,step=1200,any_grad=any(x.grad is not None for x in model.parameters()))
        del model,proc,opt,scale,state,cache,e,examples;gc.collect();torch.cuda.empty_cache()
    assert len(checkpoints)==8
    selected=[r for r in checkpoints if r['step']==1200]
    dump(ROOT/'results/evaluation.lock.json',{'state':'ALL_TRAINING_COMPLETE_STAGES_LOCKED','binding_sha256':binding,
         'checkpoints':selected,'optimizer_updates':2400,'real_generations_before_lock':0,'time':utc()},new=True)
    event('all_training_locked',updates_completed=2400,checkpoints=2,new_generations=0)
    labels=read(ROOT/'data/development_labels.json')['records'];inputs=read(ROOT/'data/development_inputs.json')['records']
    assert all('boxes' not in r for r in inputs)
    meta={(x['arm'],x['id']):x for x in manifest['development']}
    for rec in selected:
        arm=rec['arm'];proof=pre['arms'][arm];model,proc,info=rt.load_model(arm);rt.warm(model,proc)
        assert sha(ROOT/rec['path'])==rec['file_sha256']
        ck=torch.load(ROOT/rec['path'],map_location='cpu',weights_only=False);rt.load_adapter(model,ck['adapter']);del ck
        model.gradient_checkpointing_disable();model.eval();model.zero_grad(set_to_none=True)
        folder=ROOT/'results/predictions'/arm;folder.mkdir(parents=True,exist_ok=False)
        for im in sorted(labels,key=lambda x:x['id']):
            limits();e=global_example(proc,im,True,arm);assert e['metadata']==meta[(arm,im['id'])]['loss']
            with torch.inference_mode():loss,values=rt.span_losses(model,e)
            event('development_loss_complete',arm=arm,step=1200,id=im['id'],primary_loss=values['primary'],
               primary_tokens=e['spans'][0]['end']-e['spans'][0]['start'],input_sha256=e['metadata']['input_sha256'],
               any_grad=any(x.grad is not None for x in model.parameters()))
            del loss,e
        for im in sorted(inputs,key=lambda x:x['id']):
            limits();e=global_example(proc,im,False,arm);assert e['metadata']==meta[(arm,im['id'])]['generation']
            inp={k:v.cuda() for k,v in e['inputs'].items()};prefix=inp['input_ids'].shape[1];stop=WallStop()
            event('generation_start',arm=arm,step=1200,id=im['id'],input_sha256=e['metadata']['input_sha256'],checkpoint_sha256=rec['file_sha256'])
            started=time.perf_counter()
            with torch.inference_mode():
                generated=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,
                                         stopping_criteria=StoppingCriteriaList([stop]))
            torch.cuda.synchronize();ids=generated[0,prefix:].tolist()
            raw=proc.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            output=folder/(im['id']+'.json')
            dump(output,{'id':im['id'],'filename':im['filename'],'arm':arm,'step':1200,'image_sha256':im['sha256'],
              'input_sha256':e['metadata']['input_sha256'],'checkpoint_sha256':rec['file_sha256'],'raw_output':raw,
              'token_ids':ids,'generated_tokens':len(ids),'seconds':time.perf_counter()-started,'json_stop':False,
              'wall_stop':stop.wall_hit,'cap_hit':len(ids)>=160,'parsed':decode_boxes(raw,im['width'],im['height']),
              'optimizer_updates_during_evaluation':0},new=True)
            event('generation_complete',arm=arm,step=1200,id=im['id'],output_path=output.relative_to(ROOT).as_posix(),
                  output_sha256=sha(output),generated_tokens=len(ids))
            del inp,e,generated
        terminal={'adapter_sha256':rt.state_sha(rt.adapter_state(model)),'frozen_numeric_sha256':rt.frozen_value_sha(model),
                  'any_grad':any(x.grad is not None for x in model.parameters())}
        assert terminal['adapter_sha256']==rec['adapter_sha256'] and terminal['frozen_numeric_sha256']==proof['frozen_numeric_sha256'] and not terminal['any_grad']
        dump(folder/'terminal.json',terminal,new=True);event('evaluation_stage_complete',arm=arm,step=1200)
        del model,proc;gc.collect();torch.cuda.empty_cache()
    assert sum(r['event']=='generation_complete' for r in journal())==92
    assert sum(r['event']=='development_loss_complete' for r in journal())==92
    assert verify_binding(False)==binding
    event('computations_complete_pending_audit',unique_updates=2400,new_generations=92)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        event('worker_failed',error=repr(e),traceback=traceback.format_exc());traceback.print_exc();sys.exit(1)
