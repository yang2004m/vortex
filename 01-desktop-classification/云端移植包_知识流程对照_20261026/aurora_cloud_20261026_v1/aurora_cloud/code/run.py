from runtime import *
from formats import first_json, decode_boxes
from transformers import StoppingCriteria, StoppingCriteriaList
import traceback


class JsonOrTimeStop(StoppingCriteria):
    def __init__(self, tokenizer, prefix):
        self.tokenizer=tokenizer;self.prefix=prefix;self.started=time.perf_counter()
        self.json_complete=False;self.wall_hit=False
    def __call__(self, input_ids, scores, **kwargs):
        raw=self.tokenizer.decode(input_ids[0,self.prefix:].tolist(),skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)
        self.json_complete=first_json(raw)[1]
        self.wall_hit=time.perf_counter()-self.started>=P['evaluation']['generation_max_seconds']
        return self.json_complete or self.wall_hit


def global_example(proc, record, supervised):
    task={'task_id':record['id'],'kind':'global','image_id':record['id'],
          'aux_by_arm':{'K0':''}}
    if supervised:
        task['primary_target']=json.dumps(sorted([[round(b[0]*1000/record['width']),round(b[1]*1000/record['height']),
                                                  round(b[2]*1000/record['width']),round(b[3]*1000/record['height'])]
                                                 for b in record['boxes']]),separators=(',',':'))
    return prepare_task(proc,task,{record['id']:record},'K0',supervised)


def main():
    assert not any(r['event']=='worker_started' for r in journal()), 'No automatic resume or duplicate worker'
    binding=verify_binding(full=True)
    pre=read(ROOT/'review/gpu_preflight.json')
    assert pre['state']=='PASS' and pre['binding_sha256']==binding
    assert pre['forecast']['fits_authorized_wall_budget'], 'Measured runtime forecast exceeds frozen wall budget'
    limits();event('worker_started',pid=os.getpid(),binding_sha256=binding)
    model,proc,info=load_model();warm(model,proc)
    initial=torch.load(ROOT/pre['initial_record']['path'],map_location='cpu',weights_only=False)
    assert sha(ROOT/pre['initial_record']['path'])==pre['initial_record']['file_sha256']
    assert state_sha(adapter_state(model))==pre['initial_adapter_sha256']
    assert frozen_value_sha(model)==pre['frozen_numeric_sha256']
    tasks=read(ROOT/'data/tasks.json')['tasks'];bytask={t['task_id']:t for t in tasks}
    records={r['id']:r for r in read(ROOT/'data/train.json')['records']}
    order=read(ROOT/'data/order.json')['updates'];manifest=read(ROOT/'data/input_manifest.json')
    checkpoints=[];real_started=0;generations_started=0
    for arm in P['arms']:
        opt=optimizer(model);scale=scaler();restore(model,opt,scale,initial)
        assert not opt.state_dict()['state']
        assert state_sha(adapter_state(model))==pre['initial_adapter_sha256']
        event('arm_initialized',arm=arm,step=0,initial_adapter_sha256=pre['initial_adapter_sha256'],
              optimizer_state_entries=0,initial_state_file_sha256=pre['initial_record']['file_sha256'])
        cache={};reference={e['task_id']:e for e in manifest['arms'][arm]}
        before=rng_state()
        for task in tasks:
            e=prepare_task(proc,task,records,arm)
            assert e['metadata']=={k:v for k,v in reference[task['task_id']].items()
                                   if k not in ['task_id','image_id','kind']}
            cache[task['task_id']]=e
        assert equal_tree(before,rng_state())
        torch.cuda.reset_peak_memory_stats()
        for batch in order:
            step=batch['step'];limits() if step==1 or step%25==0 else None
            assert real_started<P['budget']['actual_update_starts_max']
            real_started+=1
            examples=[cache[t] for t in batch['tasks']]
            event('update_start',arm=arm,step=step,task_ids=batch['tasks'],
                  image_ids=[bytask[t]['image_id'] for t in batch['tasks']],
                  input_sha256=[e['metadata']['input_sha256'] for e in examples])
            started=time.perf_counter()
            outcome=update(model,opt,scale,examples,{'phase':'real','arm':arm,'step':step})
            torch.cuda.synchronize()
            assert outcome['optimizer_step']==step
            event('update_complete',arm=arm,step=step,task_ids=batch['tasks'],
                  seconds=time.perf_counter()-started,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,**outcome)
            if step in P['training']['checkpoints']:
                rec=checkpoint(ROOT/'results/runs'/arm/f'step_{step:04d}.pt',model,opt,scale,arm,step,
                               pre['initial_adapter_sha256'],pre['frozen_numeric_sha256'])
                checkpoints.append(rec)
                dump((ROOT/rec['path']).with_suffix('.receipt.json'),rec,new=True)
                event('checkpoint_saved',**rec)
            if step%25==0:
                print(json.dumps({'event':'training_progress','arm':arm,'step':step,'loss':outcome['loss'],
                                  'seconds':time.perf_counter()-started}),flush=True)
        assert frozen_value_sha(model)==pre['frozen_numeric_sha256']
        model.zero_grad(set_to_none=True)
        event('arm_training_complete',arm=arm,step=1200,adapter_sha256=state_sha(adapter_state(model)),
              frozen_numeric_sha256=pre['frozen_numeric_sha256'],any_grad=False)
        del opt,scale,cache;torch.cuda.empty_cache()
    assert len(checkpoints)==12
    selected=[r for r in checkpoints if r['step'] in P['evaluation']['stages']]
    for rec in selected:
        assert sha(ROOT/rec['path'])==rec['file_sha256']
    dump(ROOT/'results/evaluation.lock.json',{'state':'ALL_TRAINING_COMPLETE_STAGES_LOCKED',
        'binding_sha256':binding,'common_initial':pre['initial_record'],'checkpoints':selected,
        'optimizer_updates':3600,'real_generations_before_lock':0,'time':utc()},new=True)
    event('all_training_locked',checkpoints=6,updates_completed=3600,new_generations=0)
    model.gradient_checkpointing_disable();model.eval();model.zero_grad(set_to_none=True)
    labels=read(ROOT/'data/development_labels.json')['records']
    inputs=read(ROOT/'data/development_inputs.json')['records']
    assert all('boxes' not in r for r in inputs)
    devmeta={r['id']:r for r in manifest['development']}
    stages=[dict(pre['initial_record'],arm='BASE',step=0)]+sorted(selected,key=lambda r:(r['step'],r['arm']))
    for checkpoint_record in stages:
        limits();arm=checkpoint_record['arm'];step=checkpoint_record['step']
        path=ROOT/checkpoint_record['path'];assert sha(path)==checkpoint_record['file_sha256']
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['step']==step and state_sha(ck['adapter'])==checkpoint_record['adapter_sha256']
        load_adapter(model,ck['adapter']);del ck
        model.eval();model.zero_grad(set_to_none=True)
        folder=ROOT/'results/predictions'/f'step_{step:04d}'/arm;folder.mkdir(parents=True,exist_ok=False)
        for record in sorted(labels,key=lambda r:r['id']):
            limits()
            e=global_example(proc,record,True)
            assert e['metadata']==devmeta[record['id']]['loss']
            with torch.inference_mode():
                loss,values=span_losses(model,e)
            event('development_loss_complete',arm=arm,step=step,id=record['id'],primary_loss=values['primary'],
                  primary_tokens=e['spans'][0]['end']-e['spans'][0]['start'],
                  input_sha256=e['metadata']['input_sha256'],any_grad=any(p.grad is not None for p in model.parameters()))
            del loss,e
        for record in sorted(inputs,key=lambda r:r['id']):
            limits()
            assert generations_started<P['budget']['generation_calls_max']
            generations_started+=1
            e=global_example(proc,record,False);assert e['metadata']==devmeta[record['id']]['generation']
            inp={k:v.cuda() for k,v in e['inputs'].items()}
            prefix=inp['input_ids'].shape[1];stop=JsonOrTimeStop(proc.tokenizer,prefix)
            event('generation_start',arm=arm,step=step,id=record['id'],input_sha256=e['metadata']['input_sha256'],
                  checkpoint_sha256=checkpoint_record['file_sha256'])
            started=time.perf_counter()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                generated=model.generate(**inp,max_new_tokens=P['evaluation']['generation_max_tokens'],
                    do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
            torch.cuda.synchronize()
            ids=generated[0,prefix:].tolist()
            raw=proc.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            prediction={'id':record['id'],'filename':record['filename'],'arm':arm,'step':step,
                'image_sha256':record['sha256'],'input_sha256':e['metadata']['input_sha256'],
                'checkpoint_sha256':checkpoint_record['file_sha256'],'raw_output':raw,'token_ids':ids,
                'generated_tokens':len(ids),'seconds':time.perf_counter()-started,
                'json_stop':stop.json_complete,'wall_stop':stop.wall_hit,
                'cap_hit':len(ids)>=P['evaluation']['generation_max_tokens'],
                'parsed':decode_boxes(raw,record['width'],record['height']),
                'optimizer_updates_during_evaluation':0}
            output=folder/(record['id']+'.json');dump(output,prediction,new=True)
            event('generation_complete',arm=arm,step=step,id=record['id'],output_path=output.relative_to(ROOT).as_posix(),
                  output_sha256=sha(output),generated_tokens=len(ids))
            del inp,e,generated;torch.cuda.empty_cache()
        if step in [0,1200]:
            for task in sorted((t for t in tasks if t['kind']=='region'),key=lambda t:t['task_id']):
                limits();e=prepare_task(proc,task,records,'K0')
                with torch.inference_mode():
                    loss,values=span_losses(model,e)
                event('training_region_loss_complete',arm=arm,step=step,task_id=task['task_id'],
                    label=task['label'],primary_loss=values['primary'],input_sha256=e['metadata']['input_sha256'],
                    scope='Training teacher-forced label CE only; not independent accuracy',any_grad=False)
                del e,loss
        terminal={'arm':arm,'step':step,'adapter_sha256':state_sha(adapter_state(model)),
                  'frozen_numeric_sha256':frozen_value_sha(model),'any_grad':any(p.grad is not None for p in model.parameters()),'time':utc()}
        assert terminal['adapter_sha256']==checkpoint_record['adapter_sha256']
        assert terminal['frozen_numeric_sha256']==pre['frozen_numeric_sha256'] and not terminal['any_grad']
        dump(folder/'terminal.json',terminal,new=True)
        event('evaluation_stage_complete',arm=arm,step=step)
    rows=journal()
    assert sum(r['event']=='generation_complete' for r in rows)==322
    assert sum(r['event']=='development_loss_complete' for r in rows)==322
    assert sum(r['event']=='training_region_loss_complete' for r in rows)==196
    assert verify_binding(full=False)==binding
    event('computations_complete_pending_audit',optimizer_updates=3600,generations=322,development_loss_forwards=322,
          training_region_loss_forwards=196)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        failure={'state':'FAILED','pid':os.getpid(),'time':utc(),'error':repr(error),'traceback':traceback.format_exc()}
        dump(ROOT/'results'/('failure_'+str(os.getpid())+'.json'),failure,new=True)
        event('worker_failed',**failure);traceback.print_exc();sys.exit(1)
