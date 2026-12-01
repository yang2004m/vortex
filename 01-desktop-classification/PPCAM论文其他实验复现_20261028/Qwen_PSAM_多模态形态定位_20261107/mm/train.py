"""Serial job worker. Explicit safe-boundary pause/resume; never retry a failed job."""
import argparse,collections,math,os,random,signal,time,traceback
from pathlib import Path
import numpy as np,torch
from .common import ROOT,read,write,append,utc,seed,state_sha,save_torch,sha,canonical
from .model import MorphologyModel,source_loss,real_loss
from .data import Bank,prototype_bank
from .evaluate import autocast,evaluate

PAUSED=75
def batch_plan(ids,c,phase,epoch):
    size=c['source_batch'] if phase==0 else c['real_batch'];offset=10000 if phase==0 else 20000
    order=np.random.default_rng(c['sampling_seed']+offset+epoch).permutation(len(ids))
    return [ids[order[i:i+size]] for i in range(0,len(ids)-size+1,size)]
def set_lr(opt,c,phase,step,steps):
    base=c['source_lr'] if phase==0 else c['real_lr'];factor=c['lr_floor']+(1-c['lr_floor'])*.5*(1+math.cos(math.pi*step/max(1,steps-1)))
    for g in opt.param_groups:g['lr']=base*factor
def rng_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
def restore_rng(r,device):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in r['cuda']])

def train_job(job,run,assets=None,resume=False,cache_device='auto',fixture=None,stop_after=None):
    run=Path(run);run.mkdir(exist_ok=True);out=run/'jobs'/job['id'];c=job['config'];dev=torch.device('cpu' if fixture is not None else 'cuda:0')
    if fixture is None:
        assert torch.cuda.is_available(),'Formal training requires CUDA; CPU fallback is not allowed.'
        assert c['precision']=='bf16' and torch.cuda.is_bf16_supported(),'BF16 unsupported; select a supported GPU.'
    torch.set_num_threads(2 if fixture else 4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if resume:
        assert out.exists() and (out/'pause_receipt.json').exists() and not (out/'failure.json').exists()
        assert read(out/'job.json')==job
    else:out.mkdir(parents=True,exist_ok=False);write(out/'job.json',job)
    seed(job['seed']);bank=fixture if fixture is not None else Bank(assets,dev,cache_device)
    protos,groups=(fixture.prototypes,fixture.groups) if fixture else prototype_bank(c['bank'])
    model=MorphologyModel(c,torch.as_tensor(protos),groups,job['seed']).to(dev)
    initial=state_sha(model);counts=collections.Counter();cursor=dict(phase=0,epoch=1,batch=0);opt=None;opt_phase=None;history=[];cp=None
    expected=sum(len(batch_plan(bank.ids('synthetic' if ph==0 else 'real','train'),c,ph,1))*c['source_epochs' if ph==0 else 'real_epochs'] for ph in [0,1])
    if resume:
        receipt=read(out/'checkpoint_receipt.json');assert receipt['sha256']==sha(out/'latest.pt')
        cp=torch.load(out/'latest.pt',map_location=dev,weights_only=False);assert cp['job_hash']==canonical(job) and cp['input_binding']==read(run/'inputs.json')
        model.load_state_dict(cp['model'],strict=True);counts.update(cp['counts']);cursor=cp['cursor'];initial=cp['initial_sha256'];history=cp['history'];restore_rng(cp['rng'],dev)
    else:
        write(out/'initialization.json',dict(utc=utc(),fixture_only=fixture is not None,initial_sha256=initial,seed=job['seed'],
            old_task_checkpoint_loaded=False,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            trainable_parameter_names=[n for n,p in model.named_parameters() if p.requires_grad],expected_formal_updates=expected,precision=c['precision'],
            architecture='Original B11 operators plus independent multimodal extension; no language model generation',new_visual_encoder_forwards=0))
    write(out/'worker_start.json',dict(pid=os.getpid(),utc=utc(),resume=resume))
    journal=out/'journal.jsonl';stop={'requested':False};old_handlers={}
    def handle(sig,frame):stop['requested']=True
    if __import__('threading').current_thread() is __import__('threading').main_thread():
        for sig in [signal.SIGINT,signal.SIGTERM]:old_handlers[sig]=signal.signal(sig,handle)
    def checkpoint():
        save_torch(out/'latest.pt',dict(schema='safe_boundary_v1',job_hash=canonical(job),input_binding=read(run/'inputs.json'),model=model.state_dict(),
            optimizer=opt.state_dict() if opt else None,optimizer_phase=opt_phase,cursor=dict(cursor),counts=dict(counts),rng=rng_state(dev),history=history,initial_sha256=initial))
        write(out/'checkpoint_receipt.json',dict(utc=utc(),sha256=sha(out/'latest.pt'),cursor=cursor,counts=dict(counts),safe_boundary=True))
    def phase_snapshot(name):
        path=out/f'{name}.pt';assert not path.exists(),f'Fixed snapshot already exists: {path}'
        save_torch(path,dict(model=model.state_dict(),job=job,counts=dict(counts),input_binding=read(run/'inputs.json'),fixture_only=fixture is not None))
        write(out/f'{name}_receipt.json',dict(utc=utc(),sha256=sha(path),counts=dict(counts),selection='fixed phase-final; no F1 selection'))
    def request_pause():return stop['requested'] or (run/'PAUSE_REQUEST.json').exists() or stop_after is not None and counts['optimizer_updates']>=stop_after
    def pause():
        checkpoint();write(out/'pause_receipt.json',dict(status='PAUSED',utc=utc(),cursor=cursor,counts=dict(counts),checkpoint_sha256=sha(out/'latest.pt'),exit_code=PAUSED))
        append(journal,dict(event='paused_at_safe_boundary',cursor=cursor,counts=dict(counts)));return PAUSED
    started=time.monotonic();append(journal,dict(event='worker_start' if not resume else 'explicit_resume',cursor=cursor,counts=dict(counts)))
    try:
        while cursor['phase']<2:
            phase=cursor['phase'];epochs=c['source_epochs'] if phase==0 else c['real_epochs'];phase_name='source' if phase==0 else 'adapt'
            if cursor['epoch']>epochs:
                phase_snapshot('source_final' if phase==0 else 'final');cursor=dict(phase=phase+1,epoch=1,batch=0);checkpoint();continue
            if opt_phase!=phase:
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c['source_lr'] if phase==0 else c['real_lr'],weight_decay=c['weight_decay']);opt_phase=phase
                if cp and cp['optimizer_phase']==phase:opt.load_state_dict(cp['optimizer'])
                cp=None
            ids=bank.ids('synthetic' if phase==0 else 'real','train');plan=batch_plan(ids,c,phase,cursor['epoch']);assert plan
            if cursor['batch']==0:seed(c['sampling_seed']+(10000 if phase==0 else 20000)+cursor['epoch'])
            for bi in range(cursor['batch'],len(plan)):
                if request_pause():return pause()
                if not fixture and bi%25==0:
                    import shutil
                    if shutil.disk_usage(out).free<5*1024**3:stop['requested']=True;return pause()
                model.train();opt.zero_grad(set_to_none=True);set_lr(opt,c,phase,(cursor['epoch']-1)*len(plan)+bi,epochs*len(plan))
                counts['attempts_started']+=1;append(journal,dict(event='batch_started',phase=phase_name,epoch=cursor['epoch'],batch=bi+1,counts=dict(counts)))
                ii=plan[bi]
                with autocast(dev,c['precision']):
                    if phase==0:
                        f,t=bank.batch(ii,'source');counts['source_head_started']+=len(ii);o=model(f);counts['source_head_completed']+=len(ii);loss,parts=source_loss(o,t,c)
                    else:
                        f,t=bank.batch(ii,'real');assert set(t)=={'labels'}
                        counts['real_head_started']+=len(ii);o=model(f);counts['real_head_completed']+=len(ii);loss,parts=real_loss(o,t,c)
                        rng=np.random.default_rng(c['sampling_seed']+cursor['epoch']*1000+bi)
                        rr=rng.choice(bank.ids('synthetic','train'),c['replay_batch'],replace=False);sf,st=bank.batch(rr,'source')
                        counts['replay_head_started']+=len(rr);so=model(sf);counts['replay_head_completed']+=len(rr);sl,sp=source_loss(so,st,c)
                        loss=loss+c['replay_weight']*sl;parts={**parts,**{f'replay_{k}':v for k,v in sp.items()}}
                assert torch.isfinite(loss),'Nonfinite loss; no automatic retry.'
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),c['gradient_clip'],error_if_nonfinite=True);opt.step()
                counts['optimizer_updates']+=1;counts['attempts_completed']+=1;counts[phase_name+'_updates']+=1;cursor['batch']=bi+1
                live=dict(status='RUNNING',job=job['id'],phase=phase_name,epoch=cursor['epoch'],epochs=epochs,batch=bi+1,batches=len(plan),
                    optimizer_updates=counts['optimizer_updates'],expected_updates=expected,loss=float(loss.detach()),gradient_norm=float(grad),learning_rate=opt.param_groups[0]['lr'],
                    beta=float(o.get('beta',torch.tensor(0.))),counts=dict(counts),utc=utc())
                write(run/'live.json',live);append(journal,dict(event='update_completed',**live))
                if bi==0 or bi+1==len(plan) or (bi+1)%25==0:print(f"{job['id']} {phase_name} epoch {cursor['epoch']}/{epochs} batch {bi+1}/{len(plan)} updates {counts['optimizer_updates']}/{expected} loss={live['loss']:.5f} beta={live['beta']:.4f}",flush=True)
                if request_pause():return pause()
            # batch==len(plan) is a valid saved cursor: validation has not yet run.
            val=evaluate(model,bank,bank.ids('synthetic' if phase==0 else 'real','validation'),c,counts)
            h=dict(phase=phase_name,epoch=cursor['epoch'],validation=val,optimizer_updates=counts['optimizer_updates'])
            history.append(h);write(out/'history.json',history);append(journal,dict(event='epoch_completed',**h))
            cursor['epoch']+=1;cursor['batch']=0;checkpoint()
        assert counts['optimizer_updates']==expected==counts['attempts_started']==counts['attempts_completed']
        assert all(counts[k]==counts[k.replace('_started','_completed')] for k in counts if k.endswith('_started') and k!='attempts_started')
        final=state_sha(model);assert final!=initial
        result=dict(status='PASS',utc=utc(),fixture_only=fixture is not None,counts=dict(counts),expected_updates=expected,initial_sha256=initial,final_sha256=final,
            seconds=time.monotonic()-started,amp='BF16 autocast / FP32 parameters / no scaler' if dev.type=='cuda' else 'CPU FP32 fixture',amp_skips=0,
            real_boxes_or_masks_used=False,text_encoder_optimizer_updates=0,vision_encoder_optimizer_updates=0,new_visual_encoder_forwards=0)
        write(out/'training_receipt.json',result);append(journal,dict(event='worker_exit',exit_code=0,counts=dict(counts)));return 0
    except BaseException:
        error=traceback.format_exc()
        try:save_torch(out/'partial_failed.pt',dict(model=model.state_dict(),counts=dict(counts),cursor=cursor,resumable=False))
        except Exception:pass
        write(out/'failure.json',dict(status='FAILED',utc=utc(),counts=dict(counts),cursor=cursor,traceback=error,automatic_retry=False,automatic_resume=False))
        append(journal,dict(event='worker_exit',exit_code=1,counts=dict(counts)));raise
    finally:
        for sig,handler in old_handlers.items():signal.signal(sig,handler)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--run',required=True);p.add_argument('--assets-root');p.add_argument('--resume',action='store_true');p.add_argument('--cache-device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    raise SystemExit(train_job(read(a.job),a.run,a.assets_root,a.resume,a.cache_device))
