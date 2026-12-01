import argparse,collections,math,os,time,traceback,signal
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,append,utc,seed,state_digest,torch_save
from model import Model,source_loss,real_loss,boxes,valid_grid
from runtime import Bank,environment,guard

def batches(ids,epoch,batch,phase,c):
    order=np.random.default_rng(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch).permutation(len(ids))
    return [ids[order[i:i+batch]] for i in range(0,len(ids)-batch+1,batch)]

def set_lr(opt,c,phase,step,nsteps):
    base=c['source_lr'] if phase=='source' else c['real_lr']
    factor=1. if c['scheduler']=='constant' else c['lr_floor']+(1-c['lr_floor'])*.5*(1+math.cos(math.pi*step/max(1,nsteps-1)))
    for g in opt.param_groups:g['lr']=base*factor

def snapshot(p,m,opt,c,counts,phase,epoch,batch):
    torch_save(p,dict(model=m.state_dict(),optimizer=opt.state_dict() if opt else None,config=c,counts=dict(counts),
        phase=phase,epoch=epoch,batch=batch,python_rng=__import__('random').getstate(),numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else [],
        automatic_resume=False))

def intersection_over_union(p,g):
    inter=(torch.minimum(p[:,2:],g[:,2:])-torch.maximum(p[:,:2],g[:,:2])).clamp_min(0).prod(-1)
    a=(p[:,2:]-p[:,:2]).clamp_min(0).prod(-1);b=(g[:,2:]-g[:,:2]).clamp_min(0).prod(-1)
    return inter/(a+b-inter).clamp_min(1e-7)

@torch.inference_mode()
def evaluate(m,bank,ids,c,synthetic=False):
    m.eval();parts=collections.Counter();n=0;correct=0;bce=0.;pos=0;ious=0.;hits=0;neg=0;negbox=0
    valid=valid_grid(bank.device)
    for start in range(0,len(ids),16):
        ii=ids[start:start+16];f,t=bank.batch(ii,'source' if synthetic else 'real');o=m(f);y=t['labels'];k=len(ii)
        bce+=float(torch.nn.functional.binary_cross_entropy_with_logits(o['class_score'],y.float(),reduction='sum'))
        correct+=int(((o['class_score']>=0)==y.bool()).sum());n+=k
        if synthetic:
            loss,p=source_loss(o,t,c)
            for key,v in p.items():parts[key]+=float(v)*k
            scores=o['objectness'].sigmoid().flatten(1).masked_fill(~valid[None],-1)
            sc,ix=scores.max(1);bb=boxes(o['boxes'],c).reshape(k,196,4)[torch.arange(k,device=bank.device),ix].clamp(0,1)
            nondeg=(bb[:,2]>bb[:,0])&(bb[:,3]>bb[:,1]);exists=(sc>=c['threshold'])&nondeg;positive=y.bool()
            iou=intersection_over_union(bb,t['boxes']);iou=torch.where(exists,iou,torch.zeros_like(iou))
            pos+=int(positive.sum());ious+=float(iou[positive].sum());hits+=int(((iou>=.5)&positive).sum())
            neg+=int((~positive).sum());negbox+=int((exists&~positive).sum())
    classifier_trained=(c['source_class_weight']>0 and c['source_epochs']>0) or (c['real_class_weight']>0 and c['real_epochs']>0 and c['stage']=='adapt')
    result=dict(images=n,classifier_trained=classifier_trained,classification_bce=bce/n if classifier_trained else None,
                classification_correct=correct if classifier_trained else None,classification_accuracy=correct/n if classifier_trained else None)
    if synthetic:result.update(loss_parts={k:v/n for k,v in parts.items()},synthetic_positive_images=pos,
        synthetic_positive_mean_iou=ious/max(1,pos),synthetic_positive_recall_iou05=hits/max(1,pos),
        synthetic_negative_images=neg,synthetic_negative_box_rate=negbox/max(1,neg))
    return result

def train(job,out,deadline,cache_device='auto',max_job_seconds=3600,fixture_bank=None):
    out=Path(out);out.mkdir(exist_ok=False);write(out/'job.json',job)
    c=job['config'];counts=collections.Counter();started=time.time();j=out/'journal.jsonl';opt=None;phase='initial';epoch=0;bi=-1
    write(out/'worker_start.json',dict(pid=os.getpid(),utc=utc(),deadline=deadline))
    fixture=fixture_bank is not None
    env=environment() if not fixture else {'device':'CPU synthetic fixture','new_encoder_forwards':0}
    torch.set_num_threads(2 if fixture else 4);dev=torch.device('cpu' if fixture else 'cuda:0');seed(job['seed'])
    m=Model(c,job['seed']).to(dev);initial=state_digest(m)
    write(out/'initialization.json',dict(initial_state_sha256=initial,seed=job['seed'],head_seed=job['seed']+1,
        psam_seed=job['seed']+101,model_parameters=sum(p.numel() for p in m.parameters()),
        trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),environment=env,
        old_task_checkpoints_loaded=False,official_encoder_frozen=True,new_encoder_forwards=0,fixture_only=fixture))
    bank=fixture_bank if fixture else Bank(dev,cache_device);st=bank.ids('synthetic','train');sv=bank.ids('synthetic','validation')
    rt=bank.ids('real','train');rv=bank.ids('real','validation');assert (len(st),len(rt),len(rv))==(1536,415,93)
    history=[];stop={'requested':False}
    def halt(signum,frame):stop['requested']=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    append(j,dict(event='run_start',pid=os.getpid(),counts=dict(counts)))
    try:
        for phase_name in ['source','adapt']:
            epochs=c['source_epochs'] if phase_name=='source' else c['real_epochs']
            if not epochs:continue
            phase=phase_name
            batch=c['source_batch'] if phase=='source' else c['real_batch'];ids=st if phase=='source' else rt
            opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=c['source_lr'] if phase=='source' else c['real_lr'],weight_decay=c['weight_decay'])
            nsteps=(len(ids)//batch)*epochs
            for epoch in range(1,epochs+1):
                seed(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch)
                totals={};total_loss=torch.zeros((),device=dev);plan=batches(ids,epoch,batch,phase,c)
                if fixture:plan=plan[:2]
                for bi,ii in enumerate(plan):
                    if stop['requested']:raise InterruptedError('Explicit signal; no automatic replay')
                    guard(out,deadline,started,max_job_seconds);m.train();opt.zero_grad(set_to_none=True)
                    set_lr(opt,c,phase,(epoch-1)*len(plan)+bi,nsteps)
                    counts['attempts_started']+=1;append(j,dict(event='batch_started',phase=phase,epoch=epoch,batch=bi+1,counts=dict(counts)))
                    if phase=='source':
                        f,t=bank.batch(ii,'source');loss,p=source_loss(m(f),t,c);counts['synthetic_head_images']+=len(ii)
                    elif c['stage']=='source_continue':
                        rng=np.random.default_rng(c['sampling_seed']+epoch*1000+bi);replay=rng.choice(st,c['replay_batch'],replace=False)
                        f,t=bank.batch(replay,'source');loss,p=source_loss(m(f),t,c);counts['synthetic_head_images']+=len(replay)
                    else:
                        f,t=bank.batch(ii,'real');loss,p=real_loss(m(f),t,c);counts['real_head_images']+=len(ii)
                        if c['replay_weight']>0:
                            rng=np.random.default_rng(c['sampling_seed']+epoch*1000+bi);replay=rng.choice(st,c['replay_batch'],replace=False)
                            sf,tt=bank.batch(replay,'source');sl,sp=source_loss(m(sf),tt,c);loss=loss+c['replay_weight']*sl;p.update(sp)
                            counts['synthetic_head_images']+=len(replay)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; failed batch is not replayed')
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),c['gradient_clip'],error_if_nonfinite=True);opt.step()
                    counts['optimizer_updates']+=1;counts[phase+'_updates']+=1;counts['attempts_completed']+=1
                    total_loss+=loss.detach()
                    for key,value in p.items():totals[key]=totals.get(key,torch.zeros((),device=dev))+value.detach()
                    append(j,dict(event='update_completed',phase=phase,epoch=epoch,batch=bi+1,counts=dict(counts)))
                val_ids=sv if phase=='source' else rv
                if fixture:val_ids=val_ids[:4]
                vr=evaluate(m,bank,val_ids,c,phase=='source');counts['validation_head_images']+=vr['images']
                syn=None
                if phase=='adapt' and (epoch%5==0 or epoch==epochs):syn=evaluate(m,bank,sv[:4] if fixture else sv,c,True);counts['synthetic_diagnostic_head_images']+=syn['images']
                h=dict(phase=phase,epoch=epoch,learning_rate=opt.param_groups[0]['lr'],training_loss=float(total_loss)/len(plan),
                       loss_parts={k:float(v)/len(plan) for k,v in totals.items()},validation=vr,synthetic_diagnostic=syn,counts=dict(counts))
                history.append(h);write(out/'history.json',history);append(j,dict(event='epoch_completed',**h))
                if epoch==1 or epoch%5==0 or epoch==epochs:snapshot(out/'latest.pt',m,opt,c,counts,phase,epoch,bi+1)
                if epoch%5==0 or epoch==1 or epoch==epochs:print(f"{job['job']} {phase} {epoch}/{epochs} loss={h['training_loss']:.5f} updates={counts['optimizer_updates']}",flush=True)
            snapshot(out/(phase+'_final.pt'),m,None,c,counts,phase,epoch,bi+1)
        snapshot(out/'final.pt',m,None,c,counts,phase,epoch,bi+1)
        final=state_digest(m);assert final!=initial
        write(out/'training_receipt.json',dict(status='PASS',utc=utc(),counts=dict(counts),initial_state_sha256=initial,final_state_sha256=final,
             peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if not fixture else 0,seconds=time.time()-started,real_boxes_used=False,fixture_only=fixture,
             old_task_checkpoints_loaded=False,amp_skips=0,checkpoint_policy='fixed phase-final; no F1/IoU/visual selection'))
        append(j,dict(event='worker_training_exit',exit_code=0,counts=dict(counts)))
        from inference import infer
        infer(m,bank,out/'final',c)
        if c['source_epochs']>0 and c['real_epochs']>0:
            cp=torch.load(out/'source_final.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['model'],strict=True)
            infer(m,bank,out/'source',c)
        write(out/'completion_receipt.json',dict(status='PASS',utc=utc(),counts=dict(counts),formal_training_complete=True,
             source_epochs=c['source_epochs'],adapt_epochs=c['real_epochs'],new_encoder_forwards=0,real_localization_metrics_computed=False,fixture_only=fixture))
        append(j,dict(event='worker_exit',exit_code=0,counts=dict(counts)))
    except BaseException as e:
        status='BUDGET_EXIT' if isinstance(e,TimeoutError) else 'INTERRUPTED' if isinstance(e,InterruptedError) else 'FAILED'
        try:snapshot(out/'partial.pt',m,opt,c,counts,phase,epoch,bi+1)
        except Exception:pass
        write(out/'failure.json',dict(status=status,utc=utc(),counts=dict(counts),phase=phase,epoch=epoch,batch=bi+1,
             traceback=traceback.format_exc(),automatic_retry=False,automatic_resume=False))
        append(j,dict(event='worker_exit',exit_code=3 if status!='FAILED' else 1,counts=dict(counts),status=status));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--cache-device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--max-job-seconds',type=float,default=3600)
    a=p.parse_args();train(read(a.job),a.out,a.deadline,a.cache_device,a.max_job_seconds)
