import argparse,collections,math,time,os,signal,traceback,shutil
from pathlib import Path
import numpy as np,torch
from PIL import Image
from protocol import ROOT,BASE,read,write,append,utc,seed,digest,active
from online import Online,source_micro_loss
from model import Model,real_loss,boxes,valid_grid

def checkpoint(path,net,bank,opt,c,counts,phase,epoch):
    temp=Path(path).with_suffix('.tmp')
    torch.save(dict(task=net.state_dict(),encoder_delta=bank.state(),encoder_parameter_names=bank.allowed,
        official_encoder_reference=str(BASE/'assets/official_encoder.json'),config=c,counts=dict(counts),phase=phase,epoch=epoch,
        optimizer=opt.state_dict() if opt is not None else None,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(),python_rng=__import__('random').getstate(),automatic_resume=False),temp)
    os.replace(temp,path)

def head(net,bank,ids,training):
    f=bank.encode(ids,training);bank.counts['head_images_started']+=len(ids);o=net(f)
    bank.counts['head_images_completed']+=len(ids);return o

def update(net,bank,opt,ids,kind,replay=None):
    c=bank.c['task'];micro=bank.c['micro_batch'];opt.zero_grad(set_to_none=True);net.train();total=0.
    def source(ii,weight):
        nonlocal total
        positives=int(bank.target(ii,'source')['positive'].sum())
        for start in range(0,len(ii),micro):
            sub=ii[start:start+micro];t=bank.target(sub,'source');o=head(net,bank,sub,True)
            loss,_=source_micro_loss(o,t,c,positives,len(ii));loss=loss*weight
            assert torch.isfinite(loss),'Nonfinite source objective';loss.backward();total+=float(loss.detach())
    if kind=='source':source(ids,1.)
    else:
        for start in range(0,len(ids),micro):
            sub=ids[start:start+micro];o=head(net,bank,sub,True);loss,_=real_loss(o,bank.target(sub,'real'),c)
            loss=loss*(len(sub)/len(ids));assert torch.isfinite(loss),'Nonfinite real objective';loss.backward();total+=float(loss.detach())
        if replay is not None:source(replay,c['replay_weight'])
    allparams=[p for g in opt.param_groups for p in g['params']]
    torch.nn.utils.clip_grad_norm_(allparams,c['gradient_clip'],error_if_nonfinite=True)
    encoder_grad=int(any(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in bank.vision.parameters()))
    opt.step();return total,encoder_grad

def decode(o,c,device):
    valid=valid_grid(device);scores=o['objectness'].sigmoid()[:,0].flatten(1).masked_fill(~valid[None],-1)
    bb=boxes(o['boxes'],c).reshape(len(scores),196,4).clamp(0,1);pred=[]
    for sc,b in zip(scores,bb):
        order=torch.argsort(sc,descending=True,stable=True);selected=[]
        for ix in order.tolist():
            if float(sc[ix])<c['threshold']:break
            q=b[ix]
            if bool((q[2]>q[0])&(q[3]>q[1])):selected=[dict(xyxy=(q*440).tolist(),score=float(sc[ix]),grid_index=ix)];break
        pred.append(selected)
    return pred,bb

@torch.no_grad()
def evaluate(net,bank,ids,synthetic=False):
    net.eval();n=correct=positive=negative=hits=fp=predicted_boxes=0;ce=iou_sum=0.
    for start in range(0,len(ids),bank.c['micro_batch']):
        ii=ids[start:start+bank.c['micro_batch']];o=head(net,bank,ii,False);t=bank.target(ii,'source' if synthetic else 'real');y=t['labels']
        correct+=int(((o['class_score']>=0)==y.bool()).sum());n+=len(ii)
        ce+=float(torch.nn.functional.binary_cross_entropy_with_logits(o['class_score'],y.float(),reduction='sum'))
        if synthetic:
            pred,_=decode(o,bank.c['task'],bank.device)
            for j,p in enumerate(pred):
                predicted_boxes+=bool(p)
                if not bool(y[j]):negative+=1;fp+=bool(p);continue
                positive+=1
                if not p:continue
                b=torch.tensor(p[0]['xyxy'],device=bank.device)/440;g=t['boxes'][j]
                inter=(torch.minimum(b[2:],g[2:])-torch.maximum(b[:2],g[:2])).clamp_min(0).prod()
                union=(b[2:]-b[:2]).prod()+(g[2:]-g[:2]).prod()-inter
                iou=float(inter/union.clamp_min(1e-7));iou_sum+=iou;hits+=iou>=.5
    result=dict(images=n,classification_accuracy=correct/n,classification_correct=correct,classification_bce=ce/n)
    if synthetic:result.update(positive=positive,negative=negative,mean_positive_iou=iou_sum/max(1,positive),positive_hits_iou05=hits,negative_false_boxes=fp,
        predicted_boxes=predicted_boxes,localization_f1_iou05=2*hits/max(1,positive+predicted_boxes),decoder='fixed first-valid at threshold0.3')
    return result

@torch.no_grad()
def infer(net,bank,out):
    out=Path(out);out.mkdir(exist_ok=False);(out/'raw').mkdir();(out/'heat').mkdir();net.eval();result=[]
    rows=[r for r in bank.rows if r['domain']=='target' or r['domain']=='real' and r['split']=='test_unboxed']
    counts_before=dict(bank.counts);valid=valid_grid(bank.device).reshape(14,14).cpu().numpy()
    for start in range(0,len(rows),bank.c['micro_batch']):
        rr=rows[start:start+bank.c['micro_batch']];o=head(net,bank,[r['index'] for r in rr],False);pred,bb=decode(o,bank.c['task'],bank.device)
        for j,r in enumerate(rr):
            key=r['domain']+'_'+r['id'];obj=o['objectness'][j,0].sigmoid().cpu().numpy();p=o['P'][j].cpu().numpy();logit=float(o['class_score'][j])
            np.savez_compressed(out/'raw'/(key+'.npz'),objectness=obj,P=p,boxes_normalized_xyxy=bb[j].cpu().numpy(),classification_logit=logit)
            import cv2
            heat=np.asarray(Image.fromarray(np.uint8(np.clip(obj*valid,0,1)*255)).resize((440,440),Image.Resampling.BILINEAR))
            rgb=cv2.cvtColor(cv2.applyColorMap(heat,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
            with Image.open(BASE/r['image']) as im:original=np.asarray(im.convert('RGB'))
            Image.fromarray(np.uint8(.55*original+.45*rgb)).save(out/'heat'/(key+'.jpg'),quality=90)
            result.append(dict(key=key,id=r['id'],domain=r['domain'],image=r['image'],image_sha256=r['image_sha256'],predictions=pred[j],
                classification_logit=logit,heat='heat/'+key+'.jpg',frame_name_training_overlap=r.get('frame_name_training_overlap',False)))
    write(out/'predictions.json',result);write(out/'inference_receipt.json',dict(status='PASS',images=len(rows),new_encoder_images=len(rows),
        new_task_images=len(rows),optimizer_updates=0,real_localization_metrics_computed=False,counts_before=counts_before,counts_after=dict(bank.counts)))

def train(c,out,run):
    out=Path(out);out.mkdir(exist_ok=False);run=Path(run);counts=collections.Counter();seed(c['seed']);torch.set_num_threads(4)
    net=Model(c['task'],c['seed']).cuda();bank=Online(c,counts);frozen_before=bank.fingerprint(True);initial_task=digest(net.named_parameters())
    write(out/'job.json',c);write(out/'initialization.json',dict(seed=c['seed'],official_encoder_frozen_outside_allowlist=True,
        old_task_checkpoints_loaded=False,encoder_allowlist=bank.allowed,trainable_encoder_parameters=sum(p.numel() for n,p in bank.vision.named_parameters() if n in set(bank.allowed)),
        frozen_encoder_sha256=frozen_before,initial_task_sha256=initial_task))
    journal=out/'journal.jsonl';stop={'requested':False};opt=None;phase='initial';epoch=0;started=time.time()
    def halt(*_):stop['requested']=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    try:
        st=bank.ids('synthetic','train');rt=bank.ids('real','train');sv=bank.ids('synthetic','validation');rv=bank.ids('real','validation')
        assert (len(st),len(rt),len(sv),len(rv))==(1536,415,384,93)
        append(journal,dict(event='run_start',pid=os.getpid(),counts=dict(counts)))
        for phase in ('source','adapt'):
            ids=st if phase=='source' else rt;batch=16 if phase=='source' else 8;epochs=c['source_epochs'] if phase=='source' else c['real_epochs']
            groups=[dict(params=[p for p in net.parameters() if p.requires_grad],name='task',initial_lr=c['task']['source_lr' if phase=='source' else 'real_lr'])]+bank.groups()
            opt=torch.optim.AdamW(groups,lr=1e-4,weight_decay=c['task']['weight_decay']);steps=epochs*(len(ids)//batch)
            phase_before=bank.fingerprint(False)
            for epoch in range(1,epochs+1):
                bank.phase(phase,epoch);seed(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch)
                order=np.random.default_rng(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch).permutation(len(ids))
                plan=[ids[order[i:i+batch]] for i in range(0,len(ids)-batch+1,batch)];epoch_loss=0.
                for bi,ii in enumerate(plan):
                    if stop['requested']:raise InterruptedError('Explicit signal; stopped at batch boundary; no automatic resume')
                    if shutil.disk_usage(out).free<8*1024**3:raise RuntimeError('Free disk below8GiB; preserved state, no retry')
                    counts['attempts_started']+=1;append(journal,dict(event='batch_started',phase=phase,epoch=epoch,batch=bi+1,counts=dict(counts)))
                    step=(epoch-1)*len(plan)+bi;factor=.1+.9*.5*(1+math.cos(math.pi*step/max(1,steps-1)))
                    for g in opt.param_groups:g['lr']=g['initial_lr']*factor
                    replay=None if phase=='source' else np.random.default_rng(c['sampling_seed']+epoch*1000+bi).choice(st,8,replace=False)
                    loss,ng=update(net,bank,opt,ii,'source' if phase=='source' else 'real',replay)
                    if bank.train_vision:assert ng>0,'Selected encoder parameters received no nonzero gradients';counts['vision_gradient_updates']+=1
                    else:assert ng==0,'Frozen encoder received gradients'
                    counts['optimizer_updates']+=1;counts[phase+'_updates']+=1;counts['attempts_completed']+=1;epoch_loss+=loss
                    event=dict(job=c['job'],phase=phase,epoch=epoch,epochs=epochs,batch=bi+1,batches=len(plan),loss=loss,
                        vision_active=bank.train_vision,counts=dict(counts),seconds=time.time()-started)
                    append(journal,dict(event='update_completed',**event));write(run/'live.json',dict(status='RUNNING',utc=utc(),**event))
                    if bi==0 or (bi+1)%10==0:print(f"{c['job']} {phase} {epoch}/{epochs} batch {bi+1}/{len(plan)} updates={counts['optimizer_updates']}/7020 loss={loss:.5f} vision={bank.train_vision}",flush=True)
                vr=evaluate(net,bank,sv if phase=='source' else rv,phase=='source')
                syn=evaluate(net,bank,sv,True) if phase=='adapt' and epoch%5==0 else None
                append(journal,dict(event='epoch_completed',phase=phase,epoch=epoch,loss=epoch_loss/len(plan),validation=vr,synthetic_validation=syn,counts=dict(counts)))
                write(out/'history'/f'{phase}_{epoch:03d}.json',dict(phase=phase,epoch=epoch,training_loss=epoch_loss/len(plan),validation=vr,synthetic_validation=syn,counts=dict(counts)))
                if epoch%5==0:checkpoint(run/'active_checkpoint.pt',net,bank,opt,c,counts,phase,epoch)
            phase_after=bank.fingerprint(False);expected=any(active(c,phase,e) for e in range(1,epochs+1))
            assert (phase_after!=phase_before)==expected,'Encoder phase update/freeze mismatch'
            assert bank.fingerprint(True)==frozen_before,'Frozen visual parameters changed'
            write(out/(phase+'_encoder_audit.json'),dict(status='PASS',expected_encoder_change=expected,before=phase_before,after=phase_after,frozen_sha256=frozen_before))
            checkpoint(out/('source_final.pt' if phase=='source' else 'final.pt'),net,bank,None,c,counts,phase,epoch)
        assert counts['optimizer_updates']==counts['attempts_completed']==counts['attempts_started']==7020
        assert digest(net.named_parameters())!=initial_task
        results=dict(synthetic_train=evaluate(net,bank,st,True),synthetic_validation=evaluate(net,bank,sv,True),
            synthetic_test=evaluate(net,bank,bank.ids('synthetic','test'),True),real_validation=evaluate(net,bank,rv))
        write(out/'metrics.json',results);infer(net,bank,out/'final')
        # Explicit source-final model comparison, preserving each stage's own encoder.
        cp=torch.load(out/'source_final.pt',map_location='cpu',weights_only=False);net.load_state_dict(cp['task'],strict=True)
        params=dict(bank.vision.named_parameters())
        with torch.no_grad():
            for name,value in cp['encoder_delta'].items():params[name].copy_(value.to(bank.device))
        del cp;infer(net,bank,out/'source')
        assert counts['encoder_images_started']==counts['encoder_images_completed'] and counts['head_images_started']==counts['head_images_completed']
        write(out/'completion_receipt.json',dict(status='PASS',utc=utc(),counts=dict(counts),seconds=time.time()-started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),real_boxes_used=False,old_task_checkpoints_loaded=False,automatic_retry=False,
            source_final='source_final.pt',final='final.pt',metrics='metrics.json',fixed_final_selection=True))
        append(journal,dict(event='worker_exit',exit_code=0,counts=dict(counts)))
    except BaseException:
        write(out/'failure.json',dict(utc=utc(),phase=phase,epoch=epoch,traceback=traceback.format_exc(),counts=dict(counts),automatic_retry=False))
        try:checkpoint(out/'partial.pt',net,bank,opt,c,counts,phase,epoch)
        except BaseException:write(out/'partial_checkpoint_failure.json',dict(traceback=traceback.format_exc()))
        append(journal,dict(event='worker_exit',exit_code=1,counts=dict(counts)));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--out',required=True);p.add_argument('--run',required=True);a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    train(read(a.job),a.out,a.run)
