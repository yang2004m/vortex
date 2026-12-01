"""Fresh, bounded three-method experiment. Real box annotations never enter loss."""
import argparse, collections, gc, hashlib, math, os, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,read,write,append,sha,verify,utc,budget,state_digest
from runtime import seed,cuda,memory

class Features:
    def __init__(self):
        self.expected=read(ROOT/'data/input_binding.json');self.cache=collections.OrderedDict();self.checked=set()
    def __call__(self,rows,device):
        arrays=[]
        for r in rows:
            p=r['feature']
            if p not in self.checked:
                assert p in self.expected and sha(p)==self.expected[p],'Changed feature: '+p
                self.checked.add(p)
            if p not in self.cache:
                a=np.load(p,allow_pickle=False)
                assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
                self.cache[p]=a
                if len(self.cache)>128:self.cache.popitem(last=False)
            arrays.append(self.cache[p])
        return torch.from_numpy(np.stack(arrays)).to(device=device,dtype=torch.float32)

def schedule(rows,epoch,batch,phase):
    c=read(ROOT/'config.json');offset=10000 if phase=='source' else 20000
    order=np.random.default_rng(c['sampling_seed']+offset+epoch).permutation(len(rows))
    # Same full epoch permutation and drop_last for all three real training arms.
    return [[rows[int(i)] for i in order[s:s+batch]] for s in range(0,len(rows)-batch+1,batch)]

def weights(rows,device):
    counts=np.bincount([r['label'] for r in rows],minlength=2)
    assert (counts>0).all()
    return torch.tensor(counts.sum()/(2*counts),dtype=torch.float32,device=device)

def checkpoint(p,m,opt,scaler,counts,phase,epoch,initial):
    p=Path(p);tmp=p.with_suffix('.tmp')
    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),
                'scaler':scaler.state_dict() if scaler else None,'phase':phase,'epoch':epoch,
                'counts':dict(counts),'initial_state_sha256':initial,'config':read(ROOT/'config.json'),
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else []},tmp)
    os.replace(tmp,p)

@torch.no_grad()
def validation(m,rows,device,qwen=False,features=None):
    m.eval();loss=0.;correct=0
    if not qwen:
        from stable_api import dataset
        loader=torch.utils.data.DataLoader(dataset(rows,False),batch_size=8,num_workers=0)
        ce=torch.nn.CrossEntropyLoss(weight=weights(rows,device))
        # Validation CE is descriptive only. No checkpoint selection uses it.
        for x,y in loader:
            y=y.to(device);o=m(x.to(device));z=o[0] if isinstance(o,tuple) else o
            loss+=float(ce(z,y))*len(y);correct+=int((z.argmax(1)==y).sum())
    else:
        for s in range(0,len(rows),16):
            rr=rows[s:s+16];o=m(features(rr,device));y=torch.tensor([r['label'] for r in rr],device=device,dtype=torch.float32)
            loss+=float(F.binary_cross_entropy_with_logits(o['class_score'],y))*len(rr)
            correct+=int(((o['class_score']>=0)==y.bool()).sum())
    return {'classification_ce':loss/len(rows),'classification_correct':correct,'images':len(rows),'accuracy':correct/len(rows)}

def train(run,arm,device=None):
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'))
    out=run/arm;out.mkdir(exist_ok=False);device=device or cuda();seed(c['seed']);qwen=arm=='B_Qwen_PSAM'
    if qwen:
        from network import Model
        from spatial import Targets
        from losses import source_loss,real_loss
        m=Model('residual_psam',c).to(device);features=Features();targets=Targets(c)
    else:
        from stable_api import model,dataset
        m=model().to(device);features=None
    initial=state_digest(m);started=time.time();counts=collections.Counter();history=[];j=out/'journal.jsonl'
    write(out/'initialization.json',{'utc':utc(),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),
        'initial_state_sha256':initial,'seed':c['seed'],'old_experiment_checkpoint_loaded':False,
        'random_head_and_psam':qwen,'official_qwen_encoder_frozen':qwen,
        'PPCAM_code_stable_unchanged':not qwen,'real_box_supervision':False,'PPCAM_synthetic_box_supervision':False})
    real=read(ROOT/'data/real.json');source=read(ROOT/'data/synthetic.json')
    rt=[r for r in real if r['split']=='train'];rv=[r for r in real if r['split']=='validation']
    st=[r for r in source if r['split']=='train'];sv=[r for r in source if r['split']=='validation']
    # Strict image-level whitelist at the real training boundary, including Qwen's replay stage.
    realclean=[{k:r[k] for k in ['id','image','image_sha256','label','split','feature']} for r in rt]
    phases=['real'] if arm=='A_PPCAM_real' else ['source','real'];order_digest=hashlib.sha256()
    phase='initial';epoch=0;opt=None;scaler=None
    append(j,{'event':'run_start','pid':os.getpid(),'arm':arm,'counts':dict(counts)})
    try:
        for phase in phases:
            rows=st if phase=='source' else realclean
            val=sv if phase=='source' else rv
            epochs=c['source_epochs'] if phase=='source' else c['real_epochs']
            batch=(c['source_batch'] if phase=='source' else c['real_batch']) if qwen else c['ppcam_batch']
            base=(c['learning_rate_source'] if phase=='source' else c['learning_rate_real']) if qwen else (
                c['ppcam_lr_source'] if phase=='source' else c['ppcam_lr_real_fresh'] if arm=='A_PPCAM_real' else c['ppcam_lr_real_after_source'])
            opt=torch.optim.AdamW(m.parameters(),lr=base,weight_decay=c['weight_decay'] if qwen else c['ppcam_weight_decay'])
            enabled=bool(c['amp'] and not qwen and device.type=='cuda')
            scaler=torch.amp.GradScaler('cuda',enabled=enabled)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
            ce=torch.nn.CrossEntropyLoss(weight=weights(rows,device))
            for epoch in range(1,epochs+1):
                # Matched real permutations and transform RNG for A/C. No evolving curriculum.
                seed(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch)
                batches=schedule(rows,epoch,batch,phase);loss_total=0.;parts_total=collections.Counter()
                for bi,rr in enumerate(batches):
                    budget(run,started);m.train();opt.zero_grad(set_to_none=True)
                    counts['attempts_started']+=1
                    if phase=='real':order_digest.update(('|'.join(r['id'] for r in rr)+'\n').encode())
                    append(j,{'event':'batch_started','phase':phase,'epoch':epoch,'batch':bi+1,'ids':[r['id'] for r in rr],'counts':dict(counts)})
                    if qwen:
                        # No trained checkpoint is loaded: only signed official frozen features.
                        if phase=='source':
                            loss,parts=source_loss(m(features(rr,device)),rr,targets,c)
                            counts['synthetic_training_head_images']+=len(rr)
                        else:
                            assert all('boxes' not in r and 'mask' not in r for r in rr)
                            rl,rp=real_loss(m(features(rr,device)),rr,c)
                            rng=np.random.default_rng(c['sampling_seed']+epoch*1000+bi)
                            replay=[st[int(i)] for i in rng.choice(len(st),c['replay_batch'],replace=False)]
                            sl,sp=source_loss(m(features(replay,device)),replay,targets,c)
                            loss=rl+sl;parts={**rp,**sp}
                            counts['real_training_head_images']+=len(rr);counts['synthetic_training_head_images']+=len(replay)
                        # Same smooth step cosine as previous Qwen head recipe, fixed final epoch.
                        nsteps=len(batches)*epochs;step=(epoch-1)*len(batches)+bi
                        opt.param_groups[0]['lr']=base*(c['lr_floor_factor']+(1-c['lr_floor_factor'])*.5*(1+math.cos(math.pi*step/max(1,nsteps-1))))
                    else:
                        ds=dataset(rr,True);xy=[ds[i] for i in range(len(ds))]
                        x=torch.stack([a for a,_ in xy]).to(device);y=torch.tensor([b for _,b in xy],device=device)
                        with torch.autocast(device_type=device.type,enabled=enabled):
                            logits=m(x);loss=ce(logits,y)
                        parts={'classification_ce':float(loss.detach())};counts[phase+'_training_images']+=len(rr)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no automatic replay')
                    before=scaler.get_scale();scaler.scale(loss).backward()
                    if qwen:torch.nn.utils.clip_grad_norm_(m.parameters(),c['gradient_clip'],error_if_nonfinite=True)
                    scaler.step(opt);scaler.update();skip=enabled and scaler.get_scale()<before
                    counts['amp_skips']+=int(skip);counts['optimization_updates']+=int(not skip)
                    counts[phase+'_optimization_updates']+=int(not skip);counts['attempts_completed']+=1
                    if counts['amp_skips']>c['max_amp_skips']:raise RuntimeError('AMP skip budget exceeded')
                    loss_total+=float(loss.detach())
                    for k,v in parts.items():parts_total[k]+=v
                    append(j,{'event':'update_completed' if not skip else 'amp_skipped','phase':phase,'epoch':epoch,'batch':bi+1,
                              'loss':float(loss.detach()),'learning_rate':opt.param_groups[0]['lr'],'counts':dict(counts)})
                    if device.type=='cuda':memory()
                vr=validation(m,val,device,qwen,features);counts['validation_images']+=len(val)
                lr=opt.param_groups[0]['lr']
                if not qwen:sch.step()
                record={'phase':phase,'epoch':epoch,'learning_rate':lr,'training_loss':loss_total/len(batches),
                        'loss_parts':{k:v/len(batches) for k,v in parts_total.items()},'validation':vr,'counts':dict(counts)}
                history.append(record);write(out/'history.json',history)
                checkpoint(out/'latest.pt',m,opt,scaler,counts,phase,epoch,initial)
                append(j,{'event':'epoch_completed',**record})
                print(f'{arm} {phase} {epoch}/{epochs} CE={vr["classification_ce"]:.5f} updates={counts["optimization_updates"]} skips={counts["amp_skips"]}',flush=True)
            # Save phase-final model only; continuing phase uses this new run's in-memory model.
            torch.save({'model':m.state_dict(),'phase':phase,'epoch':epoch,'counts':dict(counts),'initial_state_sha256':initial},out/(phase+'_final.pt'))
        final=state_digest(m);assert final!=initial
        write(out/'training_receipt.json',{'status':'PASS','utc':utc(),'arm':arm,'counts':dict(counts),
            'initial_state_sha256':initial,'final_state_sha256':final,'real_order_sha256':order_digest.hexdigest(),
            'old_experiment_weights_loaded':False,'real_boxes_used':False,'checkpoint_selection':'fixed real final epoch',
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0})
        verify(read(run/'source_binding.json'));append(j,{'event':'worker_exit','exit_code':0,'counts':dict(counts)})
    except BaseException:
        write(out/'failure.json',{'utc':utc(),'phase':phase,'epoch':epoch,'counts':dict(counts),'traceback':traceback.format_exc()})
        append(j,{'event':'worker_exit','exit_code':1,'counts':dict(counts)})
        raise

def preflight(run,device=None):
    """Discarded fixture updates only; formal children initialize afresh afterwards."""
    from stable_api import model,dataset,native_maps
    from network import Model
    from spatial import Targets
    from losses import source_loss,real_loss
    run=Path(run);dev=device or cuda();c=read(ROOT/'config.json');torch.set_num_threads(2);details=[]
    real=read(ROOT/'data/real.json');syn=read(ROOT/'data/synthetic.json')
    rr=[next(r for r in real if r['split']=='train' and r['label']==y) for y in [0,1]]
    ss=[next(r for r in syn if r['split']=='train' and r['label']==y) for y in [0,1]]
    # One class-only update and native CAM from fresh stable model; no box data passed.
    seed(c['seed']);m=model().to(dev);before=state_digest(m);ds=dataset(rr,True)
    x=torch.stack([ds[i][0] for i in range(2)]).to(dev);y=torch.tensor([0,1],device=dev)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4);m.train();loss=F.cross_entropy(m(x),y);loss.backward();opt.step()
    assert state_digest(m)!=before
    m.eval()
    with torch.no_grad():
        z,h=native_maps(m,x[:1]);assert h.shape==(1,20,20) and torch.isfinite(h).all()
    details.append({'type':'PPCAM','loss':float(loss.detach()),'discarded_updates':1,'training_images':2,'evaluation_images':1,'initial_state_sha256':before})
    del m,opt,x;gc.collect()
    if dev.type=='cuda':torch.cuda.empty_cache()
    seed(c['seed']);m2=model();assert state_digest(m2)==before,'PPCAM A/C initialization differs';del m2
    m=Model('residual_psam',c).to(dev);before=state_digest(m);ld=Features();tc=Targets(c)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
    sl,sp=source_loss(m(ld(ss,dev)),ss,tc,c)
    rc=[{k:r[k] for k in ['id','label','feature']} for r in rr];rl,rp=real_loss(m(ld(rc,dev)),rc,c)
    loss=sl+rl;assert torch.isfinite(loss);loss.backward()
    for name in ['objectness.weight','box.weight','classifier.1.weight']:
        g=dict(m.named_parameters())[name].grad;assert g is not None and torch.isfinite(g).all()
    opt.step();assert state_digest(m)!=before
    details.append({'type':'Qwen_PSAM_head','loss':float(loss.detach()),'discarded_updates':1,'training_head_images':4,'encoder_forwards':0,'initial_state_sha256':before})
    if dev.type=='cuda':memory()
    # Both arms share exactly the same real image schedule, regardless of source phase.
    rt=[r for r in real if r['split']=='train'];assert len(schedule(rt,1,8,'real'))==51
    write(run/('cpu_selftest.json' if dev.type=='cpu' else 'gpu_preflight.json'),{
        'status':'PASS','utc':utc(),'device':str(dev),'details':details,'formal_updates':0,
        'discarded_fixture_updates':2,'new_qwen_encoder_forwards':0,'historical_weights_loaded':False})
    print('PREFLIGHT PASS '+str(dev),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','preflight','cpu_test']);p.add_argument('--run',required=True);p.add_argument('--arm');a=p.parse_args()
    if a.stage=='train':train(a.run,a.arm)
    else:preflight(a.run,torch.device('cpu') if a.stage=='cpu_test' else None)
