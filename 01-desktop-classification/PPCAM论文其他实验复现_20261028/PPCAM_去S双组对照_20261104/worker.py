import argparse,collections,hashlib,os,random,time,traceback,gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,read,write,append,verify,budget,state_digest,utc
from runtime import seed,cuda,memory
from network import Model
from stable_api import dataset

def plan(rows,phase,epoch,c):
    rng=np.random.default_rng(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch)
    ix=rng.permutation(len(rows));b=c['batch_size']
    return [[rows[int(i)] for i in ix[s:s+b]] for s in range(0,len(rows)-b+1,b)]

def objective(o,rows,c,class_weights):
    assert all(set(r)=={'id','image','image_sha256','label','split'} for r in rows),'Only image-level records allowed'
    y=torch.tensor([r['label'] for r in rows],device=o['class_score'].device,dtype=torch.float32)
    w=class_weights[y.long()]
    cl=(F.binary_cross_entropy_with_logits(o['class_score'],y,reduction='none')*w).mean()
    mil=(F.binary_cross_entropy_with_logits(o['presence_score'],y,reduction='none')*w).mean()
    return cl+c['presence_weight']*mil,{'image_bce':float(cl.detach()),'presence_bce':float(mil.detach())}

def weights(rows,dev):
    a=np.bincount([r['label'] for r in rows],minlength=2);assert (a>0).all()
    return torch.tensor(a.sum()/(2*a),device=dev,dtype=torch.float32)

def save(path,m,opt,scaler,phase,epoch,counts,initial,c):
    path=Path(path);temp=path.with_suffix('.tmp')
    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
        'phase':phase,'epoch':epoch,'counts':dict(counts),'initial_state_sha256':initial,'config':c,
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else []},temp)
    os.replace(temp,path)

@torch.no_grad()
def evaluate(m,rows,dev,c,w):
    m.eval();ds=dataset(rows,False);correct=0;total=0.;parts=collections.Counter()
    for s in range(0,len(rows),c['micro_batch']):
        rr=rows[s:s+c['micro_batch']];x=torch.stack([ds[i][0] for i in range(s,s+len(rr))]).to(dev)
        o=m(x);loss,p=objective(o,rr,c,w);total+=float(loss)*len(rr)
        y=torch.tensor([r['label'] for r in rr],device=dev);correct+=int(((o['class_score']>=0)==y.bool()).sum())
        for k,v in p.items():parts[k]+=v*len(rr)
    return {'objective':total/len(rows),'classification_correct':correct,'images':len(rows),
            'accuracy':correct/len(rows),**{k:v/len(rows) for k,v in parts.items()}}

def train(run,arm,dev=None,c_override=None,data_override=None):
    run=Path(run);out=run/arm;out.mkdir(exist_ok=False);c=c_override or read(ROOT/'config.json')
    verify(read(run/'source_binding.json'));dev=dev or cuda();seed(c['seed']);m=Model(c).to(dev)
    assert not any(k.startswith('head.') for k in m.state_dict()) and m.box is None
    initial=state_digest(m);counts=collections.Counter();history=[];j=out/'journal.jsonl';started=time.time()
    write(out/'initialization.json',{'utc':utc(),'initial_state_sha256':initial,'parameters':sum(p.numel() for p in m.parameters()),
        'fresh_random_seed':c['seed'],'historical_weights_loaded':False,'S_dense_class_map':False,'box_regression_head':False,
        'P_attention_prior_detached':True,'backbone_trainable':True,'fixture_only':bool(c_override)})
    order=hashlib.sha256();phase='initial';epoch=0
    append(j,{'event':'run_start','pid':os.getpid(),'arm':arm,'counts':dict(counts)})
    try:
        for phase in (['real'] if arm=='A_noS_real' else ['source','real']):
            rows=(data_override or {}).get(phase) or read(ROOT/'data'/('real.json' if phase=='real' else 'synthetic.json'))
            tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='validation']
            epochs=c['real_epochs' if phase=='real' else 'source_epochs'];base=c['lr_real' if phase=='real' else 'lr_source']
            opt=torch.optim.AdamW(m.parameters(),lr=base,weight_decay=c['weight_decay'])
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
            enabled=dev.type=='cuda' and c['amp'];scaler=torch.amp.GradScaler('cuda',enabled=enabled);w=weights(tr,dev)
            ds=dataset(tr,True);by_id={r['id']:i for i,r in enumerate(tr)}
            for epoch in range(1,epochs+1):
                seed(c['sampling_seed']+(10000 if phase=='source' else 20000)+epoch)
                batches=plan(tr,phase,epoch,c);epoch_loss=0.;parts=collections.Counter()
                for bi,rr in enumerate(batches):
                    budget(run,started);m.train();opt.zero_grad(set_to_none=True);counts['attempts_started']+=1
                    if phase=='real':order.update(('|'.join(r['id'] for r in rr)+'\n').encode())
                    append(j,{'event':'batch_started','phase':phase,'epoch':epoch,'batch':bi+1,'ids':[r['id'] for r in rr],'counts':dict(counts)})
                    value=0.
                    for s in range(0,len(rr),c['micro_batch']):
                        mr=rr[s:s+c['micro_batch']];x=torch.stack([ds[by_id[r['id']]][0] for r in mr]).to(dev)
                        with torch.autocast(device_type=dev.type,enabled=enabled):
                            o=m(x);loss,lp=objective(o,mr,c,w);loss=loss*(len(mr)/len(rr))
                        if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; no hidden replay')
                        scaler.scale(loss).backward();value+=float(loss.detach())
                        counts['microbatches']+=1;counts[phase+'_training_images']+=len(mr)
                        for k,v in lp.items():parts[k]+=v*len(mr)/len(rr)
                    scaler.unscale_(opt)
                    # Nonfinite AMP gradients cause a documented skip, never a replay.
                    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),c['gradient_clip'],error_if_nonfinite=not enabled)
                    before=scaler.get_scale();scaler.step(opt);scaler.update();skip=enabled and scaler.get_scale()<before
                    counts['amp_skips']+=int(skip);counts['optimization_updates']+=int(not skip)
                    counts[phase+'_optimization_updates']+=int(not skip);counts['attempts_completed']+=1;epoch_loss+=value
                    append(j,{'event':'amp_skipped' if skip else 'update_completed','phase':phase,'epoch':epoch,'batch':bi+1,
                        'loss':value,'gradient_norm':float(norm) if torch.isfinite(norm) else None,'counts':dict(counts)})
                    if counts['amp_skips']>c['max_amp_skips']:raise RuntimeError('AMP skip budget exceeded')
                    if dev.type=='cuda':memory()
                val=evaluate(m,va,dev,c,w);counts['validation_images']+=len(va);lr=opt.param_groups[0]['lr'];sched.step()
                rec={'phase':phase,'epoch':epoch,'training_objective':epoch_loss/len(batches),
                     'parts':{k:v/len(batches) for k,v in parts.items()},'validation':val,'learning_rate':lr,'counts':dict(counts)}
                history.append(rec);write(out/'history.json',history);save(out/'latest.pt',m,opt,scaler,phase,epoch,counts,initial,c)
                append(j,{'event':'epoch_completed',**rec})
                print(f'{arm} {phase} {epoch}/{epochs} val_loss={val["objective"]:.5f} updates={counts["optimization_updates"]} skips={counts["amp_skips"]}',flush=True)
            torch.save({'model':m.state_dict(),'phase':phase,'epoch':epoch,'counts':dict(counts),'config':c,'initial_state_sha256':initial},out/(phase+'_final.pt'))
        final=state_digest(m);assert final!=initial
        write(out/'training_receipt.json',{'status':'PASS','utc':utc(),'counts':dict(counts),'initial_state_sha256':initial,
            'final_state_sha256':final,'real_order_sha256':order.hexdigest(),'historical_weights_loaded':False,
            'boxes_masks_used':False,'S_branch_exists':False,'fixture_only':bool(c_override),'checkpoint_selection':'fixed final epoch',
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0})
        verify(read(run/'source_binding.json'));append(j,{'event':'worker_exit','exit_code':0,'counts':dict(counts)})
    except BaseException:
        write(out/'failure.json',{'utc':utc(),'phase':phase,'epoch':epoch,'counts':dict(counts),'traceback':traceback.format_exc()})
        append(j,{'event':'worker_exit','exit_code':1,'counts':dict(counts)});raise

def preflight(run,dev=None):
    from network import incoming_pattern
    from stable_api import model as native_model
    run=Path(run);dev=dev or cuda();c=read(ROOT/'config.json');torch.set_num_threads(2);seed(c['seed'])
    q=torch.randn(1,2,9,4,device=dev);k=torch.randn_like(q);ch=torch.randn(1,2,4,4,device=dev)
    expected=(((q@ch)@(k@ch).transpose(-2,-1))*.5).softmax(-1)[:,:,1:,1:].sum(-2).mean(1)/8
    torch.testing.assert_close(incoming_pattern(q,k,ch,.5,chunk=3),expected,rtol=1e-5,atol=1e-6)
    m=Model(c).to(dev).eval();initial=state_digest(m);x=torch.randn(1,1,440,440,device=dev)
    # Native feature path is unchanged; the new head never invokes the old class map.
    seed(c['seed']);native=native_model().to(dev).eval();maps=[]
    handles=[b.register_forward_hook(lambda mod,inp,out:maps.append(out[1].detach())) for b in native.blocks]
    with torch.no_grad():
        _,patch,_=native.forward_features(x);f,p=m.features(x)
        torch.testing.assert_close(f,patch.transpose(1,2).reshape_as(f),rtol=1e-5,atol=1e-5)
        raw=torch.stack([a[:,0,1:,1:].sum(1) for a in maps]).mean(0).reshape_as(p)/400
        torch.testing.assert_close(p,raw,rtol=1e-4,atol=1e-6)
    for h in handles:h.remove()
    del native,maps,patch;gc.collect()
    if dev.type=='cuda':torch.cuda.empty_cache()
    real=read(ROOT/'data/real.json');rr=[next(r for r in real if r['split']=='train' and r['label']==y) for y in [0,1]]
    ds=dataset(rr,False);xx=torch.stack([ds[i][0] for i in range(2)]).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4);m.train();o=m(xx);loss,parts=objective(o,rr,c,weights(rr,dev));loss.backward()
    for name in ['objectness.weight','classifier.1.weight','patch_embed.proj.weight','blocks.0.attn_chan.qkv.weight']:
        g=dict(m.named_parameters())[name].grad;assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0
    opt.step();assert state_digest(m)!=initial;del m,opt
    seed(c['seed']);m=Model(c);assert state_digest(m)==initial
    write(run/('cpu_selftest.json' if dev.type=='cpu' else 'gpu_preflight.json'),{'status':'PASS','utc':utc(),'device':str(dev),
        'native_feature_parity':True,'native_P_prior_parity':True,'S_map_absent':True,'backbone_and_objectness_gradients_verified':True,
        'discarded_fixture_updates':1,'fixture_training_images':2,'formal_updates':0,'historical_weights_loaded':False,'initial_state_sha256':initial})
    print('NO-S PREFLIGHT PASS '+str(dev),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['train','preflight','cpu_test']);a.add_argument('--run',required=True);a.add_argument('--arm');r=a.parse_args()
    if r.stage=='train':train(r.run,r.arm)
    else:preflight(r.run,torch.device('cpu') if r.stage=='cpu_test' else None)
