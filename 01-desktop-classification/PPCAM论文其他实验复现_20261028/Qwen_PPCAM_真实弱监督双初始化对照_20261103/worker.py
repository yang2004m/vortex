"""Matched initialization comparison; only real image labels enter adaptation."""
import os,time,math,copy,random,hashlib,argparse,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,OLD,read,write,append,sha,utc,verify,budget
from network import Model,valid_grid
from spatial import Targets,semantic_loss,freeze_semantic_only
from legacy_worker import Loader as BaseLoader,predict,save_outputs,digest
from metrics import evaluate,classification
from vendor.runtime_original import cuda,seed,memory

class Loader(BaseLoader):
    def __call__(self,rows,dev,real=False,view=0):
        if real:rows=[{**r,'feature':str(OLD/'cache/real'/f"{r['id']}_v{view}.npy")} for r in rows]
        return super().__call__(rows,dev,False)

def load_model(arm,dev):
    prep=read(ROOT/'checks/preparation.json');r=prep['checkpoints'][arm];assert sha(r['path'])==r['sha256']
    cp=torch.load(r['path'],map_location='cpu',weights_only=False);m=Model('H',seed=read(ROOT/'config.json')['init_seed']).to(dev)
    m.load_state_dict(cp['model'],strict=True);freeze_semantic_only(m);return m

def objective(m,real_rows,source_rows,ld,targets,dev,c):
    assert real_rows and source_rows and all('boxes' not in r for r in real_rows+source_rows)
    y=torch.tensor([r['label'] for r in real_rows],device=dev,dtype=torch.float32)
    o0=m(ld(real_rows,dev,True,0));o1=m(ld(real_rows,dev,True,1));osyn=m(ld(source_rows,dev))
    cl=.5*(F.binary_cross_entropy_with_logits(o0['class_score'],y)+F.binary_cross_entropy_with_logits(o1['class_score'],y))
    sm=semantic_loss(osyn,targets(source_rows,dev));vg=valid_grid(dev).reshape(14,14)
    eq=(o0['S'][:,0,vg]-o1['S'][:,0,vg]).square().mean()
    loss=cl+c['source_mask_weight']*sm+c['brightness_consistency_weight']*eq
    return loss,{'real_classification_bce':float(cl.detach()),'source_mask_bce':float(sm.detach()),'brightness_consistency_mse':float(eq.detach()),'combined':float(loss.detach())}

def checkpoint(p,m,opt,state,c,counts):
    p=Path(p);tmp=p.with_suffix('.tmp');torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'state':copy.deepcopy(state),'counts':copy.deepcopy(counts),'config':c,
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else []},tmp);os.replace(tmp,p)

@torch.no_grad()
def validation(m,realval,sourceval,ld,targets,dev,counts):
    p=predict(m,realval,ld,dev,real=True);counts['evaluation_head_images']+=len(realval)
    score=torch.from_numpy(p['class_score']);y=torch.tensor([r['label'] for r in realval],dtype=score.dtype)
    cl=classification(p['class_score'],[r['label'] for r in realval]);bce=float(F.binary_cross_entropy_with_logits(score,y))
    s=predict(m,sourceval,ld,dev,targets);counts['evaluation_head_images']+=len(sourceval)
    return {'real_validation_classification':cl,'real_validation_bce':bce,'source_validation_spatial':s['spatial_validation'],
        'source_validation_box_diagnostic_fixed05':evaluate(s['R'],sourceval,.5)}

def eval_sets(out,prefix,m,ld,dev,source,real,targets,counts):
    for name,rows,isreal,known in [('synthetic_test',[r for r in source if r['split']=='test'],False,False),
        ('real_known',real['known_box_development'],True,True),('real_unboxed',[r for r in real['rows'] if r['split']=='test_unboxed'],True,False)]:
        p=predict(m,rows,ld,dev,targets if not isreal else None,isreal);counts['evaluation_head_images']+=len(rows)
        save_outputs(out,prefix+'_'+name,rows,p,.5,isreal,known)

def train(run,arm,dev=None,fixture=False):
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'));out=run/arm;out.mkdir(exist_ok=False)
    dev=dev or cuda();seed(c['seed']);m=load_model(arm,dev);ld=Loader(run);targets=Targets(c);frozen=digest(m)
    opt=torch.optim.AdamW(m.semantic.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    data=read(ROOT/'data/training.json');source=read(ROOT/'data/source.json')['rows'];real=read(ROOT/'data/real.json');plan=read(ROOT/'data/schedule.json')
    assert len(plan)==c['max_updates_per_arm'];rv=[r for r in real['rows'] if r['split']=='validation'];sv=[r for r in source if r['split']=='validation']
    counts={'attempts_started':0,'attempts_completed':0,'optimization_updates':0,'amp_skips':0,'training_head_images':0,
        'real_training_head_images':0,'synthetic_training_head_images':0,'evaluation_head_images':0,'new_encoder_forwards':0}
    state={'arm':arm,'epoch':0,'updates':0,'selected_epoch':0,'best_macro_f1':-1.,'best_bce':None};j=out/'journal.jsonl';started=time.time()
    ini=read(ROOT/'checks/preparation.json')['checkpoints'][arm];write(out/'initialization.json',{**ini,'frozen_sha256':frozen,'optimizer':'fresh AdamW; no source optimizer imported','epoch0_candidate':True})
    append(j,{'event':'run_start','pid':os.getpid(),'arm':arm,'counts':counts.copy()});orderhash=hashlib.sha256();history=[]
    try:
        rec={'epoch':0,'updates':0,**validation(m,rv,sv,ld,targets,dev,counts)}
        state.update(best_macro_f1=rec['real_validation_classification']['macro_f1'],best_bce=rec['real_validation_bce'])
        checkpoint(out/'best.pt',m,opt,state,c,counts);history.append(rec)
        eval_sets(out,'initial',m,ld,dev,source,real,targets,counts)
        append(j,{'event':'initial_evaluation_completed',**rec,'counts':counts.copy()})
        for epoch in range(1,c['epochs']+1):
            state['epoch']=epoch;parts={};n=0
            for step in [x for x in plan if x['epoch']==epoch]:
                budget(run,started);rr=[data['real'][i] for i in step['real_indices']];ss=[data['source'][i] for i in step['source_indices']]
                counts['attempts_started']+=1;ids={'real_ids':[r['id'] for r in rr],'source_ids':[r['id'] for r in ss]};orderhash.update((str(epoch)+'|'+json_stable(ids)+'\n').encode())
                append(j,{'event':'batch_started','epoch':epoch,'attempt':counts['attempts_started'],**ids})
                progress=state['updates']/max(1,c['max_updates_per_arm']-1);lr=c['learning_rate']*(c['lr_floor_factor']+(1-c['lr_floor_factor'])*.5*(1+math.cos(math.pi*progress)))
                opt.param_groups[0]['lr']=lr;m.train();opt.zero_grad(set_to_none=True)
                # Actual attempted forwards, even if a later finite check fails.
                counts['real_training_head_images']+=2*len(rr);counts['synthetic_training_head_images']+=len(ss);counts['training_head_images']+=2*len(rr)+len(ss)
                loss,values=objective(m,rr,ss,ld,targets,dev,c)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; no replay')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),c['gradient_clip'],error_if_nonfinite=True);opt.step()
                state['updates']+=1;counts['optimization_updates']+=1;counts['attempts_completed']+=1
                append(j,{'event':'update_completed','epoch':epoch,'updates':state['updates'],'losses':values,'gradient_norm':float(grad),'learning_rate':lr,'counts':counts.copy()})
                for k,v in values.items():parts[k]=parts.get(k,0)+v
                n+=1
                if dev.type=='cuda':memory()
            rec={'epoch':epoch,'updates':state['updates'],'training_losses':{k:v/n for k,v in parts.items()},'learning_rate':lr,**validation(m,rv,sv,ld,targets,dev,counts)}
            f=rec['real_validation_classification']['macro_f1'];ce=rec['real_validation_bce']
            if f>state['best_macro_f1'] or (f==state['best_macro_f1'] and ce<state['best_bce']):
                state.update(best_macro_f1=f,best_bce=ce,selected_epoch=epoch);checkpoint(out/'best.pt',m,opt,state,c,counts)
            history.append(rec);write(out/'history.json',history);checkpoint(out/'final.pt',m,opt,state,c,counts)
            assert digest(m)==frozen
            append(j,{'event':'epoch_completed',**rec,'selected_epoch':state['selected_epoch'],'counts':counts.copy()})
            print(f'{arm} EPOCH {epoch}/{c["epochs"]} updates={state["updates"]} real_val_macroF1={f:.4f} BCE={ce:.4f} best={state["selected_epoch"]}',flush=True)
        eval_sets(out,'final',m,ld,dev,source,real,targets,counts)
        cp=torch.load(out/'best.pt',map_location=dev,weights_only=False);m.load_state_dict(cp['model'],strict=True);eval_sets(out,'selected',m,ld,dev,source,real,targets,counts)
        assert digest(m)==frozen and state['updates']==c['max_updates_per_arm'];verify(read(run/'source_binding.json'))
        write(out/'feature_bindings.json',ld.seen);write(out/'summary.json',{'status':'completed','state':state,'counts':counts,'frozen_before':frozen,'frozen_after':digest(m),
            'trainable_parameters':1154,'sample_order_sha256':orderhash.hexdigest(),'schedule_sha256':sha(ROOT/'data/schedule.json'),'real_boxes_used':False,
            'fixture_only':fixture,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0})
        append(j,{'event':'worker_exit','exit_code':0,'counts':counts.copy()})
    except BaseException as e:
        write(out/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'state':state,'counts':counts})
        checkpoint(out/'interrupted.pt',m,opt,state,c,counts);append(j,{'event':'worker_exit','exit_code':1,'counts':counts.copy()});raise

def json_stable(v):
    import json
    return json.dumps(v,sort_keys=True,separators=(',',':'))

def preflight(run,dev=None):
    run=Path(run);dev=dev or cuda();c=read(ROOT/'config.json');d=read(ROOT/'data/training.json');ld=Loader(run);targets=Targets(c)
    rr=[next(r for r in d['real'] if r['label']==lab) for lab in [0,1]];ss=[next(r for r in d['source'] if r['label']==lab) for lab in [0,1]];result=[]
    for arm in ['original_init','C_init']:
        seed(c['seed']);m=load_model(arm,dev);frozen=digest(m);before={k:v.detach().clone() for k,v in m.semantic.state_dict().items()}
        opt=torch.optim.AdamW(m.semantic.parameters(),lr=c['learning_rate']);v,parts=objective(m,rr,ss,ld,targets,dev,c);assert torch.isfinite(v);v.backward()
        assert all(p.grad is None for n,p in m.named_parameters() if not n.startswith('semantic.'))
        torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),1,error_if_nonfinite=True);opt.step();assert digest(m)==frozen
        assert any(not torch.equal(before[k],v) for k,v in m.semantic.state_dict().items())
        result.append({'arm':arm,'losses':parts,'discarded_updates':1,'head_forward_images':6,'frozen_unchanged':True})
        if dev.type=='cuda':memory()
    write(run/'gpu_preflight.json',{'status':'PASS','utc':utc(),'device':str(dev),'discarded_updates':2,'head_forward_images':12,'encoder_forwards':0,'arms':result})
    print('MATCHED INITIALIZATION PREFLIGHT PASS '+str(dev),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','train']);p.add_argument('--run',required=True);p.add_argument('--arm');a=p.parse_args()
    if a.stage=='preflight':preflight(a.run)
    else:train(a.run,a.arm)
