"""C only: fixed source split, frozen encoder/P, semantic spatial BCE. Manual GPU entry."""
import os,time,math,random,hashlib,copy,argparse,traceback
from pathlib import Path
import numpy as np
import torch
from common import ROOT,OLD,PRIOR,CROP_RUN,read,write,append,sha,utc,verify,budget
from network import Model
from spatial import Targets,semantic_loss,balanced_spatial_loss,freeze_semantic_only
from metrics import evaluate,classification,map_boxes,matching,iou
from vendor.runtime_original import cuda,seed,memory

def digest(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        if not k.startswith('semantic.'):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def model_load(dev):
    c=read(ROOT/'config.json');m=Model('H',seed=c['init_seed']).to(dev)
    cp=torch.load(PRIOR/'H/real_best.pt',map_location='cpu',weights_only=False);m.load_state_dict(cp['model'],strict=True)
    freeze_semantic_only(m);return m

class Loader:
    def __init__(self,run):
        self.store={};self.queue=[];self.seen={}
        bindings={**read(ROOT/'data/input_binding.json'),**read(ROOT/'data/real_feature_binding.json')}
        self.expected={str(Path(p).resolve()):v for p,v in bindings.items()}
    def __call__(self,rows,dev,real=False):
        fs=[]
        for r in rows:
            p=(OLD/'cache/real'/f"{r['id']}_v0.npy") if real else Path(r['feature']);p=str(p.resolve())
            if p not in self.store:
                assert p in self.expected and sha(p)==self.expected[p],'Changed/unbound feature '+p
                a=np.load(p,allow_pickle=False);assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
                self.store[p]=a;self.queue.append(p);self.seen[p]=self.expected[p]
                if len(self.queue)>192:del self.store[self.queue.pop(0)]
            fs.append(self.store[p])
        return torch.from_numpy(np.stack(fs)).to(device=dev,dtype=torch.float32)

def checkpoint(path,m,opt,state):
    temp=Path(path).with_suffix('.tmp');torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'state':copy.deepcopy(state),
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all(),'config':read(ROOT/'config.json')},temp);os.replace(temp,path)

@torch.no_grad()
def predict(m,rows,ld,dev,targets=None,real=False):
    m.eval();values={k:[] for k in ['P','S','R','class_score']};total=0.;cells={'tp':0,'fp':0,'fn':0,'valid_cells':0}
    for i in range(0,len(rows),16):
        b=rows[i:i+16];o=m(ld(b,dev,real));memory()
        for k in values:values[k].append(o[k].cpu().numpy())
        if targets:
            t=targets(b,dev);_,per=balanced_spatial_loss(o['semantic_map'][:,1]-o['semantic_map'][:,0],t);total+=float(per.sum())
            pp=o['S'][:,0]>=.5;pos=t==1;neg=t==0
            cells['tp']+=int((pp&pos).sum());cells['fp']+=int((pp&neg).sum());cells['fn']+=int((~pp&pos).sum());cells['valid_cells']+=int((pos|neg).sum())
    result={k:np.concatenate(v)[:,0] if k!='class_score' else np.concatenate(v) for k,v in values.items()}
    if targets:
        cells['f1']=2*cells['tp']/max(1,2*cells['tp']+cells['fp']+cells['fn'])
        result['spatial_validation']={'balanced_bce':total/len(rows),'grid_classification':cells,'scope':'14x14 confirmed cells only; not box localization F1'}
    return result

def save_outputs(out,name,rows,pred,threshold,real=False,known=False):
    np.savez_compressed(out/f'{name}_raw.npz',**{k:v for k,v in pred.items() if k!='spatial_validation'})
    records=[{'id':r['id'],'image':r['image'],'known_boxes':r.get('boxes',[]),'label':r['label'],'predictions':map_boxes(z,threshold)} for r,z in zip(rows,pred['R'])]
    write(out/f'{name}_predictions.json',records)
    met={'images':len(rows),'threshold':threshold,'classification':classification(pred['class_score'],[r['label'] for r in rows])}
    if 'spatial_validation' in pred:met['spatial']=pred['spatial_validation']
    if not real:met['localization']=evaluate(pred['R'],rows,threshold)
    elif known:
        targets=sum(len(r.get('boxes',[])) for r in rows);found=0;ious=[]
        for r in records:
            p=[z['xyxy'] for z in r['predictions']];g=r['known_boxes'];found+=matching(p,g)
            if g:ious.extend(iou(p,g).max(0).tolist() if p else [0.]*len(g))
        met.update(known_targets=targets,known_matches=found,known_recall=found/max(1,targets),
            known_mean_best_iou=float(np.mean(ious)) if ious else None,
            boxes_output_on_registered_negative_images=sum(len(r['predictions']) for r in records if r['label']==0),
            localization_f1=None,limitation='Potentially incomplete real boxes; existing development diagnostics, no conventional FP/F1')
    else:met.update(localization_f1=None,limitation='Image labels only; no real localization ground truth')
    write(out/f'{name}_metrics.json',met);return met

def final_evaluation(run,out,m,ld,dev,source,targets,counts):
    c=read(ROOT/'config.json');val=[r for r in source if r['split']=='validation'];vp=predict(m,val,ld,dev,targets);counts['evaluation_head_images']+=len(val)
    candidates=[evaluate(vp['R'],val,t) for t in c['secondary_thresholds']];secondary=max(candidates,key=lambda x:(x['f1'],x['threshold']))['threshold']
    write(out/'threshold_policy.json',{'primary':.5,'secondary':secondary,'source_validation_sweep':candidates,'real_boxes_used':False,
        'checkpoint_selection':'fixed0.5 synthetic full-image validation F1, then spatial BCE'})
    real=read(OLD/'data/reuse_01/real.json')
    for name,rows,realflag,known in [('synthetic_test',[r for r in source if r['split']=='test'],False,False),
        ('real_known',real['known_box_development'],True,True),('real_unboxed',[r for r in real['rows'] if r['split']=='test_unboxed'],True,False)]:
        pred=predict(m,rows,ld,dev,targets if not realflag else None,realflag);counts['evaluation_head_images']+=len(rows)
        save_outputs(out,name,rows,pred,.5,realflag,known);save_outputs(out,name+'_secondary',rows,pred,secondary,realflag,known)
        if name=='synthetic_test':
            ref=np.load(Path(run)/'baseline/synthetic_test_raw.npz')['P'] if (Path(run)/'baseline/synthetic_test_raw.npz').exists() else pred['P']
            assert np.array_equal(ref,pred['P']),'Frozen P differs from same-run baseline'

def train(run,arm):
    assert arm in ['baseline','C_mask'];run=Path(run);verify(read(run/'source_binding.json'));out=run/arm;out.mkdir(exist_ok=False)
    c=read(ROOT/'config.json');dev=cuda();seed(c['seed']);source=read(ROOT/'data/source.json')['rows'];ld=Loader(run);targets=Targets(c);m=model_load(dev)
    before=digest(m);initial_sem={k:v.detach().clone() for k,v in m.semantic.state_dict().items()}
    opt=torch.optim.AdamW(m.semantic.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    state={'arm':arm,'epoch':0,'updates':0,'best_validation_f1':-1.,'best_spatial_bce':None,'selected_epoch':0}
    counts={'attempts_started':0,'attempts_completed':0,'optimization_updates':0,'amp_skips':0,'training_head_images':0,
        'evaluation_head_images':0,'new_encoder_forwards':0,'new_real_training_images':0}
    write(out/'initialization.json',{'checkpoint':str(PRIOR/'H/real_best.pt'),'checkpoint_sha256':sha(PRIOR/'H/real_best.pt'),
        'frozen_sha256':before,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'only_semantic':True})
    j=out/'journal.jsonl';append(j,{'event':'run_start','arm':arm,'state':state,'counts':counts});started=time.time();orderhash=hashlib.sha256();history=[]
    try:
        if arm=='C_mask':
            tr=[r for r in source if r['split']=='train'];val=[r for r in source if r['split']=='validation'];rng=np.random.default_rng(c['sampling_seed'])
            nb=math.ceil(len(tr)/c['batch_size']);assert nb*c['epochs']==c['max_updates']
            for epoch in range(1,c['epochs']+1):
                state['epoch']=epoch;order=rng.permutation(len(tr));loss_sum=0.;images=0
                for st in range(0,len(order),c['batch_size']):
                    budget(run,started);b=[tr[i] for i in order[st:st+c['batch_size']]];counts['attempts_started']+=1
                    append(j,{'event':'batch_started','attempt':counts['attempts_started'],'epoch':epoch,'ids':[r['id'] for r in b]})
                    orderhash.update(('|'.join(r['id'] for r in b)+'\n').encode());progress=state['updates']/max(1,c['max_updates']-1)
                    lr=c['learning_rate']*(c['lr_floor_factor']+(1-c['lr_floor_factor'])*.5*(1+math.cos(math.pi*progress)));opt.param_groups[0]['lr']=lr
                    m.train();opt.zero_grad(set_to_none=True);o=m(ld(b,dev));t=targets(b,dev);value=semantic_loss(o,t);counts['training_head_images']+=len(b)
                    if not torch.isfinite(value):raise RuntimeError('Nonfinite spatial objective; no replay')
                    value.backward();grad=torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),c['gradient_clip'],error_if_nonfinite=True)
                    opt.step();state['updates']+=1;counts['optimization_updates']+=1;counts['attempts_completed']+=1
                    append(j,{'event':'update_completed','epoch':epoch,'updates':state['updates'],'loss':float(value.detach()),'gradient_norm':float(grad),'learning_rate':lr,'counts':counts.copy()});memory()
                    loss_sum+=float(value.detach())*len(b);images+=len(b)
                p=predict(m,val,ld,dev,targets);counts['evaluation_head_images']+=len(val);loc=evaluate(p['R'],val,.5);bce=p['spatial_validation']['balanced_bce']
                rec={'epoch':epoch,'updates':state['updates'],'training_spatial_bce':loss_sum/images,'learning_rate':lr,'validation_loc_fixed05':loc,'validation_spatial':p['spatial_validation']};history.append(rec)
                if loc['f1']>state['best_validation_f1'] or (loc['f1']==state['best_validation_f1'] and bce<state['best_spatial_bce']):
                    state.update(best_validation_f1=loc['f1'],best_spatial_bce=bce,selected_epoch=epoch);checkpoint(out/'best.pt',m,opt,state)
                checkpoint(out/'final.pt',m,opt,state);write(out/'history.json',history);append(j,{'event':'epoch_completed',**rec,'counts':counts.copy()})
                print(f'C_mask EPOCH {epoch}/{c["epochs"]} updates={state["updates"]} full_val_locF1@0.5={loc["f1"]:.4f} spatialCE={bce:.4f}',flush=True)
            assert state['updates']==c['max_updates'] and digest(m)==before
            assert any(not torch.equal(v,initial_sem[k]) for k,v in m.semantic.state_dict().items()),'No semantic updates'
            cp=torch.load(out/'best.pt',map_location=dev,weights_only=False);m.load_state_dict(cp['model']);state['selected_epoch']=cp['state']['selected_epoch']
        final_evaluation(run,out,m,ld,dev,source,targets,counts);assert digest(m)==before;verify(read(run/'source_binding.json'))
        write(out/'feature_bindings.json',ld.seen);write(out/'summary.json',{'status':'completed','state':state,'counts':counts,'frozen_before':before,'frozen_after':digest(m),
            'sample_order_sha256':orderhash.hexdigest(),'trainable_parameters':1154,'qwen_frozen':True,'real_boxes_used_in_training_or_selection':False,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'synthetic spatial supervision; real diagnostic only'})
        append(j,{'event':'worker_exit','exit_code':0,'counts':counts.copy()})
    except BaseException as e:
        write(out/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'state':state,'counts':counts})
        checkpoint(out/'interrupted.pt',m,opt,state);append(j,{'event':'worker_exit','exit_code':1,'counts':counts.copy()});raise

def preflight(run):
    run=Path(run);dev=cuda();seed(read(ROOT/'config.json')['seed']);m=model_load(dev);before=digest(m);ld=Loader(run);source=read(ROOT/'data/source.json')['rows']
    b=[next(r for r in source if r['split']=='train' and r['label']==lab) for lab in [0,1]];t=Targets()(b,dev)
    opt=torch.optim.AdamW(m.semantic.parameters(),lr=.0001);o=m(ld(b,dev));value=semantic_loss(o,t);assert torch.isfinite(value)
    value.backward();assert all(p.grad is None for n,p in m.named_parameters() if not n.startswith('semantic.'))
    torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),1.,error_if_nonfinite=True);opt.step();assert digest(m)==before;memory()
    write(run/'gpu_preflight.json',{'status':'PASS','utc':utc(),'device':str(dev),'discarded_updates':1,'head_forward_images':len(b),'encoder_forwards':0,
        'frozen_unchanged':True,'initialization_discarded':True,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()});print('C HEAD PREFLIGHT PASS device='+str(dev),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','train']);p.add_argument('--run',required=True);p.add_argument('--arm');a=p.parse_args()
    if a.stage=='preflight':preflight(a.run)
    else:train(a.run,a.arm)
