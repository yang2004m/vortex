import argparse,os,time,copy,math,random,hashlib,json,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,OLD,read,write,append,sha,utc,verify,budget
from network import Model
from spatial import Targets
from losses import source_loss,real_loss
from geometry import dense_boxes_v1
from metrics import classification
from detection import decode,evaluate
from runtime import cuda,seed,memory
class Loader:
    def __init__(self):
        self.expected={str(Path(p).resolve()):h for p,h in {**read(ROOT/'data/input_binding.json'),**read(ROOT/'data/real_feature_binding.json')}.items()};self.store={};self.queue=[];self.seen={}
    def __call__(self,rows,dev,real=False,view=0):
        arrays=[]
        for r in rows:
            p=str((OLD/'cache/real'/f"{r['id']}_v{view}.npy" if real else Path(r['feature'])).resolve())
            if p not in self.store:
                assert p in self.expected and sha(p)==self.expected[p],'Changed feature '+p
                a=np.load(p,allow_pickle=False);assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
                self.store[p]=a;self.queue.append(p);self.seen[p]=self.expected[p]
                if len(self.queue)>256:del self.store[self.queue.pop(0)]
            arrays.append(self.store[p])
        return torch.from_numpy(np.stack(arrays)).to(device=dev,dtype=torch.float32)
def checkpoint(path,m,opt,state,counts,c):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'state':copy.deepcopy(state),'counts':copy.deepcopy(counts),'config':c,
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else []},tmp);os.replace(tmp,path)
@torch.no_grad()
def predict(m,rows,ld,dev,real=False):
    m.eval();out={k:[] for k in ['P','O','boxes','class_score','presence_score','delta_ratio']}
    for st in range(0,len(rows),16):
        o=m(ld(rows[st:st+16],dev,real));x={'P':o['P'],'O':o['objectness'].sigmoid()[:,0],'boxes':dense_boxes_v1(o['boxes']),**{k:o[k] for k in ['class_score','presence_score','delta_ratio']}}
        for k,v in x.items():out[k].append(v.cpu().numpy())
        if dev.type=='cuda':memory()
    return {k:np.concatenate(v) for k,v in out.items()}
def source_validation(m,rows,ld,dev,c,counts):
    p=predict(m,rows,ld,dev);counts['evaluation_head_images']+=len(rows);candidates=[]
    for t in c['score_thresholds']:candidates.append({'threshold':t,**evaluate(decode(p['O'],p['boxes'],t,c),rows)})
    best=max(candidates,key=lambda x:(x['f1'],x['threshold']));return best,candidates
def real_validation(m,rows,ld,dev,c,counts):
    p=predict(m,rows,ld,dev,True);counts['evaluation_head_images']+=len(rows);y=torch.tensor([r['label'] for r in rows],dtype=torch.float32)
    cl=float(F.binary_cross_entropy_with_logits(torch.from_numpy(p['class_score']),y));mil=float(F.binary_cross_entropy_with_logits(torch.from_numpy(p['presence_score']),y))
    return {'selection_loss':cl+c['real_presence_weight']*mil,'image_bce':cl,'presence_bce':mil,'classification':classification(p['class_score'],y.numpy())}
def evaluate_sets(out,prefix,m,ld,dev,c,source,real,threshold,counts):
    for name,rows,isreal,known in [('synthetic_test',[r for r in source if r['split']=='test'],False,False),('real_known',real['known_box_development'],True,True),('real_unboxed',[r for r in real['rows'] if r['split']=='test_unboxed'],True,False)]:
        p=predict(m,rows,ld,dev,isreal);counts['evaluation_head_images']+=len(rows);boxes=decode(p['O'],p['boxes'],threshold,c)
        np.savez_compressed(out/f'{prefix}_{name}_raw.npz',**p)
        rec=[{'id':r['id'],'image':r['image'],'label':r['label'],'known_boxes':r.get('boxes',[]),'predictions':b} for r,b in zip(rows,boxes)]
        write(out/f'{prefix}_{name}_predictions.json',rec);met={'images':len(rows),'threshold':threshold,'classification':classification(p['class_score'],[r['label'] for r in rows]),'mean_delta_ratio':float(p['delta_ratio'].mean())}
        if not isreal:met['localization']=evaluate(boxes,rows)
        elif known:met.update(evaluate(boxes,rows,True))
        else:met.update(localization_f1=None,limitation='No complete localization ground truth')
        write(out/f'{prefix}_{name}_metrics.json',met)
def train(run,arm,dev=None,fixture=False):
    run=Path(run);c=read(ROOT/'config.json');verify(read(run/'source_binding.json'));out=run/arm;out.mkdir(exist_ok=False);dev=dev or cuda();seed(c['seed'])
    m=Model(arm,c).to(dev);ld=Loader();tc=Targets(c);data=read(ROOT/'data/training.json');source=read(ROOT/'data/source.json')['rows'];real=read(ROOT/'data/real.json');plan=read(ROOT/'data/schedule.json')
    sv=[r for r in source if r['split']=='validation'];rv=[r for r in real['rows'] if r['split']=='validation'];history=[];j=out/'journal.jsonl';orderhash=hashlib.sha256();started=time.time()
    counts={'attempts_started':0,'attempts_completed':0,'optimization_updates':0,'amp_skips':0,'source_updates':0,'real_updates':0,'source_training_head_images':0,'real_training_head_images':0,'evaluation_head_images':0,'encoder_forwards':0}
    state={'phase':'source','epoch':0,'updates':0,'source_selected_epoch':None,'real_selected_epoch':0,'source_best_f1':-1.,'best_real_selection_loss':None,'threshold':None}
    opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate_source'],weight_decay=c['weight_decay']);initial={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    write(out/'initialization.json',{'arm':arm,'seed':c['init_seed'],'parameters':sum(p.numel() for p in m.parameters()),'qwen_frozen_feature_cache':True,'old_head_checkpoint_loaded':False,'S_branch_exists':False})
    append(j,{'event':'run_start','pid':os.getpid(),'arm':arm,'counts':counts.copy()})
    try:
        for phase,epochs in [('source',c['source_epochs']),('real',c['real_epochs'])]:
            phaseplan=[s for s in plan if s['phase']==phase];expected=c[phase+'_updates'];assert len(phaseplan)==expected;number=0
            if phase=='real':
                cp=torch.load(out/'source_best.pt',map_location=dev,weights_only=False);m.load_state_dict(cp['model'],strict=True)
                opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate_real'],weight_decay=c['weight_decay'])
                vr=real_validation(m,rv,ld,dev,c,counts);state.update(phase='real',epoch=0,best_real_selection_loss=vr['selection_loss'],real_selected_epoch=0)
                history.append({'phase':'real','epoch':0,'updates':state['updates'],'real_validation':vr});checkpoint(out/'real_best.pt',m,opt,state,counts,c)
            for epoch in range(1,epochs+1):
                state.update(phase=phase,epoch=epoch);parts={};nb=0
                for step in [s for s in phaseplan if s['epoch']==epoch]:
                    budget(run,started);ss=[data['source'][i] for i in step['source_indices']];rr=[data['real'][i] for i in step.get('real_indices',[])]
                    ids={'source':[r['id'] for r in ss],'real':[r['id'] for r in rr]};orderhash.update((phase+'|'+str(epoch)+'|'+json.dumps(ids,sort_keys=True)+'\n').encode())
                    counts['attempts_started']+=1;append(j,{'event':'batch_started','phase':phase,'epoch':epoch,'attempt':counts['attempts_started'],'ids':ids})
                    base=c['learning_rate_source' if phase=='source' else 'learning_rate_real'];progress=number/max(1,expected-1);lr=base*(c['lr_floor_factor']+(1-c['lr_floor_factor'])*.5*(1+math.cos(math.pi*progress)))
                    opt.param_groups[0]['lr']=lr;m.train();opt.zero_grad(set_to_none=True);counts['source_training_head_images']+=len(ss)
                    osyn=m(ld(ss,dev));loss,values=source_loss(osyn,ss,tc,c)
                    if rr:
                        assert all('boxes' not in r for r in rr);f0=ld(rr,dev,True,0);f1=ld(rr,dev,True,1);counts['real_training_head_images']+=2*len(rr)
                        o=m(torch.cat([f0,f1]));rl,rp=real_loss(o,rr+rr,c);loss=loss+rl;values.update(rp)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; no hidden replay')
                    loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),c['gradient_clip'],error_if_nonfinite=True);opt.step()
                    number+=1;nb+=1;state['updates']+=1;counts['optimization_updates']+=1;counts['attempts_completed']+=1;counts[phase+'_updates']+=1
                    for k,v in values.items():parts[k]=parts.get(k,0)+v
                    append(j,{'event':'update_completed','phase':phase,'epoch':epoch,'updates':state['updates'],'loss':float(loss.detach()),'parts':values,'gradient_norm':float(gn),'learning_rate':lr,'counts':counts.copy()})
                    if dev.type=='cuda':memory()
                best,allvals=source_validation(m,sv,ld,dev,c,counts)
                rec={'phase':phase,'epoch':epoch,'updates':state['updates'],'loss_parts':{k:v/nb for k,v in parts.items()},'synthetic_validation':best,'synthetic_threshold_sweep':allvals,'learning_rate':lr}
                if phase=='source':
                    if (best['f1'],best['threshold'])>(state['source_best_f1'],state['threshold'] if state['threshold'] is not None else -1):
                        state.update(source_best_f1=best['f1'],threshold=best['threshold'],source_selected_epoch=epoch);checkpoint(out/'source_best.pt',m,opt,state,counts,c)
                    checkpoint(out/'source_final.pt',m,opt,state,counts,c)
                else:
                    vr=real_validation(m,rv,ld,dev,c,counts);rec['real_validation']=vr
                    if vr['selection_loss']<state['best_real_selection_loss']:
                        state.update(best_real_selection_loss=vr['selection_loss'],real_selected_epoch=epoch);checkpoint(out/'real_best.pt',m,opt,state,counts,c)
                    checkpoint(out/'real_final.pt',m,opt,state,counts,c)
                history.append(rec);write(out/'history.json',history);append(j,{'event':'epoch_completed',**rec,'state':state.copy(),'counts':counts.copy()})
                print(f'{arm} {phase} {epoch}/{epochs} updates={state["updates"]} synthetic_val_boxF1={best["f1"]:.4f} threshold_fixed={state["threshold"]}',flush=True)
        assert state['updates']==c['source_updates']+c['real_updates']
        for prefix,name in [('source','source_best.pt'),('selected','real_best.pt'),('final','real_final.pt')]:
            cp=torch.load(out/name,map_location=dev,weights_only=False);m.load_state_dict(cp['model'],strict=True);evaluate_sets(out,prefix,m,ld,dev,c,source,real,state['threshold'],counts)
        assert any(not torch.equal(v,m.state_dict()[k].detach().cpu()) for k,v in initial.items()),'No model change'
        verify(read(run/'source_binding.json'));write(out/'feature_bindings.json',ld.seen)
        write(out/'summary.json',{'status':'completed','state':state,'counts':counts,'sample_order_sha256':orderhash.hexdigest(),'schedule_sha256':sha(ROOT/'data/schedule.json'),
            'parameters':sum(p.numel() for p in m.parameters()),'S_branch_exists':False,'real_boxes_used_in_loss_or_selection':False,'qwen_encoder_forwards':0,'fixture_only':fixture,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0})
        append(j,{'event':'worker_exit','exit_code':0,'counts':counts.copy()})
    except BaseException as e:
        write(out/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'state':state,'counts':counts});checkpoint(out/'interrupted.pt',m,opt,state,counts,c)
        append(j,{'event':'worker_exit','exit_code':1,'counts':counts.copy()});raise
def preflight(run,dev=None):
    run=Path(run);dev=dev or cuda();c=read(ROOT/'config.json');data=read(ROOT/'data/training.json');ld=Loader();tc=Targets(c);details=[]
    ss=[next(r for r in data['source'] if r['label']==lab) for lab in [0,1]];rr=[next(r for r in data['real'] if r['label']==lab) for lab in [0,1]]
    for arm in c['arms']:
        seed(c['seed']);m=Model(arm,c).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate_source']);a=m(ld(ss,dev));loss,parts=source_loss(a,ss,tc,c)
        b=m(torch.cat([ld(rr,dev,True,0),ld(rr,dev,True,1)]));rl,rp=real_loss(b,rr+rr,c);loss=loss+rl;assert torch.isfinite(loss);loss.backward()
        for name in ['objectness.weight','box.weight','classifier.1.weight']:assert m.state_dict()[name].isfinite().all() and dict(m.named_parameters())[name].grad is not None
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();details.append({'arm':arm,'loss':float(loss.detach()),'parameters':sum(p.numel() for p in m.parameters())})
        if dev.type=='cuda':memory()
    write(run/'gpu_preflight.json',{'status':'PASS','utc':utc(),'device':str(dev),'discarded_updates':2,'head_forward_images':12,'encoder_forwards':0,'details':details});print('NO-S PREFLIGHT PASS '+str(dev),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['preflight','train']);p.add_argument('--run',required=True);p.add_argument('--arm');a=p.parse_args()
    if a.stage=='preflight':preflight(a.run)
    else:train(a.run,a.arm)
