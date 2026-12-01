"""Serial four-arm source and image-level-target experiment. No automatic resume/replay."""
import os,time,math,random,traceback,argparse,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT,read,write,sha,append,utc,budget,verify_binding
from network import Model,valid_grid
from losses import source_loss,image_loss
from metrics import evaluate,classification,map_boxes,iou,matching
from runtime import cuda,seed,memory
from model_v1 import decode,dense_boxes_v1
from inputs import PRIOR

class Loader:
    def __init__(self):self.store={};self.order=[]
    def __call__(self,rows,device,real=False,view=0):
        arrays=[]
        for r in rows:
            p=str(ROOT/'cache/real'/f"{r['id']}_v{view}.npy") if real else r['feature']
            if p not in self.store:
                a=np.load(p,allow_pickle=False);assert a.shape==(2560,14,14) and a.dtype==np.float16
                self.store[p]=a;self.order.append(p)
                if len(self.order)>384:del self.store[self.order.pop(0)]
            arrays.append(self.store[p])
        return torch.from_numpy(np.stack(arrays)).to(device=device,dtype=torch.float32)

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def checkpoint(path,model,opt,state):
    temp=path.with_suffix('.tmp')
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'state':dict(state),
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all(),'config':read(ROOT/'config.json')},temp);os.replace(temp,path)

@torch.no_grad()
def predict(model,rs,loader,dev,real=False):
    model.eval();maps=[];ps=[];ss=[];attention=[];obj=[];raw=[];scores=[];geom=[]
    for i in range(0,len(rs),16):
        out=model(loader(rs[i:i+16],dev,real=real));memory()
        for key,dest in [('R',maps),('P',ps),('S',ss),('attention',attention),('objectness',obj),('boxes',raw)]:dest.append(out[key].cpu().numpy())
        scores.extend(out['class_score'].cpu().tolist());geom.extend(decode(out['objectness'],out['boxes'],'v1'))
    return {'R':np.concatenate(maps)[:,0],'P':np.concatenate(ps)[:,0],'S':np.concatenate(ss)[:,0],
        'attention':np.concatenate(attention)[:,0],'objectness_logits':np.concatenate(obj),'raw_boxes':np.concatenate(raw),
        'class_scores':np.asarray(scores,dtype='float32'),'geometry':geom}

def save_predictions(out,name,rs,pred,threshold,real=False,known=False):
    np.savez_compressed(out/f'{name}_raw.npz',**{k:v for k,v in pred.items() if k!='geometry'})
    records=[]
    for r,a,p,s,geom in zip(rs,pred['R'],pred['P'],pred['class_scores'],pred['geometry']):
        records.append({'id':r['id'],'image':r['image'],'ground_truth':r.get('boxes',[]),'annotation':r.get('annotation',r.get('annotation_scope')),
            'predictions':map_boxes(a,threshold),'geometry_prediction':geom,'class_score':float(s),
            'label':r.get('label',int(r.get('present',False))),'group':r.get('date',r.get('parent_group_id'))})
    write(out/f'{name}_predictions.json',records)
    labels=[r.get('label',int(r.get('present',False))) for r in rs]
    metrics={'classification':classification(pred['class_scores'],labels),'threshold':threshold,'images':len(rs)}
    if not real:metrics['localization']=evaluate(pred['R'],rs,threshold)
    elif known:
        targets=sum(len(r['boxes']) for r in rs);found=0;ious=[]
        for rec in records:
            p=[p['xyxy'] for p in rec['predictions']];g=rec['ground_truth'];found+=matching(p,g)
            if g:ious.extend(iou(p,g).max(0).tolist() if p else [0.]*len(g))
        metrics.update(localization_f1=None,known_targets=targets,known_matches=found,known_recall=found/max(1,targets),
            known_mean_best_iou=float(np.mean(ious)) if ious else None,
            limitation='development, known potentially incomplete boxes; no conventional FP/F1')
    else:metrics.update(localization_f1=None,limitation='no localization ground truth')
    write(out/f'{name}_metrics.json',metrics);return metrics

def train(run,arm):
    run=Path(run);out=run/arm;out.mkdir(exist_ok=False);c=read(ROOT/'config.json');verify_binding(read(run/'source_binding.json'))
    dev=cuda();seed(c['seed']);loader=Loader();source=read(ROOT/'data/reuse_01/synthetic.json')['rows'];byid={r['id']:r for r in source}
    sr={s:[r for r in source if r['split']==s] for s in ['train','validation','test']}
    realdata=read(ROOT/'data/reuse_01/real.json');rr={s:[r for r in realdata['rows'] if r['split']==s] for s in ['train','validation','test_unboxed']}
    model=Model(arm,c['epsilon'],c['init_seed']).to(dev)
    prior=torch.load(PRIOR/'best.pt',map_location='cpu',weights_only=False);model.geom.load_state_dict(prior['head'],strict=True)
    init=digest(model);old_ids={id(p) for p in model.geom.parameters()}
    params=[{'params':[p for p in model.parameters() if id(p) not in old_ids],'lr':c['lr_new'],'name':'new'},
        {'params':model.geom.parameters(),'lr':c['lr_source_old'],'name':'inherited'}]
    opt=torch.optim.AdamW(params,weight_decay=c['weight_decay'])
    counts={'source_head_forward_images':0,'real_train_head_forward_images':0,'evaluation_head_forward_images':0,
        'formal_optimization_updates':0,'batch_attempts_started':0,'batch_attempts_completed':0,'amp_skips':0,'new_encoder_forward_images':0}
    state={'arm':arm,'updates':0,'phase':'source','epoch':0,'counts':counts,'best_source_f1':-1.,'threshold':.5,'best_real_ce':None}
    started=time.time();rng=np.random.default_rng(c['sampling_seed']);history=[];order_hash=hashlib.sha256();j=out/'journal.jsonl'
    write(out/'initialization.json',{'sha256':init,'prior_checkpoint_sha256':sha(PRIOR/'best.pt'),'prior_validation_selected_update':prior['state'].get('best_update'),
        'parameters':sum(p.numel() for p in model.parameters()),'new_synthetic_encoder_forwards':0,'qwen_frozen':True})
    def step_loss(rows,real=False,replay=None,progress=0.):
        if not real:
            pairs=[byid[r['pair_id']] for r in rows];batch=rows+pairs;outp=model(loader(batch,dev));counts['source_head_forward_images']+=len(batch)
            return source_loss(outp,batch,c,pair=arm=='SP')
        f0=loader(rows,dev,real=True,view=0);f1=loader(rows,dev,real=True,view=1)
        outp=model(torch.cat([f0,f1]));n=len(rows);labels=torch.tensor([r['label'] for r in rows]*2,device=dev)
        cls=image_loss(outp,labels);valid=valid_grid(dev)
        eq=(outp['R'][:n].flatten(1)[:,valid]-outp['R'][n:].flatten(1)[:,valid]).abs().mean()
        counts['real_train_head_forward_images']+=2*n
        sl,sp=step_loss(replay)
        weight=c['real_eq_max']*min(1.,progress/.2)
        return cls+sl+weight*eq,{'real_image_class':float(cls.detach()),'real_equivariance':float(eq.detach()),'eq_weight':weight,'source_replay':float(sl.detach())}
    def update(rows,phase,epoch,number,total,replay=None):
        budget(run,started,out);counts['batch_attempts_started']+=1;attempt=counts['batch_attempts_started']
        append(j,{'event':'batch_started','attempt':attempt,'phase':phase,'epoch':epoch,'ids':[r['id'] for r in rows],
            'source_replay_ids':[r['id'] for r in replay] if replay else []})
        for p in model.geom.parameters():p.requires_grad_(epoch>c['warmup_epochs'] if phase=='source' else epoch>2)
        progress=(number+1)/total;factor=min(1.,(number+1)/max(1,total*.03))*(.1+.9*.5*(1+math.cos(math.pi*progress)))
        opt.param_groups[0]['lr']=c['lr_new']*factor
        opt.param_groups[1]['lr']=(c['lr_source_old'] if phase=='source' else c['lr_real_old'])*factor
        model.train();opt.zero_grad(set_to_none=True);loss,parts=step_loss(rows,phase=='real',replay,progress)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective; no replay')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),c['gradient_clip'],error_if_nonfinite=True)
        opt.step();memory();state['updates']+=1;counts['formal_optimization_updates']+=1;counts['batch_attempts_completed']+=1
        order_hash.update(('|'.join(r['id'] for r in rows)+'\n').encode())
        if replay:order_hash.update(('|'.join(r['id'] for r in replay)+'\n').encode())
        append(j,{'event':'update_completed','attempt':attempt,'updates':state['updates'],'phase':phase,'epoch':epoch,
            'loss':float(loss.detach()),'parts':parts,'gradient_norm':float(grad),'learning_rates':[p['lr'] for p in opt.param_groups],
            'eta':float(model.eta_logit.sigmoid().detach()),'counts':counts.copy()})
    def validate_source(name):
        pred=predict(model,sr['validation'],loader,dev);counts['evaluation_head_forward_images']+=len(sr['validation'])
        metrics=[evaluate(pred['R'],sr['validation'],t) for t in c['map_thresholds']]
        best=max(metrics,key=lambda x:(x['f1'],x['threshold']));np.savez_compressed(out/f'{name}_raw.npz',R=pred['R'],class_scores=pred['class_scores'])
        return best,metrics
    try:
        append(j,{'event':'run_start','phase':'source','init':init,'started_unix':started})
        nb=math.ceil(len(sr['train'])/c['batch']);total=nb*c['source_epochs'];number=0
        for epoch in range(1,c['source_epochs']+1):
            state.update(phase='source',epoch=epoch);indices=rng.permutation(len(sr['train']))
            for st in range(0,len(indices),c['batch']):
                update([sr['train'][i] for i in indices[st:st+c['batch']]],'source',epoch,number,total);number+=1
            best,allmetrics=validate_source(f'source_val_e{epoch:02d}')
            rec={'phase':'source','epoch':epoch,'updates':state['updates'],'validation':best,'all_thresholds':allmetrics};history.append(rec)
            if best['f1']>state['best_source_f1']:
                state.update(best_source_f1=best['f1'],threshold=best['threshold'],best_source_epoch=epoch);checkpoint(out/'source_best.pt',model,opt,state)
            checkpoint(out/'source_final.pt',model,opt,state);write(out/'history.json',history);append(j,{'event':'epoch_completed',**rec,'counts':counts.copy()})
            print(f'{arm} SOURCE {epoch}/{c["source_epochs"]} updates={state["updates"]} valF1={best["f1"]:.4f}',flush=True)
        # All arms enter target adaptation from their source-validation-selected state.
        cp=torch.load(out/'source_best.pt',map_location=dev,weights_only=False);model.load_state_dict(cp['model']);state['threshold']=cp['state']['threshold']
        source_threshold=state['threshold']
        pred=predict(model,sr['test'],loader,dev);counts['evaluation_head_forward_images']+=len(sr['test'])
        save_predictions(out,'source_selected_test',sr['test'],pred,source_threshold)
        known=realdata['known_box_development'];pred=predict(model,known,loader,dev,real=True);counts['evaluation_head_forward_images']+=len(known)
        save_predictions(out,'real_before_adaptation',known,pred,source_threshold,real=True,known=True)
        # Fresh optimizer is a declared new stage, retaining model only, not a hidden resume.
        opt=torch.optim.AdamW(params,weight_decay=c['weight_decay'])
        nb=math.ceil(len(rr['train'])/c['real_batch']);total=nb*c['real_epochs'];number=0;replay_order=rng.permutation(len(sr['train']));ri=0
        for epoch in range(1,c['real_epochs']+1):
            state.update(phase='real',epoch=epoch);indices=rng.permutation(len(rr['train']))
            for st in range(0,len(indices),c['real_batch']):
                if ri+c['source_replay_batch']>len(replay_order):replay_order=rng.permutation(len(sr['train']));ri=0
                replay=[sr['train'][i] for i in replay_order[ri:ri+c['source_replay_batch']]];ri+=c['source_replay_batch']
                update([rr['train'][i] for i in indices[st:st+c['real_batch']]],'real',epoch,number,total,replay);number+=1
            best,allmetrics=validate_source(f'adapt_source_val_e{epoch:02d}')
            pred=predict(model,rr['validation'],loader,dev,real=True);counts['evaluation_head_forward_images']+=len(rr['validation'])
            labels=torch.tensor([r['label'] for r in rr['validation']],dtype=torch.float32)
            ce=float(F.binary_cross_entropy_with_logits(torch.from_numpy(pred['class_scores']),labels))
            rec={'phase':'real','epoch':epoch,'updates':state['updates'],'real_validation_image_ce':ce,
                'real_classification':classification(pred['class_scores'],labels.numpy()),'source_validation':best,'all_thresholds':allmetrics}
            history.append(rec)
            if state['best_real_ce'] is None or ce<state['best_real_ce']:
                state.update(best_real_ce=ce,best_real_epoch=epoch,threshold=best['threshold']);checkpoint(out/'real_best.pt',model,opt,state)
            checkpoint(out/'latest.pt',model,opt,state);write(out/'history.json',history);append(j,{'event':'epoch_completed',**rec,'counts':counts.copy()})
            print(f'{arm} REAL {epoch}/{c["real_epochs"]} updates={state["updates"]} valCE={ce:.4f} sourceF1={best["f1"]:.4f}',flush=True)
        final_digest=digest(model);final_threshold=best['threshold']
        for which in ['final','selected']:
            if which=='selected':
                cp=torch.load(out/'real_best.pt',map_location=dev,weights_only=False);model.load_state_dict(cp['model']);threshold=cp['state']['threshold']
            else:threshold=final_threshold
            for key,rows,real,known_flag in [('synthetic_test',sr['test'],False,False),('real_test_unboxed',rr['test_unboxed'],True,False),('real_known_development',known,True,True)]:
                pred=predict(model,rows,loader,dev,real);counts['evaluation_head_forward_images']+=len(rows)
                save_predictions(out,f'{which}_{key}',rows,pred,threshold,real,known_flag)
        write(out/'summary.json',{'status':'completed','arm':arm,'state':state,'counts':counts,'sample_order_sha256':order_hash.hexdigest(),
            'initial_model_sha256':init,'final_model_sha256':final_digest,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
            'new_encoder_forward_images':0,'amp':False,'automatic_resume':False,'real_boxes_used_in_loss':False,
            'source_split_limit':'3/1/1 human design parents; not independent shape expansion','localization_real_f1':None})
        append(j,{'event':'worker_exit','exit_code':0,'updates':state['updates'],'counts':counts.copy()})
    except BaseException as e:
        write(out/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc(),'state':state,'counts':counts,'utc':utc()})
        checkpoint(out/'interrupted.pt',model,opt,state);append(j,{'event':'worker_exit','exit_code':1,'counts':counts.copy()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--arm',required=True);a=p.parse_args();train(a.run,a.arm)
