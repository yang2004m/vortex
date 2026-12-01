"""Manual, serial semantic-head experiment. No resume, no real-box training."""
import argparse,copy,hashlib,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from common import ROOT,OLD,PRIOR,read,write,append,sha,utc,binding,verify,budget
from network import Model
from semantic import loss,region_logits,freeze_semantic_only
from metrics import classification,evaluate,map_boxes,matching,iou
from vendor.runtime_original import seed,cuda,memory

def frozen_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        if k.startswith('semantic.'):continue
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def data(run):
    p=read(Path(run)/'inputs.json')['crop_manifest'];return read(p)['rows']

class Loader:
    def __init__(self,run):self.run=Path(run);self.store={};self.order=[];self.bindings={}
    def load(self,paths,dev):
        arr=[]
        for p in paths:
            p=str(p)
            if p not in self.store:
                a=np.load(p,allow_pickle=False)
                assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all(),p
                s=sha(p)
                if p in self.bindings:assert s==self.bindings[p],'Feature changed '+p
                self.bindings[p]=s;self.store[p]=a;self.order.append(p)
                if len(self.order)>192:del self.store[self.order.pop(0)]
            arr.append(self.store[p])
        return torch.from_numpy(np.stack(arr)).to(device=dev,dtype=torch.float32)
    def crops(self,rows,dev):return self.load([self.run/'crop_cache'/f"{r['id']}.npy" for r in rows],dev)
    def full(self,rows,dev):return self.load([r['source_feature'] for r in rows],dev)
    def originals(self,rows,dev,real=False):
        return self.load([OLD/'cache/real'/f"{r['id']}_v0.npy" if real else r['feature'] for r in rows],dev)

def model_load(dev):
    m=Model('H').to(dev)
    cp=torch.load(PRIOR/'H/real_best.pt',map_location='cpu',weights_only=False)
    m.load_state_dict(cp['model'],strict=True);freeze_semantic_only(m);return m

def save_checkpoint(p,m,opt,state):
    t=Path(p).with_suffix('.tmp');torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),
        'state':copy.deepcopy(state),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},t);os.replace(t,p)

def extract(run):
    from vendor.models import QwenEncoder
    run=Path(run);verify(read(run/'source_binding.json'));c=read(ROOT/'config.json');rows=data(run)
    out=run/'crop_cache';out.mkdir(exist_ok=False);dev=cuda();seed(c['seed']);start=time.time()
    enc=QwenEncoder(c['model_path'],dev)
    reference=read(ROOT.parent/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/qwen/encoder_receipt.json')
    assert enc.receipt['loaded_vision_tensor_sha256']==reference['loaded_vision_tensor_sha256']
    write(run/'encoder_receipt.json',enc.receipt);j=run/'encoder_journal.jsonl';count=0;bound={}
    for st in range(0,len(rows),4):
        budget(run,start);batch=rows[st:st+4];ims=[]
        for r in batch:
            assert sha(r['image'])==r['image_sha256'];im=Image.open(r['image']).convert('RGB');assert im.size==(440,440);ims.append(im)
        append(j,{'event':'forward_started','images':len(batch),'completed_before':count})
        with torch.no_grad():fs=enc.encode(ims,448).cpu().numpy().astype('float16')
        memory()
        for r,f in zip(batch,fs):
            assert f.shape==(2560,14,14) and np.isfinite(f).all();p=out/f"{r['id']}.npy";np.save(p,f,allow_pickle=False);bound[str(p)]=sha(p)
        count+=len(batch);append(j,{'event':'forward_completed','images':len(batch),'completed_total':count})
        if count%80==0:
            print(f'ENCODER {count}/{len(rows)}',flush=True)
            if sum(p.stat().st_size for p in out.glob('*.npy'))>c['cache_gib']*1024**3:raise RuntimeError('Crop cache budget exceeded')
    write(run/'cache_receipt.json',{'status':'PASS','image_forwards':count,'updates':0,'bindings':bound,
        'actual_image_crops_reencoded':True,'feature_crops_substituted':False,'encoder_sha256':enc.receipt['loaded_vision_tensor_sha256'],
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
    append(j,{'event':'worker_exit','exit_code':0,'image_forwards':count,'updates':0})

@torch.no_grad()
def crop_eval(m,rows,ld,dev):
    scores=[];labels=[];ce=0.;n=0
    m.eval()
    for st in range(0,len(rows),16):
        b=rows[st:st+16];o=m(ld.crops(b,dev),valid_override=torch.ones(196,dtype=torch.bool,device=dev))
        logits=o['semantic_logits'];y=torch.tensor([r['label'] for r in b],device=dev)
        ce+=float(F.cross_entropy(logits,y,reduction='sum'));n+=len(b);scores.extend((logits[:,1]-logits[:,0]).cpu().tolist());labels.extend(y.cpu().tolist())
    return {'classification':classification(scores,labels),'ce':ce/n,'images':n,'scores':scores,'labels':labels}

@torch.no_grad()
def full_predict(m,rows,ld,dev,real=False):
    m.eval();out={k:[] for k in ['P','S','R','class_score']}
    for st in range(0,len(rows),16):
        o=m(ld.originals(rows[st:st+16],dev,real));memory()
        for k in out:out[k].append(o[k].cpu().numpy())
    return {k:np.concatenate(v)[:,0] if k!='class_score' else np.concatenate(v) for k,v in out.items()}

def save_full(out,name,rs,pred,threshold,real=False,known=False):
    np.savez_compressed(out/f'{name}_raw.npz',**pred)
    rec=[]
    for r,a in zip(rs,pred['R']):rec.append({'id':r['id'],'image':r['image'],'known_boxes':r.get('boxes',[]),'predictions':map_boxes(a,threshold),'label':r['label']})
    write(out/f'{name}_predictions.json',rec)
    metrics={'images':len(rs),'classification':classification(pred['class_score'],[r['label'] for r in rs]),'threshold':threshold}
    if not real:metrics['localization']=evaluate(pred['R'],rs,threshold)
    elif known:
        targets=sum(len(r.get('boxes',[])) for r in rs);found=0;ious=[]
        for r in rec:
            p=[z['xyxy'] for z in r['predictions']];g=r['known_boxes'];found+=matching(p,g)
            if g:ious.extend(iou(p,g).max(0).tolist() if p else [0.]*len(g))
        metrics.update(known_targets=targets,known_matches=found,known_recall=found/max(1,targets),
            known_mean_best_iou=float(np.mean(ious)) if ious else None,
            boxes_output_on_registered_negative_images=sum(len(r['predictions']) for r in rec if r['label']==0),
            localization_f1=None,limitation='Potentially incomplete real boxes; development diagnostic only; unmatched boxes are not declared FP')
    else:metrics.update(localization_f1=None,limitation='Real image-level labels only; no localization metric')
    for key in ['P','S','R']:metrics[f'{key}_mean']=float(pred[key].mean())
    write(out/f'{name}_metrics.json',metrics);return metrics

def final_evaluation(run,out,m,ld,dev,rows,counts):
    c=read(ROOT/'config.json');src=read(OLD/'data/reuse_01/synthetic.json')['rows'];real=read(OLD/'data/reuse_01/real.json')
    val=[r for r in src if r['split']=='validation'];pred=full_predict(m,val,ld,dev);counts['evaluation_full_head_images']+=len(val)
    candidates=[evaluate(pred['R'],val,t) for t in c['thresholds']];selected=max(candidates,key=lambda r:(r['f1'],r['threshold']))['threshold']
    write(out/'threshold_selection.json',{'threshold':selected,'source_validation':candidates,'real_boxes_used':False,'fixed_threshold':.5})
    for sp in ['validation','test']:
        cr=[r for r in rows if r['split']==sp];res=crop_eval(m,cr,ld,dev);counts['evaluation_crop_head_images']+=len(cr);write(out/f'crop_{sp}.json',res)
    for name,rs,real_flag,known in [('synthetic_test',[r for r in src if r['split']=='test'],False,False),
        ('real_known',real['known_box_development'],True,True),('real_unboxed',[r for r in real['rows'] if r['split']=='test_unboxed'],True,False)]:
        pp=full_predict(m,rs,ld,dev,real_flag);counts['evaluation_full_head_images']+=len(rs)
        save_full(out,name,rs,pp,selected,real_flag,known)
        # A shared fixed threshold is reported alongside each validation-selected threshold.
        met=save_full(out,name+'_fixed05',rs,pp,.5,real_flag,known)
        if name=='synthetic_test':
            # Test frozen P equality against the same-run baseline before claiming isolation.
            if (Path(run)/'baseline/synthetic_test_raw.npz').exists():
                base=np.load(Path(run)/'baseline/synthetic_test_raw.npz')['P'];assert np.array_equal(base,pp['P']),'Frozen P changed'
    return selected

def train(run,arm):
    run=Path(run);verify(read(run/'source_binding.json'));out=run/arm;out.mkdir(exist_ok=False)
    assert read(run/'cache_receipt.json')['status']=='PASS';c=read(ROOT/'config.json');dev=cuda();seed(c['seed'])
    rows=data(run);ld=Loader(run);m=model_load(dev);before=frozen_digest(m);init_sem={k:v.detach().clone() for k,v in m.semantic.state_dict().items()}
    counts={'attempts_started':0,'attempts_completed':0,'optimization_updates':0,'amp_skips':0,
        'train_crop_head_images':0,'train_full_head_images':0,'evaluation_crop_head_images':0,'evaluation_full_head_images':0,'new_encoder_forwards':0}
    state={'arm':arm,'epoch':0,'updates':0,'best_macro_f1':-1.,'best_ce':None};started=time.time();j=out/'journal.jsonl'
    trainrows=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    y=np.array([r['label'] for r in trainrows]);freq=np.bincount(y,minlength=2);assert np.all(freq>0)
    weights=torch.tensor(len(y)/(2*freq),dtype=torch.float32,device=dev)
    opt=torch.optim.AdamW(m.semantic.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    write(out/'initialization.json',{'checkpoint':str(PRIOR/'H/real_best.pt'),'checkpoint_sha256':sha(PRIOR/'H/real_best.pt'),
        'frozen_state_sha256':before,'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),
        'weights':weights.cpu().tolist(),'baseline':'prior H real-validation-CE selected checkpoint','qwen_encoder_frozen':True})
    history=[];rng=np.random.default_rng(c['sampling_seed']);orderhash=hashlib.sha256()
    append(j,{'event':'run_start','arm':arm,'counts':counts})
    try:
        if arm=='baseline':
            threshold=final_evaluation(run,out,m,ld,dev,rows,counts);state['threshold']=threshold
        else:
            total=c['epochs']*math.ceil(len(trainrows)/c['batch_size'])
            for epoch in range(1,c['epochs']+1):
                state['epoch']=epoch;order=rng.permutation(len(trainrows));sumloss=0.;batches=0
                for st in range(0,len(order),c['batch_size']):
                    budget(run,started);b=[trainrows[i] for i in order[st:st+c['batch_size']]]
                    counts['attempts_started']+=1;append(j,{'event':'batch_started','attempt':counts['attempts_started'],'epoch':epoch,'ids':[r['id'] for r in b]})
                    orderhash.update(('|'.join(r['id'] for r in b)+'\n').encode());step=counts['optimization_updates']
                    lr=c['learning_rate']*(.1+.9*.5*(1+math.cos(math.pi*step/max(1,total-1))))
                    opt.param_groups[0]['lr']=lr;m.train();opt.zero_grad(set_to_none=True)
                    value,parts=loss(m,ld.crops(b,dev),ld.full(b,dev),b,weights,arm=='crop_aligned')
                    counts['train_crop_head_images']+=len(b);counts['train_full_head_images']+=len(b)
                    if not torch.isfinite(value):raise RuntimeError('Nonfinite objective; no automatic replay')
                    value.backward();grad=torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),1.,error_if_nonfinite=True)
                    opt.step();counts['optimization_updates']+=1;counts['attempts_completed']+=1;state['updates']=counts['optimization_updates']
                    sumloss+=float(value.detach());batches+=1
                    append(j,{'event':'update_completed','epoch':epoch,'updates':state['updates'],'loss':float(value.detach()),'parts':parts,'learning_rate':lr,'gradient_norm':float(grad),'counts':counts.copy()})
                    memory()
                res=crop_eval(m,val,ld,dev);counts['evaluation_crop_head_images']+=len(val);mf=res['classification']['macro_f1'];ce=res['ce']
                rec={'epoch':epoch,'updates':state['updates'],'loss':sumloss/batches,'learning_rate':lr,'validation':{k:v for k,v in res.items() if k not in ['scores','labels']}}
                history.append(rec)
                if mf>state['best_macro_f1'] or (mf==state['best_macro_f1'] and ce<state['best_ce']):
                    state.update(best_macro_f1=mf,best_ce=ce,best_epoch=epoch);save_checkpoint(out/'best.pt',m,opt,state)
                save_checkpoint(out/'final.pt',m,opt,state);write(out/'history.json',history);append(j,{'event':'epoch_completed',**rec,'counts':counts.copy()})
                print(f'{arm} EPOCH {epoch}/{c["epochs"]} updates={state["updates"]} crop_macroF1={mf:.4f}',flush=True)
            assert frozen_digest(m)==before,'Nonsemantic state changed'
            assert any(not torch.equal(v,init_sem[k]) for k,v in m.semantic.state_dict().items()),'No semantic change'
            cp=torch.load(out/'best.pt',map_location=dev,weights_only=False);m.load_state_dict(cp['model']);state['selected_epoch']=cp['state']['best_epoch']
            threshold=final_evaluation(run,out,m,ld,dev,rows,counts);state['threshold']=threshold
        assert frozen_digest(m)==before
        verify(read(run/'source_binding.json'))
        write(out/'feature_bindings.json',ld.bindings)
        write(out/'summary.json',{'status':'completed','state':state,'counts':counts,'sample_order_sha256':orderhash.hexdigest(),
            'frozen_before':before,'frozen_after':frozen_digest(m),'trainable_parameters':1154,'qwen_updates':0,
            'new_real_training':0,'real_boxes_used_in_loss_or_selection':False,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
        append(j,{'event':'worker_exit','exit_code':0,'counts':counts.copy()})
    except BaseException as e:
        write(out/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc(),'state':state,'counts':counts,'utc':utc()})
        save_checkpoint(out/'interrupted.pt',m,opt,state);append(j,{'event':'worker_exit','exit_code':1,'counts':counts.copy()});raise

def preflight(run):
    run=Path(run);verify(read(run/'source_binding.json'));dev=cuda();seed(read(ROOT/'config.json')['seed']);ld=Loader(run)
    rows=data(run);tr=[r for r in rows if r['split']=='train'];b=[next(r for r in tr if r['label']==k) for k in [0,1]]
    receipt={'status':'PENDING','discarded_updates':0,'head_crop_forwards':0,'head_full_forwards':0,'encoder_forwards':0}
    for aligned in [False,True]:
        m=model_load(dev);before=frozen_digest(m);opt=torch.optim.AdamW(m.semantic.parameters(),lr=.0001)
        x=ld.crops(b,dev);f=ld.full(b,dev);v,_=loss(m,x,f,b,torch.ones(2,device=dev),aligned)
        receipt['head_crop_forwards']+=len(b);receipt['head_full_forwards']+=len(b)
        assert torch.isfinite(v);v.backward();torch.nn.utils.clip_grad_norm_(m.semantic.parameters(),1.,error_if_nonfinite=True);opt.step();receipt['discarded_updates']+=1
        assert frozen_digest(m)==before;assert all(p.grad is None for n,p in m.named_parameters() if not n.startswith('semantic.'))
        memory()
    receipt.update(status='PASS',peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),formal_initialization_unchanged=True)
    write(run/'gpu_preflight.json',receipt);print('GPU PREFLIGHT PASS; 2 discarded head updates',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','preflight','train']);p.add_argument('--run',required=True);p.add_argument('--arm');a=p.parse_args()
    if a.stage=='extract':extract(a.run)
    elif a.stage=='preflight':preflight(a.run)
    else:
        assert a.arm in ['baseline','crop_only','crop_aligned'];train(a.run,a.arm)
