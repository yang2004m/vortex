import argparse,collections,hashlib,os,random,time,traceback,gc
from pathlib import Path
import numpy as np,torch
from PIL import Image
from torchvision import transforms
from common import ROOT,read,write,append,verify,budget,state_digest,utc
from runtime import seed,cuda,memory
from network import Model

def transform(training):
    # Same gray/flip/jitter choices as original A; Qwen receives three identical gray channels.
    ops=[transforms.Resize((440,440)),transforms.Grayscale(num_output_channels=3)]
    if training:ops += [transforms.RandomHorizontalFlip(.5),transforms.ColorJitter(.2,.2,.2,.05)]
    return transforms.Compose(ops)

def images(rows,training):
    tf=transform(training);result=[]
    for r in rows:
        assert set(r)=={'id','image','image_sha256','label','split'}
        with Image.open(r['image']) as im:result.append(tf(im.convert('RGB')))
    return result

def encoder(dev,receipt_path):
    from vendor.models import QwenEncoder
    enc=QwenEncoder(read(ROOT/'config.json')['qwen_official_model'],dev)
    ref=read(ROOT/'data/official_encoder.json')
    assert enc.receipt['loaded_vision_tensor_sha256']==ref['loaded_vision_tensor_sha256']
    assert enc.receipt['preprocessor_sha256']==ref['preprocessor_sha256']
    assert not enc.vision.training and not any(p.requires_grad for p in enc.vision.parameters())
    write(receipt_path,enc.receipt);return enc

def weights(rows,dev):
    a=np.bincount([r['label'] for r in rows],minlength=2);assert (a>0).all()
    return torch.tensor(a.sum()/(2*a),device=dev,dtype=torch.float32)

def plan(rows,epoch,c):
    ix=np.random.default_rng(c['sampling_seed']+20000+epoch).permutation(len(rows));b=c['batch_size']
    return [[rows[int(i)] for i in ix[s:s+b]] for s in range(0,len(rows)-b+1,b)]

def loss_sum(logits,y,w):
    # Matches original weighted CE over an effective batch, despite micro accumulation.
    return torch.nn.functional.cross_entropy(logits,y,weight=w,reduction='sum')

def save(p,m,opt,scaler,epoch,counts,c,initial):
    p=Path(p);tmp=p.with_suffix('.tmp')
    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),
        'epoch':epoch,'counts':dict(counts),'config':c,'initial_state_sha256':initial,
        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all() if next(m.parameters()).is_cuda else []},tmp);os.replace(tmp,p)

@torch.no_grad()
def validation(m,enc,rows,dev,c,w,counts):
    m.eval();loss=0.;denom=0.;correct=0
    for s in range(0,len(rows),c['micro_batch']):
        rr=rows[s:s+c['micro_batch']];f=enc.encode(images(rr,False),448).float()
        counts['validation_encoder_images']+=len(rr);y=torch.tensor([r['label'] for r in rr],device=dev)
        o=m(f);z=o[0] if isinstance(o,tuple) else o
        loss+=float(loss_sum(z,y,w));denom+=float(w[y].sum());correct+=int((z.argmax(1)==y).sum())
    return {'classification_ce':loss/denom,'correct':correct,'images':len(rows),'accuracy':correct/len(rows)}

def train(run,dev=None,c_override=None,data_override=None,encoder_override=None):
    run=Path(run);out=run/'Qwen_PPCAM';out.mkdir(exist_ok=False);c=c_override or read(ROOT/'config.json')
    verify(read(run/'source_binding.json'));dev=dev or cuda();torch.set_num_threads(2)
    enc=encoder_override or encoder(dev,out/'official_encoder_receipt.json')
    seed(c['seed']);m=Model(c).to(dev);initial=state_digest(m);counts=collections.Counter();history=[];order=hashlib.sha256()
    rows=data_override or read(ROOT/'data/real.json');tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='validation']
    opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=c['epochs'])
    enabled=c['amp'] and dev.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=enabled);w=weights(tr,dev);started=time.time();epoch=0
    write(out/'initialization.json',{'utc':utc(),'trainable_parameters':sum(p.numel() for p in m.parameters()),'initial_state_sha256':initial,
        'fresh_seed':c['seed'],'historical_experiment_weights_loaded':False,'official_Qwen_frozen':True,
        'S_head_retained':True,'P_times_S_retained':True,'PPCAM_coupled_blocks_retained':8,'fixture_only':bool(c_override)})
    j=out/'journal.jsonl';append(j,{'event':'run_start','pid':os.getpid(),'counts':dict(counts)})
    try:
        for epoch in range(1,c['epochs']+1):
            seed(c['sampling_seed']+20000+epoch);batches=plan(tr,epoch,c);total=0.
            for bi,rr in enumerate(batches):
                budget(run,started);m.train();opt.zero_grad(set_to_none=True);counts['attempts_started']+=1
                order.update(('|'.join(r['id'] for r in rr)+'\n').encode());denom=w[torch.tensor([r['label'] for r in rr],device=dev)].sum()
                append(j,{'event':'batch_started','epoch':epoch,'batch':bi+1,'ids':[r['id'] for r in rr],'counts':dict(counts)})
                value=0.
                for s in range(0,len(rr),c['micro_batch']):
                    mr=rr[s:s+c['micro_batch']]
                    # Actual pixel augmentation before frozen online Qwen encoding. No feature-grid flips.
                    with torch.no_grad():f=enc.encode(images(mr,True),448).float()
                    counts['training_encoder_images']+=len(mr);y=torch.tensor([r['label'] for r in mr],device=dev)
                    with torch.autocast(device_type=dev.type,enabled=enabled):loss=loss_sum(m(f),y,w)/denom
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no hidden replay')
                    scaler.scale(loss).backward();value+=float(loss.detach());counts['training_task_head_images']+=len(mr)
                    del f,loss
                before=scaler.get_scale();scaler.step(opt);scaler.update();skip=enabled and scaler.get_scale()<before
                counts['amp_skips']+=int(skip);counts['optimization_updates']+=int(not skip);counts['attempts_completed']+=1;total+=value
                append(j,{'event':'amp_skipped' if skip else 'update_completed','epoch':epoch,'batch':bi+1,'classification_ce':value,'counts':dict(counts)})
                if counts['amp_skips']>c['max_amp_skips']:raise RuntimeError('AMP skip budget exceeded')
                if dev.type=='cuda':memory()
            val=validation(m,enc,va,dev,c,w,counts);lr=opt.param_groups[0]['lr'];sch.step()
            record={'epoch':epoch,'train_ce':total/len(batches),'validation':val,'learning_rate':lr,'counts':dict(counts)}
            history.append(record);write(out/'history.json',history);save(out/'latest.pt',m,opt,scaler,epoch,counts,c,initial)
            append(j,{'event':'epoch_completed',**record})
            print(f'Qwen PPCAM {epoch}/{c["epochs"]} valCE={val["classification_ce"]:.5f} updates={counts["optimization_updates"]} skips={counts["amp_skips"]}',flush=True)
        final=state_digest(m);assert final!=initial
        torch.save({'model':m.state_dict(),'epoch':epoch,'config':c,'counts':dict(counts),'initial_state_sha256':initial},out/'final.pt')
        write(out/'training_receipt.json',{'status':'PASS','utc':utc(),'counts':dict(counts),'initial_state_sha256':initial,'final_state_sha256':final,
            'real_order_sha256':order.hexdigest(),'official_encoder_frozen':True,'historical_head_weights_loaded':False,'boxes_masks_used':False,
            'S_P_coupling_preserved':True,'fixture_only':bool(c_override),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0})
        verify(read(run/'source_binding.json'));append(j,{'event':'worker_exit','exit_code':0,'counts':dict(counts)})
    except BaseException:
        write(out/'failure.json',{'utc':utc(),'epoch':epoch,'counts':dict(counts),'traceback':traceback.format_exc()})
        append(j,{'event':'worker_exit','exit_code':1,'counts':dict(counts)});raise

def preflight(run,dev=None):
    run=Path(run);c=read(ROOT/'config.json');dev=dev or cuda();torch.set_num_threads(2);seed(c['seed'])
    m=Model(c).to(dev);initial=state_digest(m);f=torch.randn(2,2560,14,14,device=dev)
    m.eval()
    with torch.no_grad():
        z,cam=m(f);zz,maps=m.maps(f)
        torch.testing.assert_close(z,zz,rtol=1e-5,atol=1e-6);torch.testing.assert_close(cam[:,1],maps['R'],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(maps['R'],(maps['P']*maps['S']).relu())
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4);m.train();loss=torch.nn.functional.cross_entropy(m(f),torch.tensor([0,1],device=dev));loss.backward()
    for name in ['ppcam.patch_embed.proj.weight','ppcam.head.weight','ppcam.blocks.0.attn_chan.qkv.weight']:
        g=dict(m.named_parameters())[name].grad;assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0
    opt.step();assert state_digest(m)!=initial
    official_forward=0;discarded_updates=1
    if dev.type=='cuda':
        del m,opt,f,z,zz,cam,maps,loss,g;gc.collect();torch.cuda.empty_cache()
        enc=encoder(dev,run/'preflight_official_encoder.json')
        rr=read(ROOT/'data/real.json')[:2];a=enc.encode(images(rr,False),448).float();assert a.shape==(2,2560,14,14) and torch.isfinite(a).all()
        m2=Model(c).to(dev).train();opt2=torch.optim.AdamW(m2.parameters(),lr=1e-4)
        joint=torch.nn.functional.cross_entropy(m2(a),torch.tensor([r['label'] for r in rr],device=dev))
        joint.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m2.parameters())
        opt2.step();official_forward=2;discarded_updates+=1;memory()
    write(run/('cpu_selftest.json' if dev.type=='cpu' else 'gpu_preflight.json'),{'status':'PASS','utc':utc(),'device':str(dev),
        'native_PPCAM_forward_vs_P_S_formula_parity':True,'bridge_S_channel_attention_gradients':True,'discarded_task_updates':discarded_updates,
        'official_encoder_forward_images':official_forward,'formal_updates':0,'historical_head_weights_loaded':False})
    print('QWEN INPUT PPCAM PREFLIGHT PASS '+str(dev),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','preflight','cpu_test']);p.add_argument('--run',required=True);a=p.parse_args()
    if a.stage=='train':train(a.run)
    else:preflight(a.run,torch.device('cpu') if a.stage=='cpu_test' else None)
