"""Post96 diagnostics only. Immutable training package; no optimizer or retry."""
import os,sys,json,time,hashlib,traceback,shutil,subprocess,math,collections
from pathlib import Path
import numpy as np
BASE=Path('/root/autodl-tmp/aurora_ablation_20261104')
PKG=BASE/'aurora_b_cloud'; OUT=BASE/'post96_diagnostics/run_20261105_145740'
sys.path.insert(0,str(PKG));sys.dont_write_bytecode=True
from common import read,write,sha,canonical,append,utc,state_digest
COUNTS=dict(new_optimizer_updates=0,new_head_images_started=0,new_head_images_completed=0,new_encoder_images_started=0,new_encoder_images_completed=0)
def event(name,**kw):append(OUT/'diagnostic_journal.jsonl',dict(event=name,counts=dict(COUNTS),**kw))
def guard():
    assert shutil.disk_usage(OUT).free>=20*1024**3,'disk below 20 GiB'
    used=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert used<4*1024**3,'post96 output exceeds 4 GiB'
def status(**tasks):
    p=OUT/'diagnostic_status.json';s=read(p);s['tasks'].update(tasks);s.update(utc=utc(),counts=dict(COUNTS),new_optimizer_updates=0)
    write(p,s);write(BASE/'post96_diagnostics/latest.json',s)
def quant(x):
    a=np.asarray(x,float)
    if not len(a):return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,min=float(a.min()),p05=float(np.quantile(a,.05)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))
def iou(p,g):
    p=np.asarray(p,float);g=np.asarray(g,float)
    inter=np.maximum(0,np.minimum(p[...,2:],g[...,2:])-np.maximum(p[...,:2],g[...,:2])).prod(-1)
    pa=np.maximum(0,p[...,2:]-p[...,:2]).prod(-1);ga=np.maximum(0,g[...,2:]-g[...,:2]).prod(-1)
    return inter/np.maximum(1e-9,pa+ga-inter)
def metrics(b,s,y,gt,threshold):
    exists=(s>=threshold)&(b[:,2]>b[:,0])&(b[:,3]>b[:,1]);pos=np.asarray(y,bool)
    v=np.where(exists,iou(b,gt),0);tp=int(((v>=.5)&pos).sum());fp=int(exists.sum())-tp;fn=int(pos.sum())-tp
    return dict(images=len(y),positive=int(pos.sum()),negative=int((~pos).sum()),empty=int((~exists).sum()),threshold=threshold,
        synthetic_positive_mean_iou=float(v[pos].mean()) if pos.any() else None,synthetic_positive_recall_iou05=tp/max(1,int(pos.sum())),
        synthetic_negative_box_rate=float(exists[~pos].mean()) if (~pos).any() else None,synthetic_tp=tp,synthetic_fp=fp,synthetic_fn=fn,
        synthetic_f1_iou05=2*tp/max(1,2*tp+fp+fn))
def geometry(b,s,exists):
    b=np.asarray(b,float).reshape(-1,4);s=np.asarray(s,float);e=np.asarray(exists,bool)
    z=b[e];wh=np.maximum(0,z[:,2:]-z[:,:2]);cc=(z[:,:2]+z[:,2:])/2
    return dict(images=len(b),boxes=int(e.sum()),empty=int((~e).sum()),score=quant(s[e]),
        center_x=quant(cc[:,0]),center_y=quant(cc[:,1]),width=quant(wh[:,0]),height=quant(wh[:,1]),area=quant(wh.prod(-1)))

def gate_and_policy():
    assert not (OUT/'remaining_launch_receipt.json').exists(),'already launched; no retry'
    c=read(BASE/'completion_authorized_96/completion_receipt.json');assert c['status']=='PASS' and c['completed']==96
    assert not (Path('/proc')/'29554').exists(),'coordinator still active'
    plan=read(PKG/'runs/20261104_234002/plan.json');assert len(plan)==96
    for j in plan:
        run=PKG/'runs/20261104_234002';name=j['job'];r=read(run/name/'completion_receipt.json');e=read(run/'process_exits'/(name+'.json'))
        assert r['status']=='PASS' and e['exit_code']==0 and r['formal_training_complete']
        assert not (run/name/'failure.json').exists()
    manifest=read(PKG/'package_code_manifest.json')
    for k,v in manifest.items():assert sha(PKG/k)==v,('sealed source changed',k)
    ps=subprocess.run(['ps','-eo','pid,args'],capture_output=True,text=True,check=True).stdout
    assert not any(('worker.py' in x or 'pipeline.py' in x or 'complete_96_authorized.py' in x) for x in ps.splitlines()),'training/coordinator process found'
    gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout
    assert not gpu.strip(),('GPU busy',gpu)
    rows=read(PKG/'data/manifest.json');syn=[r for r in rows if r['domain']=='synthetic'];assert len(syn)==2304
    policy=dict(version=1,utc=utc(),code_sha256=sha(Path(__file__)),plan_sha256=sha(PKG/'runs/20261104_234002/plan.json'),
        manifest_sha256=sha(PKG/'data/manifest.json'),targets_sha256=sha(PKG/'data/targets.npz'),sealed_code_manifest_sha256=sha(PKG/'package_code_manifest.json'),
        all_96_final_weights=True,source_weights='all existing source_final for jobs with both source and real stages; no duplicate SOURCE_ONLY',
        synthetic_fit_splits=['train','validation'],synthetic_test_not_used=True,batch_size=16,
        thresholds=[.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95],deployment_threshold=.3,threshold_selection=False,
        decoder='stable descending objectness; valid circle; first nondegenerate box; at most one; class score not a gate',
        compare_worker_top1_decoder=True,coordinate_units='continuous xyxy at 440 pixels; normalization by 440, not 439',
        fixed_baselines='train positives only: coordinatewise median box, mean box, image-centered train-median size; always emit one; no validation tuning',
        paired_sample_rule='16 geometry-eligible validation positives, d0 only, sorted by sha256(post96-pair-v1 + id); matching d0 negatives',
        paired_transforms=['identity','shift_x_minus18','shift_x_plus18','shift_y_minus18','shift_y_plus18','scale_090','scale_110','brightness_060','brightness_140','background_bright_disk'],
        negative_transforms=['identity','background_bright_disk'],circle_center=[219.5,219.5],circle_radius=216.,target_margin=6.,disk_radius=12.,
        paired_model_rule='all96 final weights, no model selection',target_not_occluded=True,real_localization_metrics=False,new_optimizer_updates=0,
        budget=dict(output_gib=4,minimum_free_gib=20),selection_independent_of_new_predictions=True)
    write(OUT/'frozen_diagnostic_policy.json',policy)
    return plan,rows,policy

def coordinate_check(rows,policy):
    import torch
    from model import boxes
    ar=np.load(PKG/'data/targets.npz',allow_pickle=False);errs=[];decodeerr=[];maskbox=[];violations=[]
    for r in rows:
        if r['domain']!='synthetic':continue
        idx=r['index'];positive=r['label']==1
        assert bool(ar['positive'][idx])==positive and int(ar['labels'][idx])==r['label']
        if not positive:continue
        assert len(r['boxes'])==1
        g=np.asarray(r['boxes'][0],float)/440.;err=float(np.max(np.abs(ar['boxes'][idx]-g))*440);errs.append(err)
        assert err<1e-4 and (g[2:]>g[:2]).all() and (g>=0).all() and (g<=1).all()
        center=(g[:2]+g[2:])/2;cell=np.clip((center*14).astype(int),0,13);wh=g[2:]-g[:2]
        raw=torch.zeros(1,4,14,14,dtype=torch.float64);raw[:,2:]=torch.tensor(np.log(wh/(1-wh)))[:,None,None]
        raw[0,0,cell[1],cell[0]]=float(center[0]*14-cell[0]-.5);raw[0,1,cell[1],cell[0]]=float(center[1]*14-cell[1]-.5)
        out=boxes(raw,{'bounded_offsets':False})[0,cell[1],cell[0]].numpy();decodeerr.append(float(np.max(np.abs(out-g))*440))
        # mask_box was generated from a 440x440 raster then downsampled. Check range, not invented exact continuous-boundary equivalence.
        mm=ar['mask_box'][idx];assert set(np.unique(mm)).issubset({-1.,0.,1.})
        maskbox.append(int((mm==1).sum()))
    assert max(decodeerr)<1e-8
    result=dict(status='PASS',positive_boxes=len(errs),manifest_target_error_pixels=quant(errs),encode_decode_error_pixels=quant(decodeerr),
        box_mask_positive_grid_cells=quant(maskbox),mask_boundary_note='Discrete raster/downsampling target; continuous coordinate equality not assumed',
        input_manifest_sha256=policy['manifest_sha256'],targets_sha256=policy['targets_sha256'],new_optimizer_updates=0,new_model_forwards=0)
    write(OUT/'coordinate_roundtrip.json',result);status(coordinate_roundtrip='PASS');event('coordinate_roundtrip_completed')

def existing_geometry(plan):
    result=[]
    for j in plan:
        for phase in ['source','final']:
            p=PKG/'runs/20261104_234002'/j['job']/phase/'predictions.json'
            if not p.exists():continue
            rr=read(p)
            for domain in sorted({r['domain'] for r in rr}):
                z=[r for r in rr if r['domain']==domain];bb=[];ss=[];ee=[]
                for r in z:
                    pr=r['predictions'];assert len(pr)<=1
                    bb.append(np.array(pr[0]['xyxy'])/440 if pr else [0,0,0,0]);ss.append(pr[0]['score'] if pr else 0.);ee.append(bool(pr))
                result.append(dict(job=j['job'],phase=phase,domain=domain,prediction_sha256=sha(p),**geometry(bb,ss,ee)))
    write(OUT/'real_box_geometry.json',dict(status='PASS',rows=result,real_ground_truth_used=False,new_optimizer_updates=0,new_head_forwards=0))
    event('existing_prediction_geometry_completed',groups=len(result))

def fixed_baselines(rows):
    train=np.asarray([r['boxes'][0] for r in rows if r['domain']=='synthetic' and r['split']=='train' and r['label']==1])/440
    med=np.median(train,axis=0);mean=train.mean(0);wh=np.median(train[:,2:]-train[:,:2],axis=0);center=np.r_[.5-wh/2,.5+wh/2]
    templates=dict(train_median_box=med,train_mean_box=mean,image_center_train_median_size=center);rr=[]
    for split in ['train','validation']:
        z=[r for r in rows if r['domain']=='synthetic' and r['split']==split];y=np.array([r['label'] for r in z]);g=np.array([r['boxes'][0] if r['boxes'] else [0,0,0,0] for r in z])/440
        for name,b in templates.items():rr.append(dict(baseline=name,split=split,**metrics(np.tile(b,(len(z),1)),np.ones(len(z)),y,g,.3)))
    write(OUT/'fixed_geometry_baselines.json',dict(status='PASS',training_positive_boxes=len(train),templates={k:v.tolist() for k,v in templates.items()},
        rows=rr,baseline_fit='closed-form train-only statistics; zero optimizer updates',always_emits_one=True,no_objectness_discrimination=True,new_optimizer_updates=0,new_model_forwards=0))
    status(fixed_geometry_baselines='PASS');event('fixed_geometry_baselines_completed')

def make_pairs(rows,policy):
    from PIL import Image
    import cv2
    yy,xx=np.mgrid[:440,:440];circle=((xx-219.5)**2+(yy-219.5)**2<=216**2)
    transforms=[('identity',1.,0.,0.,1.),('shift_x_minus18',1.,-18.,0.,1.),('shift_x_plus18',1.,18.,0.,1.),
        ('shift_y_minus18',1.,0.,-18.,1.),('shift_y_plus18',1.,0.,18.,1.),('scale_090',.9,0.,0.,1.),('scale_110',1.1,0.,0.,1.),
        ('brightness_060',1.,0.,0.,.6),('brightness_140',1.,0.,0.,1.4),('background_bright_disk',1.,0.,0.,1.)]
    def transformed_box(g,s,tx,ty):return (np.asarray(g).reshape(2,2)-219.5)*s+219.5+[tx,ty]
    def disk_location(g):
        options=[]
        for y in range(64,377,24):
            for x in range(64,377,24):
                if math.hypot(x-219.5,y-219.5)+12>210:continue
                dx=max(g[0]-x,0,x-g[2]);dy=max(g[1]-y,0,y-g[3])
                if math.hypot(dx,dy)>24:options.append((-(dx*dx+dy*dy),y,x))
        if not options:return None
        _,y,x=min(options);return [x,y]
    positive=[r for r in rows if r['domain']=='synthetic' and r['split']=='validation' and r['label']==1 and '_d0_' in r['id']]
    eligible=[];excluded=[]
    for r in positive:
        g=r['boxes'][0];reason=None
        for name,s,tx,ty,k in transforms:
            bb=transformed_box(g,s,tx,ty).flatten();corners=np.array([[bb[0],bb[1]],[bb[0],bb[3]],[bb[2],bb[1]],[bb[2],bb[3]]])
            if np.linalg.norm(corners-219.5,axis=1).max()+6>216:reason='transformed full box leaves protected circle';break
        if disk_location(g) is None:reason='no nonoverlapping disk location'
        (excluded if reason else eligible).append(dict(id=r['id'],reason=reason) if reason else r)
    selected=sorted(eligible,key=lambda r:hashlib.sha256(('post96-pair-v1'+r['id']).encode()).hexdigest())[:16]
    assert len(selected)==16,('insufficient geometry-eligible validation bases',len(selected))
    lut={r['id']:r for r in rows if r['domain']=='synthetic'};dest=OUT/'paired_images';dest.mkdir(exist_ok=False);records=[]
    for r in selected:
        neg=lut[r['id'][:-1]+'0'];assert neg['label']==0 and neg['split']=='validation'
        for source in [r,neg]:
            assert sha(PKG/source['image'])==source['image_sha256']
            a=np.asarray(Image.open(PKG/source['image']).convert('RGB'));assert a.shape==(440,440,3)
            choices=transforms if source['label'] else [transforms[0],transforms[-1]]
            for name,s,tx,ty,k in choices:
                g=r['boxes'][0];bb=transformed_box(g,s,tx,ty).flatten();M=np.array([[s,0,219.5*(1-s)+tx],[0,s,219.5*(1-s)+ty]],np.float64)
                b=cv2.warpAffine(a,M,(440,440),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                b=np.clip(b.astype(float)*k,0,255).astype(np.uint8);disk=None
                if name=='background_bright_disk':
                    disk=disk_location(g);m=(xx-disk[0])**2+(yy-disk[1])**2<=12**2;b[m]=240
                    # All pixels in the target box stay byte-identical for the background-only intervention.
                    x1,y1,x2,y2=np.floor(g).astype(int);assert np.array_equal(b[y1:y2+1,x1:x2+1],a[y1:y2+1,x1:x2+1])
                b[~circle]=0;filename=source['id']+'__'+name+'.png';Image.fromarray(b).save(dest/filename)
                records.append(dict(index=len(records),base_id=r['id'],source_id=source['id'],source_sha256=source['image_sha256'],label=source['label'],
                    transform=name,image='paired_images/'+filename,image_sha256=sha(dest/filename),box_xyxy=bb.tolist() if source['label'] else [],
                    affine_matrix=M.tolist(),brightness_factor=k,disk_center=disk,disk_radius=12 if disk else None))
    write(OUT/'frozen_pair_manifest.json',dict(status='FROZEN_BEFORE_NEW_MODEL_INFERENCE',utc=utc(),positive_bases=16,negative_bases=16,
        images=len(records),eligible_candidates=len(eligible),exclusions=excluded,policy_sha256=sha(OUT/'frozen_diagnostic_policy.json'),records=records))
    return records

def load_model(j,filename,audit,device):
    import torch
    from model import Model
    p=PKG/'runs/20261104_234002'/j['job']/filename;assert sha(p)==audit[j['job']]['weights'][filename]['sha256']
    cp=torch.load(p,map_location='cpu',weights_only=False);assert cp['config']==j['config'];m=Model(j['config'],j['seed']).to(device)
    m.load_state_dict(cp['model'],strict=True);m.eval().requires_grad_(False)
    d=state_digest(m)
    if filename=='final.pt':assert d==audit[j['job']]['final_state']
    return m,d,sha(p)

def predict(m,features,c,device,tag):
    import torch
    from model import boxes,valid_grid
    valid=valid_grid(device);bb=[];ss=[];cc=[]
    with torch.inference_mode():
        for start in range(0,len(features),16):
            f=features[start:start+16]
            if not isinstance(f,torch.Tensor):f=torch.from_numpy(np.array(f))
            f=f.to(device,dtype=torch.float32);n=len(f);COUNTS['new_head_images_started']+=n;event('head_batch_started',model=tag,start=start,images=n)
            o=m(f);b=boxes(o['boxes'],c).reshape(n,196,4).clamp(0,1);s=o['objectness'].sigmoid().flatten(1).masked_fill(~valid[None],-1)
            assert torch.isfinite(b).all() and torch.isfinite(s).all()
            bb.append(b.cpu().numpy());ss.append(s.cpu().numpy());cc.append(o['class_score'].cpu().numpy())
            COUNTS['new_head_images_completed']+=n;event('head_batch_completed',model=tag,start=start,images=n)
    return np.concatenate(bb),np.concatenate(ss),np.concatenate(cc)

def best_candidates(b,s):
    # Highest score nondegenerate box, exactly as the saved inference route; preserve a separate worker-top1 route audit.
    valid=(b[:,:,2]>b[:,:,0])&(b[:,:,3]>b[:,:,1])&(s>=0)
    masked=np.where(valid,s,-1.);ix=masked.argmax(1);n=np.arange(len(b));out=b[n,ix];score=masked[n,ix]
    top=s.argmax(1);worker_b=b[n,top];worker_s=s[n,top];worker_ok=valid[n,top]
    return out,score,ix,worker_b,np.where(worker_ok,worker_s,-1.),int((ix!=top).sum())

def main_gpu(plan,rows,policy,pairs):
    import torch
    from runtime import Bank
    from encoder import Encoder
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    def forbidden(*a,**k):raise RuntimeError('Optimizer/backward forbidden in post96 diagnostics')
    torch.optim.Optimizer.__init__=forbidden;torch.Tensor.backward=forbidden
    device=torch.device('cuda:0');raw=OUT/'new_inference';raw.mkdir(exist_ok=False)
    # Encode only the newly frozen paired images. Original cached images are never re-encoded.
    from PIL import Image
    enc=Encoder(device);before=state_digest(enc);encoded=[]
    for start in range(0,len(pairs),4):
        rr=pairs[start:start+4];ims=[Image.open(OUT/r['image']).convert('RGB') for r in rr];n=len(ims)
        COUNTS['new_encoder_images_started']+=n;event('encoder_batch_started',start=start,images=n)
        with torch.inference_mode():v=enc.encode(ims).cpu().numpy().astype(np.float16)
        assert np.isfinite(v).all();encoded.append(v);COUNTS['new_encoder_images_completed']+=n;event('encoder_batch_completed',start=start,images=n)
    assert state_digest(enc)==before;del enc;torch.cuda.empty_cache();paired=np.concatenate(encoded);np.save(OUT/'paired_features.npy',paired)
    write(OUT/'paired_encoder_receipt.json',dict(status='PASS',images=len(pairs),counts=dict(COUNTS),feature_sha256=sha(OUT/'paired_features.npy'),
        input_sha256=sha(OUT/'frozen_pair_manifest.json'),official_encoder_state_sha256=before,new_optimizer_updates=0))
    bank=Bank(device,'auto');selected=[r for r in rows if r['domain']=='synthetic' and r['split'] in ['train','validation']]
    ids=np.array([r['index'] for r in selected]);y=np.array([r['label'] for r in selected]);gt=np.array([r['boxes'][0] if r['boxes'] else [0,0,0,0] for r in selected])/440
    # One immutable feature slice reused by every model. No labels enter forward passes.
    features=bank.tensor[torch.as_tensor(ids,device=device)] if bank.tensor is not None else np.array(bank.features[ids])
    audit={r['job']:r for r in read(OUT/'training_integrity_audit.json')['rows']};fit=[];thresholds=[];syn_geometry=[];paired_metrics=[];decoder=[];weight_receipts=[]
    py=np.array([r['label'] for r in pairs]);pg=np.array([r['box_xyxy'] if r['box_xyxy'] else [0,0,0,0] for r in pairs])/440
    for ji,j in enumerate(plan):
        guard();phases=[('final','final.pt')]
        if j['config']['source_epochs']>0 and j['config']['real_epochs']>0:phases.insert(0,('source','source_final.pt'))
        for phase,filename in phases:
            tag=j['job']+'__'+phase;m,before,wsha=load_model(j,filename,audit,device)
            b,s,cl=predict(m,features,j['config'],device,tag);np.savez_compressed(raw/(tag+'.npz'),indices=ids,boxes=b,scores=s,classification_logits=cl)
            pred,score,ix,wb,ws,diff=best_candidates(b,s)
            decoder.append(dict(job=j['job'],phase=phase,top1_degenerate_or_invalid_fallback_count=diff,rows=len(b),note='Worker evaluate uses top1 then rejects degenerate; saved inference falls through to next valid box'))
            for split in ['train','validation']:
                mask=np.array([r['split']==split for r in selected]);row=dict(job=j['job'],phase=phase,split=split,**metrics(pred[mask],score[mask],y[mask],gt[mask],.3))
                row['worker_top1_metrics']=metrics(wb[mask],ws[mask],y[mask],gt[mask],.3);row['classification_accuracy']=float(((cl[mask]>=0)==y[mask]).mean()) if j['id']!='CLASS0' else None
                fit.append(row);exists=score[mask]>=.3;syn_geometry.append(dict(job=j['job'],phase=phase,domain='synthetic',split=split,**geometry(pred[mask],score[mask],exists)))
                for th in policy['thresholds']:thresholds.append(dict(job=j['job'],phase=phase,split=split,**metrics(pred[mask],score[mask],y[mask],gt[mask],th)))
            if phase=='final':
                pb,ps,pc=predict(m,paired,j['config'],device,tag+'__paired');np.savez_compressed(raw/(tag+'__paired.npz'),boxes=pb,scores=ps,classification_logits=pc)
                pp,sc,_,_,_,_=best_candidates(pb,ps)
                for transform in policy['paired_transforms']:
                    mm=np.array([r['transform']==transform for r in pairs]);rr=dict(job=j['job'],transform=transform,**metrics(pp[mm],sc[mm],py[mm],pg[mm],.3))
                    # Equivariance uses the positive identity output even if it was empty; paired failures stay present.
                    changes=[]
                    for k,r in enumerate(pairs):
                        if not mm[k] or not r['label']:continue
                        base=next(v for v,z in enumerate(pairs) if z['source_id']==r['source_id'] and z['transform']=='identity')
                        if sc[k]<.3 or sc[base]<.3:changes.append(dict(id=r['source_id'],empty_pair=True));continue
                        M=np.asarray(r['affine_matrix']);bb=pp[base].reshape(2,2)*440;expected=(bb@M[:,:2].T+M[:,2]).flatten()/440
                        changes.append(dict(id=r['source_id'],empty_pair=False,equivariance_iou=float(iou(pp[k],np.clip(expected,0,1))),
                            score_change=float(sc[k]-sc[base]),iou_change=float(iou(pp[k],pg[k])-iou(pp[base],pg[base]))))
                    rr['positive_pair_changes']=changes;paired_metrics.append(rr)
            assert state_digest(m)==before,('weights mutated',tag)
            weight_receipts.append(dict(job=j['job'],phase=phase,checkpoint_sha256=wsha,state_sha256_before_after=before));del m
            write(OUT/'synthetic_train_fit_partial.json',dict(completed_models=len(weight_receipts),rows=fit,counts=dict(COUNTS)))
            event('model_diagnostics_completed',job=j['job'],phase=phase,index=ji+1,total=len(plan));print(tag,'complete',COUNTS,flush=True)
    for name,data in [('synthetic_train_fit',fit),('synthetic_threshold_sensitivity',thresholds),('synthetic_box_geometry',syn_geometry),('paired_shortcut_tests',paired_metrics),('decoder_route_audit',decoder)]:
        write(OUT/(name+'.json'),dict(status='PASS',rows=data,new_optimizer_updates=0,real_localization_metrics=False))
    write(OUT/'weight_immutability_receipt.json',dict(status='PASS',models=weight_receipts,new_optimizer_updates=0))
    status(synthetic_train_fit='PASS',synthetic_threshold_sensitivity='PASS',box_geometry='PASS',paired_shortcut_tests='PASS')

def finish():
    guard();s=read(OUT/'diagnostic_status.json');assert all(v=='PASS' for v in s['tasks'].values())
    assert COUNTS['new_head_images_started']==COUNTS['new_head_images_completed'] and COUNTS['new_encoder_images_started']==COUNTS['new_encoder_images_completed']
    inputs=read(PKG/'package_code_manifest.json');assert all(sha(PKG/k)==v for k,v in inputs.items())
    files={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.rglob('*') if p.is_file() and p.name not in ['diagnostic_journal.jsonl','diagnostic_status.json','remaining.stdout.log','remaining.stderr.log','remaining_worker_exit.json']}
    write(OUT/'remaining_completion_receipt.json',dict(status='PASS',utc=utc(),tasks=s['tasks'],counts=COUNTS,files=files,
        formal_training_updates_unchanged=673920,formal_jobs=96,source_unchanged=True,real_localization_metrics_computed=False))
    s.update(status='ALL_8_DIAGNOSTICS_PASS',utc=utc(),counts=dict(COUNTS),new_optimizer_updates=0,completion_receipt=str(OUT/'remaining_completion_receipt.json'))
    write(OUT/'diagnostic_status.json',s);write(BASE/'post96_diagnostics/latest.json',s);event('all_diagnostics_completed')

def main():
    import fcntl
    OUT.mkdir(exist_ok=True)
    # Hold exactly the existing package and GPU lock identities; no training launch.
    locks=[]
    for p in [PKG/'runtime/launch.lock',Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock'),OUT/'diagnostic.lock']:
        f=p.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    plan,rows,policy=gate_and_policy();write(OUT/'remaining_launch_receipt.json',dict(status='RUNNING',utc=utc(),pid=os.getpid(),policy_sha256=sha(OUT/'frozen_diagnostic_policy.json'),code_sha256=sha(Path(__file__)),counts=dict(COUNTS)))
    event('diagnostics_started');coordinate_check(rows,policy);existing_geometry(plan);fixed_baselines(rows);pairs=make_pairs(rows,policy)
    main_gpu(plan,rows,policy,pairs);finish()

if __name__=='__main__':
    code=0
    try:main()
    except BaseException:
        code=1;write(OUT/'remaining_failure.json',dict(status='FAILED',utc=utc(),traceback=traceback.format_exc(),counts=dict(COUNTS),automatic_retry=False));event('diagnostics_failed');traceback.print_exc()
    finally:write(OUT/'remaining_worker_exit.json',dict(utc=utc(),pid=os.getpid(),exit_code=code,counts=dict(COUNTS)))
    sys.exit(code)
