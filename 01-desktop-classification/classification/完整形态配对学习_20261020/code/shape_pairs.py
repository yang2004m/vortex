"""Appearance-matched procedural path pairs. No real-image or binary vortex labels.

Two geometries have two independently styled views each: A0,A1,B0,B1.
An instance pair is not a claim that B is a negative natural aurora.
"""
import importlib.util
from study import *
from torch.nn import functional as F

GENERATOR=ROOT.parent/'通用视觉与形态迁移_20261018'/'code/synthetic.py'
spec=importlib.util.spec_from_file_location('pinned_pair_path_generator',GENERATOR)
generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
PAIR_TYPES=(('log_spiral','arc'),('log_spiral','hook'),('s_curve','arc'),('wavy','straight'),
            ('log_spiral','same_with_gap'),('hook','same_with_gap'),('long_arc','wavy'),('s_curve','same_with_gap'))

def arclength_samples(points,n=16):
    p=np.asarray(points,np.float64)
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    assert d[-1]>0
    at=np.linspace(.02,.98,n)*d[-1]
    return np.stack([np.interp(at,d,p[:,k]) for k in range(2)],axis=-1).astype(np.float32)

def _fit(points,bounds):
    # Same exact bounding envelope for both geometries: location and size are not instance cues.
    p=np.asarray(points,np.float64);span=np.maximum(np.ptp(p,axis=0),1e-8)
    q=(p-p.min(axis=0))/span
    lo,hi=np.asarray(bounds[:2]),np.asarray(bounds[2:])
    return (lo+q*(hi-lo)).astype(np.float32)

def _render_signal(points,visible,width,softness,size=224):
    # Same signal operations as the pinned renderer, without computing unused dense tangent targets.
    canvas=np.zeros((size*2,size*2),np.float32)
    for run in generator._runs(visible):
        coords=np.rint(points[run]*2).astype(np.int32)
        generator.cv2.polylines(canvas,[coords],False,1.,thickness=max(1,int(round(width*2))),lineType=generator.cv2.LINE_AA)
    signal=generator.cv2.resize(canvas,(size,size),interpolation=generator.cv2.INTER_AREA)
    return generator.gaussian_filter(signal,sigma=softness).astype(np.float32)

def make_pair(seed,step,split='train'):
    assert split in ('train','diagnostic') and seed>=0 and step>=1
    key=int.from_bytes(hashlib.sha256(f'full-path-pair-v1/{split}/{seed}/{step}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(key)
    if split=='train':fam_a,fam_b=PAIR_TYPES[(step-1)%len(PAIR_TYPES)]
    else:fam_a,fam_b=('arch_spiral',('arc','hook','same_with_gap','wavy')[(step-1)%4])
    half=rng.uniform(45,75,2);mid=rng.uniform(99,125,2);bounds=np.r_[mid-half,mid+half]
    a=_fit(generator._path(rng,fam_a,224)[0],bounds)
    b=a.copy() if fam_b=='same_with_gap' else _fit(generator._path(rng,fam_b,224)[0],bounds)
    visible=[np.ones(len(a),bool),np.ones(len(b),bool)]
    if fam_b=='same_with_gap':
        start=int(rng.integers(120,180));visible[1][start:start+84]=False
    paths=[a,b];samples=[arclength_samples(p) for p in paths]
    views=[[],[]];styles=[]
    for view in range(2):
        # All nuisance draws, including background/noise, are exactly shared by A and B within a view.
        bg=generator._background(rng,224)
        width=float(rng.uniform(2.5,6.));soft=float(rng.uniform(.5,1.2));contrast=float(rng.uniform(.25,.75))
        gain=float(rng.uniform(.8,1.2));gamma=float(rng.uniform(.8,1.2));bias=float(rng.uniform(-.01,.02))
        sigma=float(rng.uniform(.002,.012));noise=rng.normal(0,sigma,(224,224)).astype(np.float32)
        for geometry in range(2):
            signal=_render_signal(paths[geometry],visible[geometry],width,soft,224)
            gray=np.clip(np.clip(bg+contrast*signal,0,1)**gamma*gain+bias+noise,0,1).astype(np.float32)
            views[geometry].append(np.repeat(gray[None,:,:],3,axis=0))
        styles.append(dict(width=width,softness=soft,contrast=contrast,gain=gain,gamma=gamma,bias=bias,noise_sigma=sigma,
                           background_sha256=hashlib.sha256(bg.tobytes()).hexdigest(),noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest()))
    images=np.stack(views[0]+views[1])
    pixel_points=np.stack([samples[0],samples[0],samples[1],samples[1]])
    # Same convention as source renderer: integer points are pixel centers, normalized for align_corners=False.
    grids=(2*(pixel_points+.5)/224.-1).astype(np.float32)
    metadata=dict(seed=seed,step=step,split=split,key=key,families=[fam_a,fam_b],bounds=bounds.tolist(),
        styles=styles,path_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in paths],
        visibility_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in visible],
        positive_pairs=[[0,1],[2,3]],same_nuisance_view_pairs=[[0,2],[1,3]],
        n_path_samples=16,binary_vortex_or_real_negative_labels=False)
    result=dict(image=torch.from_numpy(images),grids=torch.from_numpy(grids),metadata=metadata)
    assert images.shape==(4,3,224,224) and grids.shape==(4,16,2) and np.isfinite(images).all() and images.min()>=0 and images.max()<=1
    result['image_sha256']=tensor_hash(result['image']);result['grid_sha256']=tensor_hash(result['grids'])
    result['metadata_sha256']=digest(metadata)
    return result

def sampled_descriptors(features,grids):
    # CPU sampling keeps deterministic backward; CUDA grid_sample backward is intentionally not used.
    if features.ndim!=4 or features.shape[1:]!=(64,56,56):raise ValueError('Unexpected pinned detection_fusion shape')
    grids=grids.to(device='cpu',dtype=torch.float32)
    f=features.to(device='cpu',dtype=torch.float32)
    values=F.grid_sample(f,grids.unsqueeze(2),mode='bilinear',padding_mode='border',align_corners=False).squeeze(-1)
    # Keep path order. Similarity below takes the better forward/reverse match, so tracing direction is not a label.
    return F.normalize(values.flatten(1),p=2,dim=1,eps=1e-8),F.normalize(values.flip(-1).flatten(1),p=2,dim=1,eps=1e-8)

def contrastive_loss(descriptors,reversed_descriptors,temperature=.2):
    assert descriptors.shape[0]==4 and descriptors.shape==reversed_descriptors.shape
    similarity=torch.maximum(descriptors@descriptors.T,descriptors@reversed_descriptors.T)
    logits=similarity/temperature
    logits=logits.masked_fill(torch.eye(4,dtype=torch.bool,device=logits.device),float('-inf'))
    targets=torch.tensor([1,0,3,2],device=logits.device)
    loss=F.cross_entropy(logits,targets)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite shape-pair objective')
    with torch.no_grad():
        accuracy=float(logits.argmax(1).eq(targets).float().mean())
        positive=float(similarity[torch.arange(4),targets].mean())
        negative=float(similarity[torch.tensor([0,0,1,1,2,2,3,3]),torch.tensor([2,3,2,3,0,1,0,1])].mean())
    return loss,dict(shape_pair_loss=float(loss.detach()),shape_pair_retrieval=accuracy,
                     shape_positive_similarity=positive,shape_other_similarity=negative)

def pair_descriptors(model,pair,device,microbatch=2):
    features=[]
    def capture(module,inputs,output):features.append(output)
    handle=model.detection_fusion.register_forward_hook(capture)
    try:
        for start in range(0,4,microbatch):model(pair['image'][start:start+microbatch].to(device))
    finally:handle.remove()
    assert len(features)==(4+microbatch-1)//microbatch
    return sampled_descriptors(torch.cat(features),pair['grids'])

def pair_objective(model,pair,device,microbatch=2):
    d,r=pair_descriptors(model,pair,device,microbatch)
    return contrastive_loss(d,r)

def backward_objective(model,optimizer,real,aux,pair,device,real_microbatch=2,aux_microbatch=2,pair_microbatch=2):
    metrics=detector.backward_objective(model,optimizer,real,aux,device,448,real_microbatch,aux_microbatch)
    loss,pairmetrics=pair_objective(model,pair,device,pair_microbatch)
    weighted=.1*loss;weighted.backward()
    metrics.update(pairmetrics);metrics['shape_weighted_loss']=float(weighted.detach());metrics['loss']+=float(weighted.detach())
    if any(p.grad is not None for p in model.encoder.parameters()):raise RuntimeError('Frozen encoder received gradient')
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):raise FloatingPointError('Nonfinite pair gradient')
    return metrics

def update(model,optimizer,real,aux,pair,device):
    metrics=backward_objective(model,optimizer,real,aux,pair,device);optimizer.step();return metrics
