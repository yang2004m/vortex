"""Actual same-author synthetic-only update/restore and data checks; not independent P1."""
import ast,copy,time,traceback,uuid
from study import *
from photometry import normalize,transform,field,NOISE_FLOOR,CLIP
from semantic_shapes import make_group,detection_batch
from objectives import update,SEMANTIC_WEIGHT
from torch.nn import functional as F

def nested_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(nested_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(nested_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    return a==b

def fixture():
    g=make_group(8701,7,'preflight');images=F.interpolate(g['image'],size=(448,448),mode='bilinear',align_corners=False)
    boxes=[(np.asarray(b).reshape(-1,4)*2).tolist() for b in g['boxes']]
    return dict(image=images,boxes=boxes),base.cache_batch(26,1),detection_batch(g)

def data_checks():
    for p in (ROOT/'code').glob('*.py'):ast.parse(p.read_text('utf-8'),filename=str(p))
    manifests=read(ROOT/'data/semantic_manifest.json')['records'];assert len(manifests)==1800
    state_before=np.random.get_state();histograms=0;minimum_contrast=1.;min_visible=1.;families={}
    started=time.perf_counter()
    for i,item in enumerate(manifests):
        g=make_group(item['seed'],item['step'])
        assert all(g[k]==item[k] for k in ('image_sha256','target_sha256','metadata_sha256'))
        assert len(g['boxes'][0])==len(g['boxes'][2])==1 and not g['boxes'][1] and not g['boxes'][3]
        detector.detection_targets(g['boxes'],224)
        a=g['image'].numpy()[:,0];mask=field(224)
        for left,right in ((0,1),(2,3)):
            assert np.array_equal(np.sort(a[left][mask]),np.sort(a[right][mask]));histograms+=1
            fg0=g['rendered'][left]>.5;fg1=g['rendered'][right]>.5
            assert fg0.sum()==fg1.sum()
            assert np.array_equal(np.sort(a[left][mask&~fg0]),np.sort(a[right][mask&~fg1]))
        for j in (0,2):
            foreground=g['rendered'][j]>.3;background=(g['rendered'][j]<.001)&mask
            visible=float((foreground&mask).sum()/max(1,foreground.sum()));min_visible=min(min_visible,visible)
            assert visible==1. and foreground.any() and background.any()
            contrast=float(np.median(a[j][foreground])-np.median(a[j][background]));minimum_contrast=min(minimum_contrast,contrast)
            assert contrast>.015
        for box in (g['boxes'][0][0],g['boxes'][2][0]):
            x1,y1,x2,y2=box;foreground=g['rendered'][0]>.3
            yy,xx=np.where(foreground);assert xx.min()>=x1 and xx.max()<=x2 and yy.min()>=y1 and yy.max()<=y2
        families[g['metadata']['negative_family']]=families.get(g['metadata']['negative_family'],0)+1
        if (i+1)%600==0:print(json.dumps(dict(preflight='regenerated_semantic',groups=i+1)),flush=True)
    assert nested_equal(state_before,np.random.get_state())
    training_presentations=0
    for c in read(ROOT/'data/control_references.json')['runs']:
        verify(c['plan']);plans=read(c['plan']['path'])['plans'];assert len(plans)==600
        train=[r for r in records() if r['fold']!=c['fold']];held_dates={r['group_id'] for r in records() if r['fold']==c['fold']}
        for p in plans:
            rr=base.engine.batch_records(train,c['seed'],p['step'],4);assert [r['id'] for r in rr]==p['sample_ids']
            assert not held_dates&{r['group_id'] for r in rr}
            detector.detection_targets([base.scale_boxes(r['boxes'],r['width'],r['height'],448) for r in rr],448)
            training_presentations+=4
    # No heldout model inference. Read-only image transforms do not use GT.
    lcn_rows=[]
    for r in records():
        a=base.record_image(r,448).numpy();b=normalize(a);mask=field(448)
        assert np.array_equal(a[:,~mask],b[:,~mask]) and b.shape==a.shape and sha(r['path'])==r['sha256']
        lcn_rows.append(dict(id=r['id'],source_sha256=r['sha256'],raw_tensor_sha256=tensor_hash(torch.from_numpy(a)),
            lcn_tensor_sha256=tensor_hash(torch.from_numpy(b)),inside_clip_fraction=float(np.mean((b[:,mask]==0)|(b[:,mask]==1)))))
    immutable(ROOT/'data/real_photometry_manifest.json',dict(records=lcn_rows,reads_GT=False,model_inference_calls=0))
    mask=field(224);flat=np.full((3,224,224),.2,np.float32);normal=normalize(flat)
    assert np.max(np.abs(normal[:,mask]-.5))<2e-6
    rng=np.random.default_rng(31);noise=np.repeat((.2+rng.normal(0,.005,(224,224))).astype(np.float32)[None],3,0)
    noise_out=normalize(noise);noise_gain=float(noise_out[:,mask].std()/noise[:,mask].std())
    assert noise_gain<=1/(2*CLIP*NOISE_FLOOR)+.02
    raw=torch.from_numpy(noise[None]);assert transform(raw,False) is raw
    # A common offset is removed inside the FOV; gain is only approximate because of the noise floor.
    g=make_group(31,1,'preflight');x=g['image'][0].numpy()
    shifted=x*.7+.1;n0=normalize(x);n1=normalize(shifted)
    gain_residual=float(np.mean(np.abs(n0[:,mask]-n1[:,mask])))
    return dict(semantic_groups_rebuilt=1800,exact_histogram_pairs_checked=histograms,negative_families=families,
        minimum_positive_median_contrast=minimum_contrast,minimum_foreground_visible_fraction=min_visible,
        planned_real_presentations_date_checked=training_presentations,planned_run_records=9*600,
        real_images_readonly_LCN_checked=39,noise_std_gain=noise_gain,noise_gain_theoretical_bound=1/(2*CLIP*NOISE_FLOOR),
        LCN_affine_gain_offset_mean_absolute_residual=gain_residual,LCN_gain_invariance_is_not_exact=True,
        elapsed_seconds=time.perf_counter()-started)

def objective_checks(device):
    real,aux,semantic=fixture();base.seed_all(303)
    model=base.new_model(device);initial=copy.deepcopy(model.state_dict());encoder=base.model_state_hash(model.encoder)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    base.seed_all(303)
    micro=update(model,optimizer,real,aux,semantic,device,CANDIDATE,step_optimizer=False)
    grads={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
    model.load_state_dict(initial,strict=True);optimizer.zero_grad(set_to_none=True);base.seed_all(303)
    full=update(model,optimizer,real,aux,semantic,device,CANDIDATE,real_micro=4,aux_micro=2,semantic_micro=4,step_optimizer=False)
    assert set(grads)=={n for n,p in model.named_parameters() if p.grad is not None}
    max_abs=0.;max_scaled=0.
    for n,p in model.named_parameters():
        if n in grads:
            a=grads[n];b=p.grad.detach().cpu();d=float((a-b).abs().max());max_abs=max(max_abs,d)
            max_scaled=max(max_scaled,d/max(1.,float(a.abs().max()),float(b.abs().max())))
    loss_relative=abs(micro['loss']-full['loss'])/max(1.,abs(full['loss']))
    assert max_scaled<5e-5 and loss_relative<5e-6,(max_scaled,loss_relative)
    # Verify the new semantic term itself reaches all existing detection adapters.
    optimizer.zero_grad(set_to_none=True);model.train()
    images=transform(semantic['image'],True).to(device);batch=dict(semantic,image=images,loss_normalizers=detector.normalizers(semantic,224))
    loss,_=detector.detection_loss(model(images),batch,224);(SEMANTIC_WEIGHT*loss).backward()
    gradient_norms={}
    for prefix in ('detection_fusion.','geometry_adapter.','dino_adapter.'):
        gradient_norms[prefix]=sum(float(p.grad.abs().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)
        assert gradient_norms[prefix]>0
    assert all(p.grad is None for p in model.encoder.parameters())
    model.load_state_dict(initial,strict=True);base.seed_all(404);optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    first=update(model,optimizer,real,aux,semantic,device,CANDIDATE)
    saved=dict(model=delta_state(model),checkpoint_format='exact_nonencoder_delta_v1',source_sha256=base.SOURCE_SHA,
        encoder_sha256=encoder,model_state_sha256=base.model_state_hash(model),optimizer=copy.deepcopy(optimizer.state_dict()),rng=base.rng_state(),
        preflight=True,formal_training=False,real_optimizer_updates=0,synthetic_optimizer_updates=1)
    path=ROOT/'review/preflight_delta.pt';torch.save(saved,path)
    second=update(model,optimizer,real,aux,semantic,device,CANDIDATE)
    expected_state=base.model_state_hash(model);expected_opt=copy.deepcopy(optimizer.state_dict());expected_rng=base.rng_state()
    loaded=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(initial,strict=True);strict_reconstruct(model,loaded)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    optimizer.load_state_dict(loaded['optimizer']);base.restore_rng(loaded['rng'])
    restored=update(model,optimizer,real,aux,semantic,device,CANDIDATE)
    assert expected_state==base.model_state_hash(model) and nested_equal(expected_opt,optimizer.state_dict())
    assert nested_equal(expected_rng,base.rng_state()) and second==restored
    assert base.model_state_hash(model.encoder)==encoder
    memory=torch.cuda.max_memory_allocated()/1024**3
    del model,optimizer,initial,grads,saved;torch.cuda.empty_cache()
    return dict(full4_micro2_max_abs_gradient_difference=max_abs,full4_micro2_max_scaled_gradient_difference=max_scaled,
        loss_relative_difference=loss_relative,semantic_only_gradient_L1=gradient_norms,encoder_unchanged=True,
        real_optimizer_updates=0,synthetic_optimizer_updates=3,checkpoint=entry(path),restored_next_step_model_optimizer_RNG_bitwise_equal=True,
        peak_CUDA_allocated_GiB=memory,fixture_metrics=first)

def main():
    assert not (ROOT/'results/binding.json').exists();torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats()
    data=data_checks();print(json.dumps(dict(preflight='data_PASS',summary=data)),flush=True)
    start=time.perf_counter();objective=objective_checks(torch.device('cuda'))
    # Synthetic-only target sanity: a bright center on a negative image must increase loss.
    b=dict(boxes=[[]]);g=56
    out=dict(center_logits=torch.full((1,1,g,g),-10.),wh=torch.ones(1,2,g,g),offset=torch.full((1,2,g,g),.5),
             curve_logits=torch.zeros(1,1,g,g),tangent=torch.zeros(1,2,g,g))
    low=float(detector.detection_loss(out,b,224)[0]);out['center_logits'][0,0,28,28]=10.
    high=float(detector.detection_loss(out,b,224)[0]);assert high>low+5
    require_space()
    signatures=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))]+[entry(ROOT/'protocol.json'),entry(ROOT/'实验说明.md'),entry(ROOT/'review/后续检查说明.md')]
    result=dict(status='PASS',updated_utc=utc_now(),same_author=True,independent_P1=False,real_optimizer_updates=0,
        synthetic_optimizer_updates=3,prior_superseded_synthetic_updates=3,total_executed_preflight_synthetic_updates=6,
        data_checks=data,objective_checks=objective,negative_center_sanity=dict(low=low,high=high),
        objective_elapsed_seconds=time.perf_counter()-start,code_and_protocol=signatures,actual_visual_QA_pending=True,
        statements='Executable checks do not replace visual interpretation of new procedural morphology. No historical heldout model inference or optimizer update was used.')
    atomic_json(ROOT/'review/preflight.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        p=ROOT/'review/preflight_errors'/f'{uuid.uuid4().hex}.json'
        atomic_json(p,dict(error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),formal_real_optimizer_updates=0))
        raise
