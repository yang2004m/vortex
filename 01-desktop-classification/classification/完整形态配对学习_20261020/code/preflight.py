"""Same-author executable checks, exactly three synthetic-only optimizer updates on success."""
import copy,pickle,time,traceback,importlib.util
from study import *
from shape_pairs import make_pair,backward_objective,update,pair_objective,contrastive_loss,sampled_descriptors,_render_signal,generator
CALLS=0
ATTEMPT=str(time.time_ns())

def same(a,b):
    if torch.is_tensor(a):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def optimizer(model):
    o=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    def count(opt,args,kwargs):
        global CALLS
        CALLS+=1
    o.register_step_post_hook(count);return o

def pair_checks():
    from torch.nn import functional as F
    state=pickle.dumps(np.random.get_state());ts=torch.get_rng_state().clone()
    a=make_pair(26,1);aa=make_pair(26,1)
    assert a['metadata']==aa['metadata'] and torch.equal(a['image'],aa['image']) and torch.equal(a['grids'],aa['grids'])
    assert state==pickle.dumps(np.random.get_state()) and torch.equal(ts,torch.get_rng_state())
    assert torch.equal(a['grids'][0],a['grids'][1]) and torch.equal(a['grids'][2],a['grids'][3])
    assert all(torch.equal(a['image'][:,0],a['image'][:,k]) for k in (1,2))
    # Outside the common path envelope both geometries have exactly the same nuisance pixels per view.
    lo=a['metadata']['bounds'][:2];hi=a['metadata']['bounds'][2:]
    yy,xx=torch.meshgrid(torch.arange(224),torch.arange(224),indexing='ij')
    mask=(xx<lo[0]-12)|(xx>hi[0]+12)|(yy<lo[1]-12)|(yy>hi[1]+12)
    assert torch.equal(a['image'][0,:,mask],a['image'][2,:,mask]) and torch.equal(a['image'][1,:,mask],a['image'][3,:,mask])
    assert not torch.equal(a['image'][0],a['image'][1]) and not torch.equal(a['image'][0],a['image'][2])
    rng=np.random.default_rng(9301);path=generator._path(rng,'log_spiral',224)[0]
    for gap in (False,True):
        v=np.ones(len(path),bool)
        if gap:v[130:214]=False
        assert np.array_equal(_render_signal(path,v,4.3,.72),generator._render_path(path,v,4.3,.72,224)[0])
    # Hand fixture: positives identical, other geometry orthogonal; valid pairing must beat a wrong pairing.
    eye=torch.eye(4)
    good=torch.stack((eye[0],eye[0],eye[1],eye[1]))
    wrong=good[[0,2,1,3]]
    gl,gm=contrastive_loss(good,good);wl,wm=contrastive_loss(wrong,wrong)
    assert gl<wl and gm['shape_pair_retrieval']==1 and wm['shape_pair_retrieval']==0
    # Sampling convention, reversal invariance and nonzero differentiable feature gradient.
    features=torch.randn(4,64,56,56,requires_grad=True)
    d,r=sampled_descriptors(features,a['grids']);loss,_=contrastive_loss(d,r);loss.backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum()>0
    rev=a['grids'].flip(1);dd,rr=sampled_descriptors(features,rev)
    ll,_=contrastive_loss(dd,rr);assert abs(float(loss.detach()-ll.detach()))<2e-6
    controls=read(ROOT/'data/control_references.json')['runs'];legacy={r['id']:r for r in records()};presentations=0
    manifest={(p['seed'],p['step']):p for p in read(ROOT/'data/pair_manifest.json')['records']}
    for run in controls:
        plan=read(run['plan']['path'])['plans']
        for step,p in enumerate(plan,1):
            assert p['step']==step and p['pair']==manifest[(run['seed'],step)]
            assert all(legacy[i]['fold']!=run['fold'] for i in p['sample_ids'])
            assert not {legacy[i]['group_id'] for i in p['sample_ids']}&{r['group_id'] for r in legacy.values() if r['fold']==run['fold']}
            presentations+=len(p['sample_ids'])
    assert presentations==21600
    # Rebuild all1800unique synthetic groups, all5400 formal uses refer to these manifest bytes.
    for i,p in enumerate(manifest.values(),1):
        q=make_pair(p['seed'],p['step'])
        assert all(q[k]==p[k] for k in ('image_sha256','grid_sha256','metadata_sha256'))
        if i%600==0:print('Checked synthetic pair groups',i,flush=True)
    return dict(stateless_exact=True,global_RNG_unchanged=True,nuisance_matched_outside_paths=True,
        render_signal_equals_pinned_original=True,hand_pairing_and_reversal_tests=True,CPU_sampling_backward_finite=True,
        all1800groups_regenerated=True,formal_training_pair_uses=5400,real_presentations_date_excluded=presentations,real_model_forwards=0)

def preview():
    from PIL import Image,ImageDraw
    out=ROOT/'review/preflight_artifacts'/ATTEMPT;out.mkdir(parents=True,exist_ok=True)
    canvas=Image.new('RGB',(4*224,8*256),'white');draw=ImageDraw.Draw(canvas);info=[]
    for k in range(8):
        p=make_pair(26,k+1)
        for j in range(4):
            a=(p['image'][j].numpy().transpose(1,2,0)*255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(a),(j*224,k*256+32))
            draw.text((j*224+4,k*256+5),f"{p['metadata']['families'][j//2]} | view{j%2}",fill='black')
        info.append(p['metadata'])
    path=out/'path_pair_preview.png';assert not path.exists();canvas.save(path,dpi=(150,150))
    atomic_json(out/'path_pair_preview.json',dict(image=entry(path),pairs=info,real_images_used=False))
    return entry(path)

def checks(report):
    torch.set_num_threads(4);base.seed_all(10771);torch.cuda.reset_peak_memory_stats()
    report['pairs']=pair_checks();report['preview']=preview()
    spec=importlib.util.spec_from_file_location('parent_fixture_only',PARENT/'code/preflight.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    _,real,aux,_=module.fixture();pair=make_pair(26,1);pair2=make_pair(26,2)
    device=torch.device('cuda');one=base.new_model(device);two=base.new_model(device)
    initial=base.model_state_hash(one);encoder=base.model_state_hash(one.encoder)
    assert initial==base.model_state_hash(two)
    assert {r['initial_model_state_sha256'] for r in read(ROOT/'data/control_references.json')['runs']}=={initial}
    op,on=optimizer(one),optimizer(two)
    full=backward_objective(one,op,real,aux,pair,device,4,2,4)
    micro=backward_objective(two,on,real,aux,pair,device,2,1,2)
    assert abs(full['loss']-micro['loss'])<3e-5
    maxdiff=0.;pair_flow={}
    for (name,p),(qn,q) in zip(one.named_parameters(),two.named_parameters()):
        assert name==qn
        if p.grad is None or q.grad is None:assert p.grad is None and q.grad is None;continue
        torch.testing.assert_close(p.grad,q.grad,atol=4e-5,rtol=4e-4,msg=name)
        maxdiff=max(maxdiff,float((p.grad-q.grad).abs().max()))
    # Check the new loss itself trains the existing detection representation and adapter, no new model parameters.
    one.zero_grad(set_to_none=True);loss,_=pair_objective(one,pair,device);loss.backward()
    for prefix in ('detection_fusion','geometry_adapter','dino_adapter'):
        norm=sum(float(p.grad.abs().sum()) for name,p in one.named_parameters() if name.startswith(prefix) and p.grad is not None)
        assert norm>0;pair_flow[prefix]=norm
    assert all(p.grad is None for p in one.encoder.parameters())
    report['full_vs_micro']=dict(loss_abs=abs(full['loss']-micro['loss']),max_gradient_abs=maxdiff,atol=4e-5,rtol=4e-4)
    report['new_loss_gradient_paths']=pair_flow
    del one,two,op,on;torch.cuda.empty_cache()
    model=base.new_model(device);opt=optimizer(model);base.seed_all(10771)
    update(model,opt,real,aux,pair,device)
    saved=dict(model=delta_state(model),checkpoint_format='exact_nonencoder_delta_v1',source_sha256=base.SOURCE_SHA,
        model_state_sha256=base.model_state_hash(model),encoder_sha256=encoder,optimizer=copy.deepcopy(opt.state_dict()),rng=base.rng_state())
    path=ROOT/'review/preflight_artifacts'/ATTEMPT/'synthetic_delta_resume.pt';base.ref.atomic_checkpoint(path,saved)
    assert path.stat().st_size<30*1024**2
    update(model,opt,real,aux,pair2,device)
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};expected_opt=copy.deepcopy(opt.state_dict());expected_rng=base.rng_state()
    del model,opt,saved;torch.cuda.empty_cache()
    model=base.new_model(device);opt=optimizer(model);saved=torch.load(path,map_location='cpu',weights_only=False)
    strict_reconstruct(model,saved);opt.load_state_dict(saved['optimizer']);base.restore_rng(saved['rng'])
    update(model,opt,real,aux,pair2,device)
    assert same(model.state_dict(),expected) and same(opt.state_dict(),expected_opt) and same(base.rng_state(),expected_rng)
    assert base.model_state_hash(model.encoder)==encoder
    assert CALLS==3
    report['resume']=dict(checkpoint=entry(path),strict_complete_state_reconstruction=True,next_step_model_bitwise_equal=True,
        optimizer_bitwise_equal=True,RNG_bitwise_equal=True,encoder_unchanged=True,
        missing_encoder_reconstruction='Only from the signed immutable common source; complete full-state strict=True and SHA verified.')
    report['gpu']=dict(name=torch.cuda.get_device_name(),max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
    report['storage']=dict(free_GiB=require_space()/1024**3,projected36checkpoints_GiB=path.stat().st_size*36/1024**3)

if __name__=='__main__':
    calls=sum(read(p).get('synthetic_optimizer_calls',0) for p in (ROOT/'review/preflight_attempts').glob('*.json'));assert calls+3<=12
    result=dict(started_utc=utc_now(),status='RUNNING',same_author=True,independent_P1=False,real_optimizer_calls=0,heldout_real_model_forwards=0,formal_protocol=entry(ROOT/'protocol.json'))
    code=1
    try:checks(result);result['status']='PASS';code=0
    except BaseException as exc:
        result.update(status='FAIL',error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc());print(result['traceback'],flush=True)
    finally:
        result.update(completed_utc=utc_now(),synthetic_optimizer_calls=CALLS,total_preflight_calls=calls+CALLS,
            code_and_protocol=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))]+[entry(ROOT/'protocol.json')])
        atomic_json(ROOT/'review/preflight_attempts'/f'{time.time_ns()}.json',result)
        if code==0:atomic_json(ROOT/'review/preflight.json',result)
    print(json.dumps({k:result.get(k) for k in ('status','synthetic_optimizer_calls','total_preflight_calls','gpu','storage')},ensure_ascii=False),flush=True)
    raise SystemExit(code)
