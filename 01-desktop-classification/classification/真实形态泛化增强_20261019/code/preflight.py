"""Local executable augmentation checks; three synthetic-only optimizer calls."""
import copy,time,traceback,pickle
from study import *
from augmentation import parameters,apply,warp,transformed_boxes,acceptable
from torch.nn import functional as F
CALLS=0


def same(a,b):
    if torch.is_tensor(a):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def optimizer(model):
    o=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001,weight_decay=.01)
    def counted(opt,args,kwargs):
        global CALLS
        CALLS+=1
    o.register_step_post_hook(counted);return o


def fixtures(step):
    # Reuse pinned synthetic targets only, not real GT for preflight updates.
    from preflight_parent import fixture
    real,high,aux,files=fixture()
    augmented=dict(high)
    im=[];bb=[]
    for i in range(4):
        pp=parameters(19017,step,'fixture'+str(i),high['boxes'][i])
        x,b=apply(high['image'][i],high['boxes'][i],pp);im.append(x);bb.append(b)
    augmented['image']=torch.stack(im);augmented['boxes']=bb
    return augmented,aux


def coordinate_checks():
    im=torch.zeros(3,448,448);im[:,150:180,100:120]=1.
    moved=warp(im,1.,8.,-4.)
    expected=torch.zeros_like(im);expected[:,146:176,108:128]=1.
    torch.testing.assert_close(moved,expected,atol=5e-5,rtol=0.)
    assert transformed_boxes([[100.,150.,120.,180.]],1.,8.,-4.)==[[108.,146.,128.,176.]]
    assert not acceptable(transformed_boxes([[0.,0.,20.,20.]],1.,-1.,0.))
    assert acceptable([[0.,0.,20.,20.]])
    pp=dict(enabled=False)
    a,b=apply(im,[[100.,150.,120.,180.]],pp)
    assert torch.equal(a,im) and b==[[100.,150.,120.,180.]]
    npstate=pickle.dumps(np.random.get_state());ts=torch.get_rng_state().clone()
    boxes=[[100.,150.,120.,180.]];pp=parameters(26,4,'fixture',boxes)
    a,b=apply(im,boxes,pp);aa,bb=apply(im,boxes,pp)
    assert torch.equal(a,aa) and b==bb and pickle.dumps(np.random.get_state())==npstate and torch.equal(ts,torch.get_rng_state())
    assert torch.equal(a[0],a[1]) and torch.equal(a[1],a[2])
    checks=0;enabled=0;fallback=0
    legacy={x['id']:x for x in records()}
    for path in sorted((ROOT/'data/plans').glob('*.json')):
        plan=read(path);fold=plan['fold'];seed=plan['seed']
        for step,row in enumerate(plan['plans'],1):
            assert row['step']==step and row['seed']==seed
            assert all(legacy[i]['fold']!=fold for i in row['sample_ids'])
            for ident,p in zip(row['sample_ids'],row['augmentation_parameters']):
                r=legacy[ident];boxes=base.scale_boxes(r['boxes'],r['width'],r['height'],448)
                assert parameters(seed,step,ident,boxes)==p
                new=transformed_boxes(boxes,p['scale'],p['tx'],p['ty'])
                assert len(new)==len(boxes) and acceptable(new)
                checks+=1;enabled+=int(p['enabled']);fallback+=int(p['affine_fallback'])
    assert checks==21600
    return dict(integer_translation_maxerror=float((moved-expected).abs().max()),identity_exact=True,stateless_exact=True,
        global_RNG_unchanged=True,monochrome_preserved=True,all_training_presentations_checked=checks,
        augmented_presentations=enabled,affine_fallback_presentations=fallback,no_boxes_clipped_or_dropped=True,date_exclusion=True)


def preview():
    from PIL import Image,ImageDraw
    directory=ROOT/'review/preflight_artifacts';directory.mkdir(exist_ok=True)
    rr=sorted([r for r in records() if r['fold']!=0],key=lambda r:digest(dict(id=r['id'],purpose='aug_preview')))[:4]
    canvas=Image.new('RGB',(448*4,510*2),'white');draw=ImageDraw.Draw(canvas);metadata=[]
    for j,r in enumerate(rr):
        original=base.record_image(r,448);boxes=base.scale_boxes(r['boxes'],r['width'],r['height'],448)
        step=next(s for s in range(1,30) if parameters(26,s,r['id'],boxes)['enabled'])
        pp=parameters(26,step,r['id'],boxes);aug,newboxes=apply(original,boxes,pp)
        row,col=divmod(j,2)
        for v,(image,bb,label) in enumerate([(original,boxes,'original training image'),(aug,newboxes,'augmented, all GT retained')]):
            x=(col*2+v)*448;y=row*510
            rgb=Image.fromarray(np.round(image.numpy().transpose(1,2,0)*255).astype(np.uint8))
            pen=ImageDraw.Draw(rgb)
            for box in bb:pen.rectangle(box,outline=(0,180,255),width=2)
            canvas.paste(rgb,(x,y+40));draw.text((x+6,y+5),Path(r['path']).name,fill='black');draw.text((x+6,y+21),label,fill='black')
        metadata.append(dict(id=r['id'],train_fold=0,parameters=pp,source=entry(r['path']),boxes_before=boxes,boxes_after=newboxes))
    path=directory/'augmentation_preview.png';assert not path.exists();canvas.save(path,dpi=(150,150))
    atomic_json(directory/'augmentation_preview.json',dict(image=entry(path),cases=metadata,heldout_real_inference=False))
    return entry(path)


def checks(report):
    # Isolated alias avoids importing this file as the parent's preflight module.
    import importlib.util
    spec=importlib.util.spec_from_file_location('preflight_parent',PARENT/'code/preflight.py')
    module=importlib.util.module_from_spec(spec);sys.modules['preflight_parent']=module;spec.loader.exec_module(module)
    torch.set_num_threads(4);base.seed_all(771)
    report['coordinates']=coordinate_checks();report['preview']=preview()
    high,aux=fixtures(1);high2,aux2=fixtures(2)
    device=torch.device('cuda');one=base.new_model(device);two=base.new_model(device)
    before=base.model_state_hash(one);encoder=base.model_state_hash(one.encoder)
    assert before==base.model_state_hash(two)
    assert {r['initial_model_state_sha256'] for r in read(ROOT/'data/control_references.json')['runs']}=={before}
    op,on=optimizer(one),optimizer(two)
    full=detector.backward_objective(one,op,high,aux,device,448,4,2)
    micro=detector.backward_objective(two,on,high,aux,device,448,2,1)
    assert abs(full['loss']-micro['loss'])<2e-5
    maxdiff=0.
    for (name,p),(qn,q) in zip(one.named_parameters(),two.named_parameters()):
        assert name==qn
        if p.grad is None or q.grad is None:assert p.grad is None and q.grad is None;continue
        torch.testing.assert_close(p.grad,q.grad,atol=3e-5,rtol=3e-4,msg=name)
        maxdiff=max(maxdiff,float((p.grad-q.grad).abs().max()))
    report['full_vs_micro']=dict(loss_abs=abs(full['loss']-micro['loss']),max_gradient_abs=maxdiff,atol=3e-5,rtol=3e-4)
    del one,two,op,on;torch.cuda.empty_cache()
    model=base.new_model(device);opt=optimizer(model);base.seed_all(771)
    detector.update(model,opt,high,aux,device,size=448)
    path=ROOT/'review/preflight_artifacts/synthetic_resume.pt'
    base.ref.atomic_checkpoint(path,dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=base.rng_state()))
    detector.update(model,opt,high2,aux2,device,size=448)
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};expected_opt=copy.deepcopy(opt.state_dict());expected_rng=base.rng_state()
    del model,opt;torch.cuda.empty_cache()
    model=base.new_model(device);opt=optimizer(model);saved=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer']);base.restore_rng(saved['rng'])
    detector.update(model,opt,high2,aux2,device,size=448)
    assert same(model.state_dict(),expected) and same(opt.state_dict(),expected_opt) and same(base.rng_state(),expected_rng)
    assert base.model_state_hash(model.encoder)==encoder
    report['resume']=dict(checkpoint=entry(path),next_step_model_bitwise_equal=True,optimizer_bitwise_equal=True,RNG_bitwise_equal=True,encoder_unchanged=True)
    report['gpu']=dict(name=torch.cuda.get_device_name(),max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
    assert CALLS==3
    print('PASS all21600 box transforms/date exclusion, pixel convention, gradients, actual CUDA update and exact resumed next update.',flush=True)


if __name__=='__main__':
    oldcalls=sum(read(p).get('synthetic_optimizer_calls',0) for p in (ROOT/'review/preflight_attempts').glob('*.json'))
    assert oldcalls+3<=12
    result=dict(started_utc=utc_now(),status='RUNNING',formal_protocol=entry(ROOT/'protocol.json'),same_author=True,independent_P1=False,
        real_optimizer_calls=0,heldout_real_model_forwards=0)
    code=1
    try:checks(result);result['status']='PASS';code=0
    except BaseException as exc:
        result.update(status='FAIL',error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc());print(result['traceback'],flush=True)
    finally:
        result.update(completed_utc=utc_now(),synthetic_optimizer_calls=CALLS,total_preflight_calls=oldcalls+CALLS,
            code_and_protocol=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))]+[entry(ROOT/'protocol.json')])
        atomic_json(ROOT/'review/preflight_attempts'/f'{time.time_ns()}.json',result)
        if code==0:atomic_json(ROOT/'review/preflight.json',result)
    print(json.dumps({k:result.get(k) for k in ('status','synthetic_optimizer_calls','total_preflight_calls','gpu')},ensure_ascii=False),flush=True)
    raise SystemExit(code)
