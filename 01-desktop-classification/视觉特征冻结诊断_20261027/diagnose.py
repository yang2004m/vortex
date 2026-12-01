"""Read-only frozen Qwen visual diagnosis. No Qwen training or generation.
Usage: python -B diagnose.py prepare|extract|analyze
"""
from pathlib import Path
import sys, os, json, hashlib, time, csv, math, traceback, platform
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parent
B=Path('D:/classification/MD知识单组B1200步实验_20261026')
OLD=Path('D:/classification/教师接口试测_20261023')
H=ROOT.parent/'B1200人工审查汇总_20261027'
MODEL=OLD/'assets/qwen3_vl_4b'
DEP=Path('D:/classification/领域文本长程预算对照_20261024/deps')
STAGES=['pre6','pre12','pre18','pre24','post6','post12','post18','post24']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def event(kind,**kw):
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),event=kind,**kw),ensure_ascii=False)+'\n')
    print(json.dumps(dict(event=kind,**kw),ensure_ascii=False),flush=True)
def csvout(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
    assert not (ROOT/'freeze.json').exists(),'Already prepared; never overwrite frozen protocol'
    import numpy as np
    src=[B/'protocol.json',B/'data/train.json',B/'data/development_labels.json',B/'results/gallery.json',
         B/'review/pilot_visual_cases.json',B/'review/integrity_audit.json',B/'review/supervisor_exit.json',
         B/'review/train_wrapper_exit.json',H/'人工判断快照.json',H/'逐框人工判断.csv',H/'人工审查汇总.json',
         OLD/'asset_manifest.json',OLD/'smoke_test.py',B/'code/runtime.py',
         OLD/'.venv/Lib/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py',
         MODEL/'config.json',MODEL/'preprocessor_config.json']
    assert read(B/'review/integrity_audit.json')['state']=='PASS'
    for f in ['worker_exit.json','audit_exit.json','supervisor_exit.json','train_wrapper_exit.json']:
        e=read(B/'review'/f)
        assert e['worker_launcher_exit_code' if f=='worker_exit.json' else 'exit_code']==0
    records=[];rows=[]
    for split,file in [('train','train.json'),('development','development_labels.json')]:
        for r in read(B/'data'/file)['records']:
            r=dict(r,split=split);records.append(r)
            src.append(B/r['path'])
            for j,box in enumerate(r['boxes']):
                rows.append(dict(key=f'{r["id"]}:reference:{j}',image_id=r['id'],split=split,kind='reference_positive',
                    box=box,reference_positive=1,human_judgment='',note='',group_id=r['group_id']))
    train=[r for r in rows if r['split']=='train']
    ordered=sorted(train,key=lambda r:((r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]),r['key']))
    templates=[ordered[int(q*(len(ordered)-1))] for q in [.2,.4,.6,.8]]
    for r in records:
        if r['boxes']:continue
        assert r['annotation_origin']=='human_confirmed_negative',r
        for j,t in enumerate(templates):
            rows.append(dict(key=f'{r["id"]}:negative_control:{j}',image_id=r['id'],split=r['split'],
                kind='confirmed_negative_control',box=t['box'],reference_positive=0,human_judgment='',note='',group_id=r['group_id']))
    with (H/'逐框人工判断.csv').open(encoding='utf-8-sig',newline='') as f:
        humans=list(csv.DictReader(f))
    recmap={r['id']:r for r in records};gallery={r['id']:r for r in read(B/'results/gallery.json')['records']}
    for h in humans:
        r=recmap[h['image_id']];assert r['split']=='development' and h['image_sha256']==r['sha256']
        pred=gallery[r['id']]['predictions']['1200:B_knowledge']
        assert h['output_sha256']==pred['output_sha256']
        j=int(h['prediction_number'])-1;box=[float(h[k]) for k in ['x1','y1','x2','y2']]
        assert np.max(np.abs(np.asarray(box)-pred['parsed']['boxes'][j]))<1e-7
        rows.append(dict(key=f'{r["id"]}:human_prediction:{j}',image_id=r['id'],split='development',
            kind='human_prediction',box=box,reference_positive=None,human_judgment=h['human_judgment'],
            note=h['note_image_level'],group_id=r['group_id']))
    assert len(records)==321 and len(humans)==48
    tr={d for r in records if r['split']=='train' for d in r['dates']}
    dv={d for r in records if r['split']=='development' for d in r['dates']};assert not tr&dv
    for r in records:assert sha(B/r['path'])==r['sha256']
    for e in read(OLD/'asset_manifest.json')['entries']:
        p=MODEL/e['name'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'];src.append(p)
    protocol=dict(title='冻结Qwen视觉表示诊断（一次有界执行）',date='2026-10-27',
        authorization='用户：可以，做一次诊断。只做冻结提取与CPU小探测器；不启动后续Qwen微调。',
        base_model=str(MODEL),revision=read(B/'protocol.json')['revision'],base_runtime='same NF4/fp16 as B, eval/inference_mode',
        visual_indexes_zero_based=[5,11,17,23],pre_dimensions=1024,post_dimensions=2560,
        input=dict(min_pixels=50176,max_pixels=200704,grid_thw=[1,28,28],image_size=[448,448]),
        spatial=dict(native_pre_grid=[28,28],comparison_grid=[14,14],merge=2,
          pooling='exact fractional cell overlap; pre 2x2 mean to14x14 for fair pre/post sampling; native28 stored separately',
          no_claim_minimum_detectable_size=True),
        counts=dict(base_images=321,development_images=46,human_reviewed_predictions=48,reference_ROIs=338,
          negative_control_ROIs=56,brightness_variants=92,repeat_fixture=1,expected_visual_calls=414),
        perturbation=dict(type='uint8 RGB gamma',gamma=[.8,1.2],scope='46development images; same full context/ROIs',
           interpretation='numerical perturbation stability, not physical or semantic truth'),
        negative_control=dict(templates=[dict(key=t['key'],box=t['box']) for t in templates],
           meaning='only previously human-confirmed fully negative images; no unboxed-region pseudo-negatives'),
        probe=dict(type='CPU logistic regression',projection='fixed Gaussian seed26,32dimensions per stage; concat reproject32 for equal-capacity fusion',
          normalize='train-only standardization then unit L2',C=1.0,max_iter=1000,class_weight='balanced',
          target='annotated positive RoIs vs confirmed-negative-image control RoIs; NOT vortex vs hard-mimic classification',
          readout_parameters=33,no_Qwen_updates=True,selection='all8stages plus2fusion reported, no post-hoc tuning',
          evaluation='previously used46development; ROC-AUC ranking only, no detection correctness predictions',
          limitations='10train/4development negative images; repeated RoIs correlated; no new independent test'),
        budget=dict(max_wall_seconds=3600,max_visual_calls=414,max_output_bytes=1024**3,max_GPU_allocated_MiB=4600,
          Qwen_optimizer_updates=0,language_forwards=0,generation_calls=0,automatic_resume=False),
        prohibitions=['No F1/TP/FP/FN/IoU correctness scoring','No semantic negative from incorrect-box review',
          'No attention/heatmap causal explanation','No modification of old experiment or annotation','No automatic fine-tuning launch'])
    dump(ROOT/'protocol.json',protocol);dump(ROOT/'images.json',records);dump(ROOT/'regions.json',rows)
    counts=[]
    for split in ['train','development']:
        rr=[r for r in records if r['split']==split]
        counts.append(dict(split=split,images=len(rr),date_groups=len({r['group_id'] for r in rr}),
            confirmed_negative_images=sum(not r['boxes'] for r in rr),reference_boxes=sum(len(r['boxes']) for r in rr),
            negative_date_groups=len({r['group_id'] for r in rr if not r['boxes']})))
    dump(ROOT/'data_profile.json',dict(counts=counts,human_labels={s:sum(h['human_judgment']==s for h in humans) for s in ['correct','incorrect','uncertain']},
        human_error_is_not_semantic_negative=True,date_overlap=[],all_image_sha_pass=True))
    dump(ROOT/'figure_contract.json',dict(claim='Identify representation readability and perturbation sensitivity, without causal/physical correctness claims',
       figures=['paired per-image gamma cosine: eight stages','descriptive human review distributions and effective spatial support',
                'fixed linear readout rank separation, image-cluster uncertainty','four preselected original-image + feature similarity case plates'],
       cmap='cividis, cosine colorbar fixed[-1,1]',backend='matplotlib Agg',exports=['PNG300dpi','PDF','source CSV'],
       no_mean_only_bars=True,no_tSNE_proof=True,no_per_panel_color_rescaling=True))
    src+=list(ROOT.glob('*.py'))+[ROOT/'protocol.json',ROOT/'images.json',ROOT/'regions.json',ROOT/'data_profile.json',ROOT/'figure_contract.json']
    entries=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(src),key=str)]
    dump(ROOT/'freeze.json',dict(time_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),entries=entries,
        note='Sources read-only; fresh diagnosis outputs in this directory only'))
    event('prepared',images=len(records),regions=len(rows),protocol_sha256=sha(ROOT/'protocol.json'),binding_sha256=sha(ROOT/'freeze.json'),profile=counts)

def verify():
    for e in read(ROOT/'freeze.json')['entries']:
        assert Path(e['path']).stat().st_size==e['bytes'] and sha(e['path'])==e['sha256'],e['path']

def extract():
    assert not (ROOT/'extraction_receipt.json').exists() and not (ROOT/'extract_started.json').exists(),'No automatic replay'
    verify();P=read(ROOT/'protocol.json');records=read(ROOT/'images.json');regions=read(ROOT/'regions.json')
    for n in ['cache','tmp','cases','features']: (ROOT/n).mkdir(exist_ok=True)
    for k in ['HF_HOME','TORCH_HOME','XDG_CACHE_HOME']:os.environ[k]=str(ROOT/'cache')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',
                      TEMP=str(ROOT/'tmp'),TMP=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0,str(DEP))
    import torch,numpy as np
    from PIL import Image
    from transformers import Qwen3VLForConditionalGeneration,AutoProcessor,BitsAndBytesConfig
    torch.set_num_threads(4);torch.manual_seed(26);torch.cuda.manual_seed_all(26)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    t0=time.perf_counter();dump(ROOT/'extract_started.json',dict(pid=os.getpid(),start_unix=time.time(),binding_sha256=sha(ROOT/'freeze.json')))
    calls=0;completed=0
    try:
        event('loading_frozen_model')
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,
             device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
        model.eval();model.requires_grad_(False);visual=model.model.visual
        assert not any(p.requires_grad for p in model.parameters())
        assert visual.deepstack_visual_indexes==[5,11,17] and len(visual.blocks)==24
        proc=AutoProcessor.from_pretrained(str(MODEL),min_pixels=50176,max_pixels=200704,local_files_only=True,trust_remote_code=False)
        proc.image_processor.min_pixels=50176;proc.image_processor.max_pixels=200704
        proc.image_processor.size={'shortest_edge':50176,'longest_edge':200704}
        def state_digest():
            h=hashlib.sha256()
            for name,value in sorted(visual.state_dict().items()):
                v=value.detach().cpu().contiguous();h.update(name.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.view(torch.uint8).numpy().tobytes())
            return h.hexdigest()
        before=state_digest();capture={};handles=[]
        for idx,layer in zip([5,11,17,23],[6,12,18,24]):
            handles.append(visual.blocks[idx].register_forward_hook(lambda mod,args,out,k=f'pre{layer}':capture.__setitem__(k,out.detach().float().cpu().numpy())))
        for idx,layer in enumerate([6,12,18]):
            handles.append(visual.deepstack_merger_list[idx].register_forward_hook(lambda mod,args,out,k=f'post{layer}':capture.__setitem__(k,out.detach().float().cpu().numpy())))
        handles.append(visual.merger.register_forward_hook(lambda mod,args,out:capture.__setitem__('post24',out.detach().float().cpu().numpy())))
        def ordered(raw,h=28,w=28,m=2):return raw.reshape(1,h//m,w//m,m,m,-1).transpose(0,1,3,2,4,5).reshape(h,w,-1)
        fixture=np.array([0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15])[:,None]
        assert np.array_equal(ordered(fixture,4,4).ravel(),np.arange(16))
        def weights(box,n):
            x1,y1,x2,y2=np.asarray(box,dtype=float)/440*n
            q=np.arange(n);wx=np.maximum(0,np.minimum(q+1,x2)-np.maximum(q,x1));wy=np.maximum(0,np.minimum(q+1,y2)-np.maximum(q,y1))
            z=wy[:,None]*wx[None,:];assert z.sum()>0;return z/z.sum()
        pools={};global_pools={};input_rows=[];nuisance=[];roi_meta=[]
        rs={r['id']:[(j,x) for j,x in enumerate(regions) if x['image_id']==r['id']] for r in records}
        caseids={r['id'] for r in read(B/'review/pilot_visual_cases.json')['records']}
        caseids.add('I6abb1b49b6d79d3034f7') # additional known human size error, reported separately
        native_rows={};mempeak=0
        def run_image(r,gamma=1.,repeat=False):
            nonlocal calls,completed,mempeak
            assert calls<414 and time.perf_counter()-t0<3600
            ident=r['id'];tag='base' if gamma==1 else f'gamma{gamma}'
            im=Image.open(B/r['path']).convert('RGB');a=np.asarray(im)
            if gamma!=1:a=np.rint(255*(a.astype(np.float32)/255)**gamma).clip(0,255).astype(np.uint8);im=Image.fromarray(a)
            inputs=proc.image_processor(images=[im],return_tensors='pt')
            assert inputs['image_grid_thw'].tolist()==[[1,28,28]]
            ph=hashlib.sha256(inputs['pixel_values'].contiguous().numpy().tobytes()).hexdigest()
            capture.clear();calls+=1;event('visual_start',n=calls,id=ident,variant=tag,repeat=repeat)
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                out=visual(inputs['pixel_values'].to('cuda:0',dtype=visual.dtype),grid_thw=inputs['image_grid_thw'].to('cuda:0'))
            torch.cuda.synchronize();completed+=1;del out
            assert set(capture)==set(STAGES)
            mempeak=max(mempeak,torch.cuda.max_memory_allocated()/2**20);assert mempeak<4600
            maps={};native={}
            for s,v in capture.items():
                assert np.isfinite(v).all()
                if s.startswith('pre'):
                    v=ordered(v);native[s]=v;maps[s]=v.reshape(14,2,14,2,-1).mean(axis=(1,3))
                else:maps[s]=v.reshape(14,14,-1)
            if repeat:
                previous=np.load(ROOT/'cases'/f'{ident}_maps.npz')
                delta={s:float(np.max(np.abs(maps[s]-previous[s].astype(np.float32)))) for s in STAGES}
                assert max(delta.values())==0,delta
                event('repeat_verified',max_abs_delta=delta);return
            input_rows.append(dict(image_id=ident,variant=tag,pixel_sha256=ph,grid='1x28x28',width=440,height=440))
            for s,m in maps.items():
                pools.setdefault((tag,s),[]);global_pools.setdefault((tag,s),[]).append((ident,m.mean(axis=(0,1))))
            for j,reg in rs[ident]:
                box=reg['box'];w14=weights(box,14);w28=weights(box,28)
                for s,m in maps.items():pools[(tag,s)].append((j,(m*w14[:,:,None]).sum(axis=(0,1))))
                for s,m in native.items():native_rows.setdefault((tag,s),[]).append((j,(m*w28[:,:,None]).sum(axis=(0,1))))
                if gamma==1:
                    x1,y1,x2,y2=box;c=a[max(0,int(y1)):min(440,int(math.ceil(y2))),max(0,int(x1)):min(440,int(math.ceil(x2)))].astype(float)/255
                    gray=c.mean(axis=2)
                    nuisance.append((j,[x1/440,y1/440,x2/440,y2/440,*c.mean(axis=(0,1)).tolist(),*c.std(axis=(0,1)).tolist(),
                         float(np.abs(np.diff(gray,axis=0)).mean()) if gray.shape[0]>1 else 0,float(np.abs(np.diff(gray,axis=1)).mean()) if gray.shape[1]>1 else 0]))
                    roi_meta.append(dict(key=reg['key'],image_id=ident,kind=reg['kind'],split=reg['split'],human_judgment=reg['human_judgment'],
                        width=x2-x1,height=y2-y1,area=(x2-x1)*(y2-y1),area_in_14grid_cells=(x2-x1)*(y2-y1)/440**2*196,
                        effective_cells14=float(1/(w14*w14).sum()),effective_cells28=float(1/(w28*w28).sum())))
            if gamma==1 and ident in caseids:np.savez_compressed(ROOT/'cases'/f'{ident}_maps.npz',**maps,**{k+'_native':v for k,v in native.items()})
            event('visual_done',n=calls,id=ident,variant=tag,regions=len(rs[ident]))
        for r in records:run_image(r)
        for r in records:
            if r['split']=='development':
                for gamma in [.8,1.2]:run_image(r,gamma)
        first=next(r for r in records if r['id'] in caseids);run_image(first,repeat=True)
        for (tag,s),v in pools.items():
            v=sorted(v);np.savez_compressed(ROOT/'features'/f'{tag}_{s}.npz',indices=np.array([a for a,b in v]),features=np.stack([b for a,b in v]).astype(np.float32))
        for (tag,s),v in native_rows.items():
            v=sorted(v);np.savez_compressed(ROOT/'features'/f'{tag}_{s}_native28.npz',indices=np.array([a for a,b in v]),features=np.stack([b for a,b in v]).astype(np.float32))
        for (tag,s),v in global_pools.items():
            np.savez_compressed(ROOT/'features'/f'{tag}_{s}_global.npz',ids=np.array([a for a,b in v]),features=np.stack([b for a,b in v]).astype(np.float32))
        nuisance.sort();np.savez_compressed(ROOT/'features/nuisance.npz',indices=np.array([a for a,b in nuisance]),features=np.array([b for a,b in nuisance]))
        csvout(ROOT/'pixel_inputs.csv',input_rows);csvout(ROOT/'region_geometry.csv',sorted(roi_meta,key=lambda r:r['key']))
        after=state_digest();assert before==after
        assert calls==completed==414
        assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
        for h in handles:h.remove()
        import importlib.metadata as meta
        receipt=dict(state='PASS',visual_calls_started=calls,visual_calls_completed=completed,base=321,gamma=92,repeat=1,
             Qwen_optimizer_updates=0,language_forwards=0,generation_calls=0,grad_enabled=False,all_parameters_frozen=True,
             visual_state_sha_before=before,visual_state_sha_after=after,identical_state=True,repeat_max_difference=0,
             spatial_fixture_pass=True,peak_allocated_MiB=mempeak,wall_seconds=time.perf_counter()-t0,
             versions={n:meta.version(n) for n in ['torch','transformers','bitsandbytes','numpy','scikit-learn','matplotlib']},
             binding_sha256=sha(ROOT/'freeze.json'),script_sha256=sha(__file__),
             B_comparison='B visual weights were frozen, so no second independent B visual extractor was fabricated',
             feature_files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted((ROOT/'features').glob('*.npz'))])
        dump(ROOT/'extraction_receipt.json',receipt);event('extraction_complete',calls=calls,seconds=receipt['wall_seconds'],peak_MiB=mempeak)
    except BaseException as e:
        dump(ROOT/f'extraction_failure_{int(time.time())}.json',dict(error=repr(e),traceback=traceback.format_exc(),calls_started=calls,calls_completed=completed,automatic_resume=False))
        raise

def analyze():
    assert read(ROOT/'extraction_receipt.json')['state']=='PASS'
    import numpy as np
    from sklearn.preprocessing import StandardScaler,normalize
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
    records=read(ROOT/'images.json');rows=read(ROOT/'regions.json');recmap={r['id']:r for r in records};N=len(rows)
    def features(s,tag='base'):
        z=np.load(ROOT/'features'/f'{tag}_{s}.npz');return z['indices'],z['features'].astype(float)
    X={};D=[]
    for s in STAGES:
        ii,x=features(s);assert np.array_equal(ii,np.arange(N));X[s]=x
    train=np.array([j for j,r in enumerate(rows) if r['split']=='train' and r['kind']!='human_prediction'])
    dev=np.array([j for j,r in enumerate(rows) if r['split']=='development' and r['kind']!='human_prediction'])
    y=np.array([r['reference_positive'] if r['reference_positive'] is not None else -1 for r in rows])
    assert set(y[train])==set(y[dev])=={0,1}
    stable=[];human=[];represent=[]
    for si,s in enumerate(STAGES):
        # Similarity measures are descriptive; original frozen representations, no class assignment.
        xn=normalize(X[s]);proto=normalize(X[s][train[y[train]==1]].mean(axis=0,keepdims=True))[0]
        rank=[]
        for gamma in [.8,1.2]:
            ii,z=features(s,f'gamma{gamma}');co=(normalize(z)*xn[ii]).sum(axis=1)
            for k,v in zip(ii,co):
                stable.append(dict(stage=s,gamma=gamma,key=rows[k]['key'],image_id=rows[k]['image_id'],kind=rows[k]['kind'],cosine=float(v)))
        for j,r in enumerate(rows):
            if r['kind']=='human_prediction':human.append(dict(stage=s,key=r['key'],image_id=r['image_id'],human_judgment=r['human_judgment'],
                cosine_to_train_positive_mean=float(xn[j]@proto),feature_norm=float(np.linalg.norm(X[s][j]))))
        z=np.load(ROOT/'features'/f'base_{s}_global.npz');g=z['features'].astype(float);u=np.linalg.svd(g-g.mean(axis=0),compute_uv=False)
        frac=u*u/np.sum(u*u);represent.append(dict(stage=s,global_feature_dim=g.shape[1],image_count=len(g),
            global_effective_rank=float(np.exp(-np.sum(frac[frac>0]*np.log(frac[frac>0])))),variance_PC1=float(frac[0]),
            variance_top10=float(frac[:10].sum())))
    csvout(ROOT/'brightness_stability.csv',stable);csvout(ROOT/'human_box_feature_descriptors.csv',human);csvout(ROOT/'representation_variance.csv',represent)
    # Fixed readout: all transformations learned from training only; dev never tunes weights or C.
    fixed={};transform={}
    for si,s in enumerate(STAGES):
        rng=np.random.default_rng(26+si);R=rng.normal(size=(X[s].shape[1],32))/math.sqrt(32)
        Z=X[s]@R;sc=StandardScaler().fit(Z[train]);fixed[s]=normalize(sc.transform(Z));transform[s]=(R,sc.mean_,sc.scale_)
    for label,st in [('pre_fusion',['pre6','pre12','pre18','pre24']),('post_fusion',['post6','post12','post18','post24'])]:
        cat=np.concatenate([fixed[s] for s in st],axis=1);R=np.random.default_rng(2026).normal(size=(128,32))/math.sqrt(32)
        z=cat@R;sc=StandardScaler().fit(z[train]);fixed[label]=normalize(sc.transform(z));transform[label]=(R,sc.mean_,sc.scale_)
    nu=np.load(ROOT/'features/nuisance.npz');assert np.array_equal(nu['indices'],np.arange(N))
    for label,z in [('geometry_only',nu['features'][:,:4]),('geometry_brightness_edges',nu['features'])]:
        sc=StandardScaler().fit(z[train]);fixed[label]=normalize(sc.transform(z));transform[label]=(np.eye(z.shape[1]),sc.mean_,sc.scale_)
    results=[];scores={};models={};fititers={}
    groups=sorted({rows[i]['group_id'] for i in dev})
    for label,z in fixed.items():
        clf=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=1000,random_state=26).fit(z[train],y[train]);fititers[label]=int(clf.n_iter_[0])
        assert clf.n_iter_[0]<1000
        score=clf.decision_function(z[dev]);scores[label]=score;au=float(roc_auc_score(y[dev],score))
        # Date-cluster bootstrap. Few negative dates => exploratory interval only.
        rng=np.random.default_rng(260);boot=[]
        for k in range(1000):
            drawn=rng.choice(groups,len(groups),replace=True)
            ids=np.concatenate([np.array([j for j,i in enumerate(dev) if rows[i]['group_id']==g]) for g in drawn])
            if len(np.unique(y[dev][ids]))==2:boot.append(roc_auc_score(y[dev][ids],score[ids]))
        ci=np.quantile(boot,[.025,.975]);
        results.append(dict(stage=label,train_positive=int(sum(y[train]==1)),train_negative=int(sum(y[train]==0)),
            development_positive=int(sum(y[dev]==1)),development_negative=int(sum(y[dev]==0)),readout_parameters=z.shape[1]+1,
            development_AUROC=au,date_cluster_bootstrap_low=float(ci[0]),date_cluster_bootstrap_high=float(ci[1]),valid_bootstraps=len(boot),
            target='reference-positive versus confirmed-negative control; not hard-negative optical morphology'))
        R,mean,scale=transform[label];models.update({label+'_coef':clf.coef_,label+'_intercept':clf.intercept_,label+'_projection':R,label+'_mean':mean,label+'_scale':scale})
    csvout(ROOT/'linear_readout_results.csv',results);np.savez_compressed(ROOT/'linear_readouts.npz',**models)
    csvout(ROOT/'readout_development_scores.csv',[dict(key=rows[i]['key'],image_id=rows[i]['image_id'],date_group=rows[i]['group_id'],
        reference_positive=int(y[i]),**{k:float(s[j]) for k,s in scores.items()}) for j,i in enumerate(dev)])
    # Context-independent geometry is a nuisance baseline, not a morphology claim.
    fig,ax=plt.subplots(figsize=(10.7,5.8),layout='constrained')
    for j,r in enumerate(results):
        color='#0072B2' if r['stage'].startswith('pre') else '#D55E00' if r['stage'].startswith('post') else '#666666'
        ax.errorbar(r['development_AUROC'],j,xerr=[[r['development_AUROC']-r['date_cluster_bootstrap_low']],[r['date_cluster_bootstrap_high']-r['development_AUROC']]],fmt='o',color=color,capsize=3)
    ax.set_yticks(range(len(results)),[r['stage'] for r in results]);ax.invert_yaxis();ax.axvline(.5,color='gray',ls='--',lw=1)
    ax.set(xlim=(0,1.01),xlabel='Development ROI ranking AUROC (date-cluster bootstrap 95% interval)',
           title='Frozen features: annotated positives versus confirmed-negative-image controls\n10 train / 4 development negative images; not a new blind test')
    for ext in ['png','pdf']:fig.savefig(ROOT/f'01_readout_ranking.{ext}')
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    image_stability=[]
    for a,gamma in zip(axs,[.8,1.2]):
        series=[]
        for si,s in enumerate(STAGES):
            rr=[r for r in stable if r['stage']==s and r['gamma']==gamma]
            ids=sorted({r['image_id'] for r in rr});v=np.array([np.mean([r['cosine'] for r in rr if r['image_id']==i]) for i in ids]);series.append(v)
            for ident,value in zip(ids,v):image_stability.append(dict(stage=s,gamma=gamma,image_id=ident,mean_ROI_cosine=float(value)))
            jitter=np.random.default_rng(26).uniform(-.12,.12,len(v));a.scatter(si+jitter,v,s=10,alpha=.4,color='#0072B2' if s.startswith('pre') else '#D55E00')
        a.boxplot(series,positions=np.arange(8),widths=.5,showfliers=False,medianprops={'color':'black'})
        a.set_xticks(range(8),STAGES,rotation=45);a.set(ylim=(0,1.005),ylabel='Same-ROI feature cosine',title=f'Gamma {gamma}: 46 paired images')
    for ext in ['png','pdf']:fig.savefig(ROOT/f'02_brightness_stability.{ext}')
    plt.close(fig);csvout(ROOT/'brightness_per_image.csv',image_stability)
    geom=list(csv.DictReader((ROOT/'region_geometry.csv').open(encoding='utf-8-sig')));gmap={r['key']:r for r in geom}
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.5),layout='constrained')
    for j,label in enumerate(['correct','incorrect']):
        rr=[r for r in rows if r['kind']=='human_prediction' and r['human_judgment']==label]
        vv=np.array([float(gmap[r['key']]['effective_cells14']) for r in rr]);axs[0].scatter(j+np.random.default_rng(26).uniform(-.15,.15,len(vv)),vv,label=f'Human {label} (n={len(vv)})',color=['#0072B2','#D55E00'][j],alpha=.75)
    axs[0].set_xticks([0,1],['Human correct','Human incorrect']);axs[0].set(ylabel='Effective 14x14 cells (fractional ROI pooling)',title='Spatial support of reviewed boxes');axs[0].legend(fontsize=8)
    for j,s in enumerate(STAGES):
        for k,label in enumerate(['correct','incorrect']):
            v=[r['cosine_to_train_positive_mean'] for r in human if r['stage']==s and r['human_judgment']==label]
            axs[1].scatter(j+(k-.5)*.22+np.random.default_rng(26).uniform(-.03,.03,len(v)),v,s=9,alpha=.5,color=['#0072B2','#D55E00'][k])
    axs[1].set_xticks(range(8),STAGES,rotation=45);axs[1].set(ylim=(-1,1),ylabel='Cosine to train-positive mean',title='Descriptive only: incorrect box != non-vortex')
    for ext in ['png','pdf']:fig.savefig(ROOT/f'03_human_boxes.{ext}')
    plt.close(fig)
    # Five real case plates: first four predetermined, fifth the saved size-error note.
    caseids=[r['id'] for r in read(B/'review/pilot_visual_cases.json')['records']]+['I6abb1b49b6d79d3034f7']
    prototype={s:normalize(X[s][train[y[train]==1]].mean(axis=0,keepdims=True))[0] for s in STAGES}
    for ident in caseids:
        r=recmap[ident];maps=np.load(ROOT/'cases'/f'{ident}_maps.npz');fig,axs=plt.subplots(2,5,figsize=(14,6.2),layout='constrained')
        for ax in axs.ravel():ax.set_axis_off()
        original=np.asarray(Image.open(B/r['path']).convert('RGB'))
        axs[0,0].imshow(original);axs[0,0].set_title('Original + human-reviewed B boxes',fontsize=9)
        for reg in rows:
            if reg['image_id']==ident and reg['kind']=='human_prediction':
                x1,y1,x2,y2=reg['box'];col='#0072B2' if reg['human_judgment']=='correct' else '#D55E00'
                axs[0,0].add_patch(plt.Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=col,lw=1.3))
        axs[1,0].imshow(original);axs[1,0].set_title('Legacy reference boxes (may be incomplete)',fontsize=9)
        for box in r['boxes']:
            x1,y1,x2,y2=box;axs[1,0].add_patch(plt.Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='#009E73',lw=1.3))
        for row,prefix in enumerate(['pre','post']):
            for col,l in enumerate([6,12,18,24],1):
                s=f'{prefix}{l}';m=maps[s].astype(float);unit=m/np.maximum(np.linalg.norm(m,axis=2,keepdims=True),1e-12)
                heat=np.einsum('hwc,c->hw',unit,prototype[s]);v=axs[row,col].imshow(heat,cmap='cividis',vmin=-1,vmax=1,extent=(0,440,440,0),interpolation='nearest')
                axs[row,col].set_title(f'{s}: cosine to positive mean',fontsize=9)
        fig.colorbar(v,ax=axs[:,1:].ravel().tolist(),shrink=.75,label='Feature cosine [-1,1], same scale; not probability')
        fig.suptitle(r['filename']+' | frozen NF4 Qwen | descriptive map, not a causal explanation',fontsize=11)
        fig.savefig(ROOT/'cases'/f'{ident}_plate.png',dpi=200);plt.close(fig)
    summary=dict(state='PASS',probe_fits=len(results),CPU_probe_iterations=fititers,Qwen_updates=0,
        probe_results=results,representation_variance=represent,
        stability_median={s:{str(g):float(np.median([r['mean_ROI_cosine'] for r in image_stability if r['stage']==s and r['gamma']==g])) for g in [.8,1.2]} for s in STAGES},
        human_geometry={l:dict(n=sum(r['kind']=='human_prediction' and r['human_judgment']==l for r in rows),
            median_cells14=float(np.median([float(gmap[r['key']]['effective_cells14']) for r in rows if r['kind']=='human_prediction' and r['human_judgment']==l]))) for l in ['correct','incorrect']},
        plate_count=5,predetermined_cases=4,additional_known_size_error=1,
        no_automatic_detection_correctness=True,no_F1=True,no_thresholded_probe_predictions=True,
        no_semantic_labels_from_incorrect_reviews=True,blind_test=False)
    dump(ROOT/'analysis_summary.json',summary);event('analysis_complete',probe_fits=len(results),case_plates=5)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ['prepare','extract','analyze']
    {'prepare':prepare,'extract':extract,'analyze':analyze}[sys.argv[1]]()
