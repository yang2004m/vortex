"""Paired V1 sampling intervention; old inputs and packages are read-only."""
from pathlib import Path
from datetime import datetime
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time, traceback

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / '定位头V1_邻域回归对照_20261102'
PRIOR = OLD / 'runs/20261102_172118_901984'
sys.path.insert(0, str(OLD))
from common import read, write, sha, append, utc, SOURCE_RUN
from pipeline import seed_all, memory_guard, device, features
from gpu_guard import gpu_idle_guard
from sampling import make_plans as build_plans
from adaptive_lr import LRControl,aggregate_validation_loss

CONFIG = read(ROOT/'config.json')

def validate_config():
    assert CONFIG['updates']==900 and CONFIG['batch_size']==16 and CONFIG['validation_interval']==50
    assert CONFIG['seed']==26 and CONFIG['head_initialization_seed']==27 and CONFIG['sampling_seed']==126
    assert CONFIG['policies']==['uniform','soft_curriculum'] and CONFIG['lr_modes']==['fixed','plateau']
    assert CONFIG['encoders']==['qwen','mobilenet'] and CONFIG['variant']=='v1'
    assert CONFIG['learning_rate']==.001 and CONFIG['weight_decay']==.0001
    assert CONFIG['neighbor_radius']==1 and CONFIG['neighbor_sigma']==1.
    assert CONFIG['curriculum_initial_strength']==.5 and CONFIG['curriculum_uniform_after_updates']==600
    assert CONFIG['plateau']=={'factor':.5,'patience':2,'threshold':.005,'threshold_mode':'rel','cooldown':1,'min_lr':.00001,'ema_alpha':.3}
    assert CONFIG['fixed_score_threshold']==.5 and CONFIG['localization_iou']==.5
    assert CONFIG['score_threshold_candidates']==[.2,.35,.5,.65,.8]
    assert 0<CONFIG['max_hours']<=2 and 0<CONFIG['max_run_gib']<=2 and CONFIG['min_disk_free_gib']>=20
    assert 0<CONFIG['max_cuda_allocated_gib']<=3 and not CONFIG['automatic_resume'] and not CONFIG['real_inference']

def code_binding():
    paths=[Path(__file__), OLD/'common.py',OLD/'pipeline.py',OLD/'model_v1.py',
           OLD/'vendor/models.py',OLD/'vendor/metrics.py', ROOT/'analyze.py',ROOT/'README.md',ROOT/'gpu_guard.py',
           ROOT/'config.json',ROOT/'sampling.py',ROOT/'adaptive_lr.py',ROOT/'selftest.py',ROOT/'run_all.ps1',ROOT/'continue_support.py']
    return {str(p):sha(p) for p in paths}

def budget(run):
    receipt=read(run/'run_receipt.json')
    if time.time()-receipt['started_unix']>CONFIG['max_hours']*3600:
        raise RuntimeError('Two-hour total run budget exceeded; no automatic retry')
    if shutil.disk_usage(run).free<CONFIG['min_disk_free_gib']*1024**3:
        raise RuntimeError('Free disk below 20 GiB')
    if sum(p.stat().st_size for p in run.rglob('*') if p.is_file())>CONFIG['max_run_gib']*1024**3:
        raise RuntimeError('Output exceeds 2 GiB')

def verify(run,deep=False):
    for p,d in read(run/'source_binding.json').items():
        if sha(p)!=d:raise RuntimeError('Source changed: '+p)
    for p,d in read(run/'input_binding.json').items():
        if deep or not p.endswith('.npy'):
            if sha(p)!=d:raise RuntimeError('Input changed: '+p)

def make_plans(rows):
    return build_plans(rows,CONFIG)

def prepare(run):
    import numpy as np,importlib.metadata
    write(run/'environment.json',{'python':sys.executable,'version':sys.version,
        'packages':{name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','Pillow','matplotlib']},
        'new_encoder_forwards':0,'new_optimization':0})
    old_receipt=read(PRIOR/'completion_receipt.json');assert old_receipt['status']=='PASS'
    old_source=read(PRIOR/'run_receipt.json')['source_binding']
    for rel,d in old_source.items():assert sha(OLD/rel)==d, rel
    manifest=SOURCE_RUN/'dataset/manifest.json'
    assert sha(manifest)=='e83266d0e6da601d4aa4b3d42c4e1dbd88e0e33f163c66be848caaeacfe1c61e'
    data=read(manifest);rows=data['rows'];plans,sampling_report=make_plans(rows)
    binding={str(manifest):sha(manifest),str(PRIOR/'completion_receipt.json'):sha(PRIOR/'completion_receipt.json'),
             str(PRIOR/'input_binding.json'):sha(PRIOR/'input_binding.json'),str(PRIOR/'sampling_plan.json'):sha(PRIOR/'sampling_plan.json')}
    for arm,channels in [('qwen',2560),('mobilenet',576)]:
        rp=SOURCE_RUN/arm/'feature_receipt.json';r=read(rp);binding[str(rp)]=sha(rp)
        assert r['manifest_sha256']==sha(manifest) and r['channels']==channels
        for i,row in enumerate(rows):
            p=SOURCE_RUN/arm/'features'/f"{row['id']}.npy"
            digest=sha(p);assert digest==r['sha256_by_image'][row['id']]
            a=np.load(p,allow_pickle=False,mmap_mode='r')
            assert a.shape==(channels,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
            binding[str(p)]=digest
        for name in ['history.json','initialization.json','summary.json']:
            p=PRIOR/f'{arm}_v1'/name;binding[str(p)]=sha(p)
        print(f'INPUT VERIFIED {arm}: {len(rows)} cached features',flush=True)
    write(run/'input_binding.json',binding)
    write(run/'dataset_manifest.json',data)
    for policy,plan in plans.items():write(run/f'plan_{policy}.json',plan)
    checks={}
    for policy,plan in plans.items():
        checks[policy]=[]
        for stage in range(3):
            entries=plan[stage*300:(stage+1)*300]
            ids=[i for e in entries for i in e['row_ids']]
            checks[policy].append({'stage':stage,'pool_images':entries[0]['pool_images'],
                                  'draws':len(ids),'unique_images_drawn':len(set(ids))})
    write(run/'preflight.json',{'status':'PASS','new_encoder_forwards':0,'new_optimization':0,
        'sampling_with_replacement':False,'shared_underlying_sampling_seed':126,'sampling_report':sampling_report,
        'stage_pool_and_exposure':checks,'input_files_hashed':len(binding),
        'full_random_no_validation_or_test_ids':True})
    print('PREFLIGHT PASS; every image9or10draws; exact equal exposure across policies',flush=True)

def state_digest(head):
    h=hashlib.sha256()
    for k,t in head.state_dict().items():h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def save_checkpoint(path,head,opt,state,control):
    import random,numpy as np,torch
    temp=path.with_suffix('.tmp')
    torch.save({'head':head.state_dict(),'optimizer':opt.state_dict(),'state':state.copy(),'config':CONFIG,
        'lr_control':control.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
        'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
        'manifest_sha256':'e83266d0e6da601d4aa4b3d42c4e1dbd88e0e33f163c66be848caaeacfe1c61e'},temp)
    os.replace(temp,path)

def train(run,arm,policy,lr_mode):
    import numpy as np,torch
    from model_v1 import LocalizationHead,loss_function,decode
    from vendor.metrics import evaluate,select_threshold,iou_matrix
    verify(run);budget(run)
    dev=device(CONFIG);seed_all(26)
    rows=read(run/'dataset_manifest.json')['rows'];byid={r['id']:r for r in rows}
    validation=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test']
    plan=read(run/f'plan_{policy}.json');out=run/f'{arm}_{policy}_{lr_mode}';out.mkdir()
    (out/'validation_predictions').mkdir();(out/'raw_validation').mkdir()
    head=LocalizationHead(2560 if arm=='qwen' else 576,27).to(dev)
    init=state_digest(head);assert init==read(PRIOR/f'{arm}_v1/initialization.json')['head_sha256']
    write(out/'initialization.json',{'head_sha256':init,'encoder_frozen':True,'same_as_prior_v1':True})
    opt=torch.optim.AdamW(head.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    control=LRControl(opt,lr_mode,CONFIG)
    state={'updates':0,'attempts_started':0,'arm':arm,'policy':policy,'lr_mode':lr_mode,'variant':'v1',
           'best_validation_f1':-1.,'threshold':None,'best_update':None}
    counters={'train_head_forward_images':0,'validation_head_forward_images':0,'test_head_forward_images':0,'new_encoder_forward_images':0}
    history=[];sample=hashlib.sha256();previous=None
    def predict(rs,key,raw_path=None):
        head.eval();results=[];all_obj=[];all_raw=[];loss_parts=[]
        with torch.no_grad():
            for start in range(0,len(rs),16):
                budget(run);batch=rs[start:start+16]
                obj,raw=head(features(arm,batch,dev));decoded=decode(obj,raw,'v1');counters[key]+=len(batch)
                if key=='validation_head_forward_images':
                    value,_=loss_function(obj,raw,batch,'v1',CONFIG)
                    loss_parts.append((float(value),sum(bool(r['boxes']) for r in batch)))
                if raw_path is not None:
                    all_obj.append(obj.cpu().numpy());all_raw.append(raw.cpu().numpy())
                results.extend({'id':r['id'],'image':r['image'],'group_id':r['group_id'],'family':r['family'],
                    'difficulty':r['difficulty'],'brightness':r['brightness'],'ground_truth':r['boxes'],'predictions':[p]}
                    for r,p in zip(batch,decoded))
                memory_guard(CONFIG)
        if raw_path is not None:np.savez_compressed(raw_path,objectness_logits=np.concatenate(all_obj),raw_boxes=np.concatenate(all_raw))
        return results,aggregate_validation_loss(loss_parts) if loss_parts else None
    try:
        for entry in plan:
            budget(run);batch=[byid[k] for k in entry['row_ids']];state['attempts_started']+=1
            append(out/'journal.jsonl',{'event':'batch_started','attempt':state['attempts_started'],'stage':entry['stage']})
            head.train();opt.zero_grad(set_to_none=True);used_lr=float(opt.param_groups[0]['lr'])
            obj,raw=head(features(arm,batch,dev));counters['train_head_forward_images']+=len(batch)
            loss,parts=loss_function(obj,raw,batch,'v1',CONFIG)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no replay')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
            opt.step();state['updates']+=1
            sample.update(json.dumps(entry['row_ids'],separators=(',',':')).encode())
            rec={'update':state['updates'],'stage':entry['stage'],'pass_index':entry['pass_index'],
                 'curriculum_strength':entry['strength'],'learning_rate_used':used_lr,
                 'loss':float(loss.detach()),**parts,'gradient_norm_before_clip':float(grad)}
            append(out/'journal.jsonl',{'event':'update_completed',**rec});memory_guard(CONFIG)
            if state['updates']%50==0:
                u=state['updates'];preds,val_loss=predict(validation,'validation_head_forward_images',out/'raw_validation'/f'step_{u:04}.npz')
                write(out/'validation_predictions'/f'step_{u:04}.json',preds)
                adaptive=select_threshold(preds,CONFIG['score_threshold_candidates'],.5)
                fixed=evaluate(preds,.5,.5)
                ious=[float(iou_matrix([r['predictions'][0]['xyxy']],r['ground_truth']).max()) for r in preds if r['ground_truth']]
                cells=np.array([r['predictions'][0]['selected_grid_index'] for r in preds])
                rec.update(validation_f1=adaptive['f1'],validation_threshold=adaptive['score_threshold'],
                    fixed_f1=fixed['f1'],fixed_tp=fixed['tp'],fixed_fp=fixed['fp'],fixed_fn=fixed['fn'],
                    positive_mean_top1_iou=float(np.mean(ious)),positive_median_top1_iou=float(np.median(ious)),
                    cell_switch_fraction=None if previous is None else float(np.mean(cells!=previous)),
                    f1_by_fixed_threshold={str(t):evaluate(preds,t,.5)['f1'] for t in CONFIG['score_threshold_candidates']})
                previous=cells
                rec.update(validation_loss=val_loss,**control.step(val_loss))
                if rec['lr_reduced']:append(out/'journal.jsonl',{'event':'lr_reduced','update':u,'before':used_lr,'after':rec['learning_rate_next'],'validation_loss_ema':rec['validation_loss_ema']})
                if adaptive['f1']>state['best_validation_f1']:
                    state.update(best_validation_f1=adaptive['f1'],threshold=adaptive['score_threshold'],best_update=u)
                    save_checkpoint(out/'best.pt',head,opt,state,control)
                save_checkpoint(out/'latest.pt',head,opt,state,control)
                append(out/'journal.jsonl',{'event':'validation',**rec});history.append(rec)
                write(out/'history.json',history)
                print(f'{arm}/{policy}/{lr_mode} {u}/900: F1fixed={fixed["f1"]:.4f} valLoss={val_loss:.4f} LRused={used_lr:.7f} LRnext={rec["learning_rate_next"]:.7f}',flush=True)
        final_digest=state_digest(head);test_metrics={}
        for name in ['final','best']:
            if name=='best':
                cp=torch.load(out/'best.pt',map_location=dev,weights_only=False);head.load_state_dict(cp['head'],strict=True)
            preds,_=predict(test,'test_head_forward_images');write(out/f'test_{name}_predictions.json',preds)
            test_metrics[name]={'fixed':evaluate(preds,.5,.5),'validation_selected_threshold':evaluate(preds,state['threshold'],.5)}
        write(out/'test_metrics.json',test_metrics)
        write(out/'summary.json',{'status':'completed',**state,'counters':counters,'sample_order_sha256':sample.hexdigest(),
            'initial_head_sha256':init,'final_head_sha256':final_digest,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
            'amp':False,'replay':False,'encoder_frozen':True,'real_inference':0,'lr_control':control.json_state_dict()})
        append(out/'journal.jsonl',{'event':'worker_exit','exit_code':0,'updates':state['updates']})
    except BaseException as exc:
        write(out/'failure.json',{'utc':utc(),'exception':repr(exc),**state,'counters':counters,'automatic_resume':False})
        save_checkpoint(out/'interrupted.pt',head,opt,state,control);raise

def child(run,arm,policy,lr_mode):
    check=gpu_idle_guard();label=f'{arm}_{policy}_{lr_mode}'
    log=run/'logs'/f'{label}.log';env=os.environ.copy()
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,'-B',str(__file__),'--worker','--run',str(run),'--arm',arm,'--policy',policy,'--lr-mode',lr_mode],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
        write(run/f'{label}_launch.json',{'utc':utc(),'pid':p.pid,'gpu_idle_check':check})
        try:
            with log.open(encoding='utf-8',errors='replace') as reader:
                while True:
                    try:
                        code=p.wait(timeout=1)
                        text=reader.read()
                        if text:print(text,end='',flush=True)
                        break
                    except subprocess.TimeoutExpired:
                        text=reader.read()
                        if text:print(text,end='',flush=True)
                        budget(run)
        except BaseException:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=10)
            raise
        finally:write(run/f'{label}_process_exit.json',{'utc':utc(),'pid':p.pid,'exit_code':p.returncode,'durable_wait':p.returncode is not None})
    if code:raise RuntimeError(f'{label} exited {code}; no automatic retry. See {log}')
    print('COMPLETED '+label,flush=True)

def execute(continue_remaining=False):
    owned=[];run=None
    try:
        validate_config()
        reuse=None
        if continue_remaining:
            from continue_support import checked_preparation
            reuse=checked_preparation()
        for path in [ROOT/'active_run.lock',ROOT.parent/'localization_head_gpu.lock']:
            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'owner':str(ROOT),'utc':utc()},f)
            owned.append(path)
        guard=gpu_idle_guard()
        run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True);(run/'logs').mkdir();(run/'source').mkdir()
        write(run/'run_receipt.json',{'utc':utc(),'started_unix':time.time(),'driver_pid':os.getpid(),'planned_updates':7200,
            'planned_new_updates':5400 if reuse else 7200,'reused_prior_updates':1800 if reuse else 0,
            'explicit_user_continue_remaining_flag':continue_remaining,
            'new_encoder_forwards':0,'real_inference':0,'gpu_idle_check':guard,'automatic_resume':False})
        write(run/'config.json',CONFIG);write(run/'source_binding.json',code_binding())
        for i,(name,d) in enumerate(code_binding().items()):shutil.copy2(name,run/'source'/f'{i:02}_{Path(name).name}')
        write(ROOT/'latest_run.json',{'run':str(run),'status':'running'});print('RUN '+str(run),flush=True)
        result=subprocess.run([sys.executable,'-B',str(ROOT/'selftest.py'),'--out',str(run/'cpu_selftest.json')],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=120)
        write(run/'cpu_selftest_process_exit.json',{'exit_code':result.returncode,'durable_wait':True})
        if result.returncode:raise RuntimeError('CPU selftest failed; no GPU worker started')
        prepare(run);budget(run)
        reused_labels=[]
        if reuse:
            from continue_support import install_reuse
            reuse=install_reuse(run);reused_labels=reuse['reused_labels']
            print('REUSED prior1800updates; original exits0and1 retained; no replay',flush=True)
        for arm in CONFIG['encoders']:
            for policy in CONFIG['policies']:
                for lr_mode in CONFIG['lr_modes']:
                    if f'{arm}_{policy}_{lr_mode}' in reused_labels:continue
                    child(run,arm,policy,lr_mode)
        verify(run,deep=True)
        remaining=max(1,CONFIG['max_hours']*3600-(time.time()-read(run/'run_receipt.json')['started_unix']))
        result=subprocess.run([sys.executable,'-B',str(ROOT/'analyze.py'),'--run',str(run)],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=remaining)
        write(run/'analysis_process_exit.json',{'utc':utc(),'exit_code':result.returncode,'durable_wait':True})
        if result.returncode:raise RuntimeError('Analysis failed; training preserved')
        verify(run,deep=True);budget(run)
        write(run/'completion_receipt.json',{'utc':utc(),'status':'PASS','total_group_updates':7200,
            'formal_updates_this_run':5400 if reuse else 7200,'reused_prior_updates':1800 if reuse else 0,'new_encoder_forwards':0,
            'real_inference':0,'new_workers_durable_exit_0':True,
            'reused_original_exit_codes':reuse['original_process_exit_codes'] if reuse else {},'integrity_audit_sha256':sha(run/'integrity_audit.json'),
            'report_sha256':sha(run/'自适应衰减对照报告.html'),'scope':'technical completion; single-seed factorial synthetic comparison'})
        write(ROOT/'latest_run.json',{'run':str(run),'status':'completed'});print('ALL COMPLETED '+str(run),flush=True)
        if CONFIG['open_report_when_complete'] and os.name=='nt':os.startfile(str(run/'自适应衰减对照报告.html'))
    except BaseException as exc:
        if run:
            write(run/'failure.json',{'utc':utc(),'exception':repr(exc),'traceback':traceback.format_exc(),'automatic_resume':False})
            write(ROOT/'latest_run.json',{'run':str(run),'status':'failed'})
        raise
    finally:
        if run:write(run/'driver_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':0 if (run/'completion_receipt.json').exists() else 1})
        for path in reversed(owned):path.unlink()

def main():
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1')
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--run');p.add_argument('--arm');p.add_argument('--policy');p.add_argument('--lr-mode');p.add_argument('--check-only',action='store_true');p.add_argument('--continue-remaining',action='store_true');args=p.parse_args()
    validate_config()
    if args.check_only:
        out=ROOT/'checks'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
        result=subprocess.run([sys.executable,'-B',str(ROOT/'selftest.py'),'--out',str(out/'selftest.json')],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},timeout=120)
        if result.returncode:raise RuntimeError('CPU selftest failed')
        prepare(out)
        write(out/'cpu_check.json',{'status':'PASS','new_gpu_forwards':0,'formal_optimization':0,'source_binding':code_binding()})
        print('CPU CHECK PASS '+str(out));return
    if args.worker:
        lock=read(ROOT/'active_run.lock');assert lock['owner']==str(ROOT)
        assert args.arm in CONFIG['encoders'] and args.policy in CONFIG['policies'] and args.lr_mode in CONFIG['lr_modes']
        run=Path(args.run).resolve()
        assert read(ROOT/'latest_run.json')['run']==str(run)
        train(run,args.arm,args.policy,args.lr_mode)
    else:execute(args.continue_remaining)

if __name__=='__main__':main()
