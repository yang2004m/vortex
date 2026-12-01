"""Manual one-command paired ablation. All GPU workers run serially and are awaited."""
from pathlib import Path
from datetime import datetime
import argparse, csv, hashlib, json, os, platform, shutil, subprocess, sys, time, traceback
from common import ROOT, SOURCE_EXPERIMENT, SOURCE_RUN, REAL_SOURCE, read,write,sha,append,utc,binding,Budget,verify_bound_inputs,verify_own_source

EXPECTED_MANIFEST='e83266d0e6da601d4aa4b3d42c4e1dbd88e0e33f163c66be848caaeacfe1c61e'
EXPECTED_VENDOR={'models.py':'1963367e97b10bee0e1d61a46c98f899e8cc7217e4fcb7bacfb506c784957603','metrics.py':'1b55ea8b50a0c6b90bf13ae87dd5e3d83cfe16e39345150ac71e632e1d8ffff1'}

def validate_config(c):
    assert c['synthetic_only_training'] and not c['real_labels_for_training_or_selection'] and not c['automatic_resume']
    assert c['steps_per_stage']==300 and c['validation_interval']==50 and c['batch_size']==16
    assert c['curriculum_group_limits']==[32,128,256] and c['neighbor_radius']==1 and c['neighbor_sigma']==1.
    assert c['training_variants']==['baseline','v1'] and c['encoders']==['qwen','mobilenet']
    assert c['grid_size']==14 and c['image_size']==448 and c['original_size']==440 and c['localization_iou']==.5
    assert c['max_hours']<=2 and c['max_run_gib']<=2 and c['min_disk_free_gib']>=20
    assert 0<c['max_hours'] and 0<c['max_run_gib'] and 0<c['max_cuda_allocated_gib']<=3
    assert c['learning_rate']>0 and c['weight_decay']>=0 and c['neighbor_sigma']>0
    assert c['score_threshold_candidates'] and all(0<t<1 for t in c['score_threshold_candidates'])

def prepare_inputs(out,c):
    """Hash every reused feature and image, no encoder forward; freeze the old sampling order."""
    validate_config(c)
    import importlib.metadata
    environment={k:importlib.metadata.version(k) for k in ['torch','torchvision','numpy','Pillow','scipy','transformers','safetensors','accelerate']}
    assert environment['transformers']==read(SOURCE_RUN/'qwen/encoder_receipt.json')['transformers_version']
    assert environment['torchvision']==read(SOURCE_RUN/'mobilenet/encoder_receipt.json')['torchvision_version']
    write(out/'environment_cpu_inventory.json',{'utc':utc(),'python':sys.executable,'platform':platform.platform(),'packages':environment,'cuda_initialized':False})
    metadata={};all_files={}
    def add(path,expected=None,meta=False):
        path=Path(path).resolve();digest=sha(path)
        if expected and digest!=expected:raise RuntimeError(f'Source SHA mismatch: {path}')
        all_files[str(path)]=digest
        if meta:metadata[str(path)]=digest
        return digest
    for name,expected in EXPECTED_VENDOR.items():add(ROOT/'vendor'/name,expected,True)
    manifest=SOURCE_RUN/'dataset/manifest.json';add(manifest,EXPECTED_MANIFEST,True)
    data=read(manifest);rows=data['rows'];byid={r['id']:r for r in rows}
    assert len(rows)==2304 and len(byid)==2304
    assert {s:sum(r['split']==s for r in rows) for s in ['train','validation','test']}=={'train':1536,'validation':384,'test':384}
    parentsets={s:{r['parent_group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert all(not parentsets[a]&parentsets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    for r in rows:add(SOURCE_RUN/'dataset'/r['image'],r['image_sha256'])
    import numpy as np
    for arm,channels in [('qwen',2560),('mobilenet',576)]:
        receipt_path=SOURCE_RUN/arm/'feature_receipt.json';add(receipt_path,meta=True);receipt=read(receipt_path)
        assert receipt['manifest_sha256']==EXPECTED_MANIFEST and receipt['forward_images']==2304
        assert receipt['channels']==channels and receipt['optimization_updates']==0 and receipt['grid_size']==14
        add(SOURCE_RUN/arm/'encoder_receipt.json',meta=True)
        hashes=receipt['sha256_by_image'];assert set(hashes)==set(byid)
        for i,r in enumerate(rows):
            path=SOURCE_RUN/arm/'features'/f"{r['id']}.npy";add(path,hashes[r['id']])
            a=np.load(path,allow_pickle=False,mmap_mode='r')
            assert a.shape==(channels,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
            if i%512==0:print(f'CPU source verification {arm}: {i}/{len(rows)}',flush=True)
    schedule=[]
    for arm in c['encoders']:
        sp=SOURCE_RUN/arm/'sampling_schedule.jsonl';add(sp,meta=True)
        entries=[json.loads(line) for line in sp.read_text(encoding='utf-8').splitlines()]
        compact=[{'update':r['update'],'stage':r['stage'],'row_ids':r['row_ids']} for r in entries]
        assert len(compact)==900
        if schedule:assert compact==schedule
        else:schedule=compact
    train_groups=sorted({r['group_id'] for r in rows if r['split']=='train'})
    for i,b in enumerate(schedule):
        assert b['update']==i+1 and b['stage']==i//300 and len(b['row_ids'])==16
        allowed=set(train_groups[:c['curriculum_group_limits'][b['stage']]])
        assert all(byid[r]['split']=='train' and byid[r]['group_id'] in allowed and byid[r]['difficulty']<=b['stage'] for r in b['row_ids'])
    real_manifest=REAL_SOURCE/'selection_manifest.json';add(real_manifest,meta=True)
    real=read(real_manifest)['records'];assert len(real)==30 and len({r['id'] for r in real})==30
    assert sum(bool(r['known_boxes']) for r in real)==20
    for r in real:add(REAL_SOURCE/r['input_copy'],r['sha256'])
    add(SOURCE_RUN/'resolved_config.json',meta=True)
    qpath=Path(read(SOURCE_RUN/'resolved_config.json')['qwen_model_path'])
    er=read(SOURCE_RUN/'qwen/encoder_receipt.json')
    add(qpath/'config.json',er['config_sha256'],True);add(qpath/'preprocessor_config.json',er['preprocessor_sha256'],True)
    index=qpath/'model.safetensors.index.json';add(index,er['index_sha256'],True)
    for name in er['weight_source_shards']:add(qpath/name,meta=True)
    mobile=read(SOURCE_RUN/'mobilenet/encoder_receipt.json')
    for name,digest in mobile['weights_sha256'].items():add(SOURCE_EXPERIMENT/'assets/torchhub/checkpoints'/name,digest,True)
    write(out/'input_binding.json',{'metadata':metadata,'all_files':all_files,'synthetic_images':2304,'reused_features':4608,'real_images':30,'new_encoder_forwards':0})
    write(out/'sampling_plan.json',schedule)
    write(out/'source_dataset_manifest.json',data)
    write(out/'real_selection_manifest.json',{'records':real,'source_sha256':sha(real_manifest),'role':'development evaluation only; incomplete labels possible'})
    write(out/'preflight_cpu.json',{'utc':utc(),'status':'PASS','hashed_input_files':len(all_files),'formal_updates':0,'gpu_forward_images':0,'sampling_updates_per_arm':900,'real_labels_used_for_training':False})

DESKTOP_PROCESSES={'explorer.exe','searchhost.exe','startmenuexperiencehost.exe','textinputhost.exe',
    'applicationframehost.exe','shellexperiencehost.exe','snippingtool.exe','notepad.exe','lockapp.exe',
    'shellhost.exe','acrobat.exe','windowsterminal.exe','chatgpt.exe','codex.exe','dwm.exe','chrome.exe',
    'msedge.exe','msedgewebview2.exe','wechatappex.exe','weixin.exe','wechat.exe','qqmusic.exe',
    'taskmgr.exe','v2rayn.exe','dji studio.exe'}

def classify_gpu_processes(processes,names):
    accepted=[];blocked=[]
    for proc in processes:
        name=names.get(int(proc['pid']),'').lower()
        # Windows WDDM labels even Explorer/browser graphics processes C+G.
        # An unresolved PID is never taken as proof of exit or idle state.
        if proc['type']=='G' or (proc['type']=='C+G' and name in DESKTOP_PROCESSES):
            accepted.append({**proc,'resolved_name':name,'classification':'desktop_graphics'})
        else:blocked.append({**proc,'resolved_name':name,'classification':'compute_or_unresolved'})
    return accepted,blocked

def gpu_idle_guard():
    import xml.etree.ElementTree as ET
    if (SOURCE_EXPERIMENT/'active_run.lock').exists():raise RuntimeError('Original experiment has an active lock; verify its exit before starting')
    command=shutil.which('nvidia-smi')
    if not command:raise RuntimeError('nvidia-smi unavailable; cannot verify exclusive GPU use')
    r=subprocess.run([command,'-q','-x'],capture_output=True,text=True,timeout=20)
    if r.returncode:raise RuntimeError('GPU process check failed: '+r.stderr)
    processes=[{'pid':int(p.findtext('pid')),'type':p.findtext('type','unknown')} for p in ET.fromstring(r.stdout).findall('.//processes/process_info')]
    names={}
    if processes and os.name=='nt':
        ps=shutil.which('powershell.exe')
        if not ps:raise RuntimeError('PowerShell unavailable for read-only WDDM process identity check')
        result=subprocess.run([ps,'-NoProfile','-NonInteractive','-Command','Get-CimInstance Win32_Process | Select-Object ProcessId,Name | ConvertTo-Json -Compress'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30)
        if result.returncode:raise RuntimeError('Read-only process identity check failed; no GPU worker started')
        records=json.loads(result.stdout);records=records if isinstance(records,list) else [records]
        names={int(p['ProcessId']):p['Name'] for p in records}
    accepted,blocked=classify_gpu_processes(processes,names)
    if blocked:raise RuntimeError('GPU has compute or unresolved processes; no concurrent launch: '+json.dumps(blocked,ensure_ascii=False))
    return {'utc':utc(),'method':'nvidia-smi XML + read-only CIM identity on Windows','accepted_desktop_processes':accepted,'blocked_compute_processes':blocked}

def child(run,label,args,c,cpu=False):
    env=os.environ.copy()
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    else:gpu_check=gpu_idle_guard()
    logpath=run/'logs'/f'{label}.log';started=time.time()
    print('START '+label,flush=True)
    with logpath.open('w',encoding='utf-8') as log:
        p=subprocess.Popen([sys.executable,'-B',*args],cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
        write(run/f'{label}_launch.json',{'utc':utc(),'pid':p.pid,'argv':[sys.executable,'-B',*args],'cpu_only':cpu,'gpu_idle_check':None if cpu else gpu_check})
        interrupted=None
        try:
            with logpath.open('r',encoding='utf-8',errors='replace') as reader:
                while True:
                    try:
                        code=p.wait(timeout=1)
                        remaining=reader.read()
                        if remaining:print(remaining,end='',flush=True)
                        break
                    except subprocess.TimeoutExpired:
                        text=reader.read()
                        if text:print(text,end='',flush=True)
                        Budget(run,c).check()
        except BaseException as exc:
            interrupted=repr(exc)
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=10)
            code=p.returncode
            raise
        finally:
            write(run/f'{label}_process_exit.json',{'utc':utc(),'pid':p.pid,'exit_code':p.returncode,'elapsed_seconds':time.time()-started,'interruption':interrupted,'durable_process_wait':p.returncode is not None})
    if code:raise RuntimeError(f'{label} exited {code}; inspect {logpath}. No automatic retry.')
    print(f'COMPLETED {label}; log: {logpath}',flush=True)

def seed_all(seed):
    import random,numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True);torch.set_num_threads(4)

def device(c):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent CPU training')
    free,total=torch.cuda.mem_get_info()
    if free<2*1024**3:raise RuntimeError('Less than 2 GiB free CUDA memory')
    torch.cuda.reset_peak_memory_stats()
    return torch.device('cuda:0')

def memory_guard(c):
    import torch
    if torch.cuda.max_memory_allocated()>c['max_cuda_allocated_gib']*1024**3:raise RuntimeError('CUDA allocation budget exceeded')

def features(arm,rows,dev):
    import numpy as np,torch
    a=np.stack([np.load(SOURCE_RUN/arm/'features'/f"{r['id']}.npy",allow_pickle=False) for r in rows])
    return torch.from_numpy(a).to(device=dev,dtype=torch.float32)

def save_checkpoint(path,head,optimizer,state,c):
    import random,numpy as np,torch
    tmp=path.with_suffix('.tmp')
    torch.save({'head':head.state_dict(),'optimizer':optimizer.state_dict(),'state':state.copy(),'config':c,
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'manifest_sha256':EXPECTED_MANIFEST},tmp)
    os.replace(tmp,path)

def train(run,arm,variant,c):
    import torch
    from model_v1 import LocalizationHead,loss_function,decode
    from vendor.metrics import evaluate,select_threshold
    verify_own_source(run);verify_bound_inputs(run)
    dev=device(c);seed_all(c['seed']);budget=Budget(run,c)
    out=run/f'{arm}_{variant}';out.mkdir(exist_ok=False)
    rows=read(run/'source_dataset_manifest.json')['rows'];byid={r['id']:r for r in rows};plan=read(run/'sampling_plan.json')
    validation=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test']
    head=LocalizationHead(2560 if arm=='qwen' else 576,c['head_initialization_seed']).to(dev)
    optimizer=torch.optim.AdamW(head.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    def digest(shared=False):
        h=hashlib.sha256()
        for k,t in head.state_dict().items():
            if shared and k.startswith('adapter.'):continue
            h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    write(out/'initialization.json',{'head_sha256':digest(),'shared_head_sha256':digest(True),'seed':c['head_initialization_seed'],'channels':2560 if arm=='qwen' else 576,'trainable_parameters':sum(p.numel() for p in head.parameters()),'encoder_frozen':True,'width_height_and_score_loss_unchanged':True})
    counters={'train_head_forward_images':0,'validation_head_forward_images':0,'test_head_forward_images':0,'new_encoder_forward_images':0}
    state={'updates':0,'attempts_started':0,'variant':variant,'arm':arm,'best_validation_f1':-1.,'threshold':None,'best_update':None}
    history=[];sample_digest=hashlib.sha256()
    def predict(rs,key):
        head.eval();results=[]
        with torch.no_grad():
            for start in range(0,len(rs),c['batch_size']):
                budget.check();batch=rs[start:start+c['batch_size']]
                obj,raw=head(features(arm,batch,dev));preds=decode(obj,raw,variant);counters[key]+=len(batch);memory_guard(c)
                results.extend({'id':r['id'],'image':r['image'],'group_id':r['group_id'],'family':r['family'],'difficulty':r['difficulty'],'brightness':r['brightness'],'ground_truth':r['boxes'],'predictions':[p]} for r,p in zip(batch,preds))
        return results
    try:
        for entry in plan:
            budget.check();batch=[byid[k] for k in entry['row_ids']]
            state['attempts_started']+=1
            append(out/'journal.jsonl',{'event':'batch_started','attempt':state['attempts_started'],'stage':entry['stage']})
            head.train();optimizer.zero_grad(set_to_none=True)
            obj,raw=head(features(arm,batch,dev));counters['train_head_forward_images']+=len(batch)
            loss,parts=loss_function(obj,raw,batch,variant,c)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no update or replay')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True)
            optimizer.step();state['updates']+=1
            sample_digest.update(json.dumps(entry['row_ids'],separators=(',',':')).encode())
            record={'update':state['updates'],'stage':entry['stage'],'loss':float(loss.detach()),**parts,'gradient_norm_before_clip':float(grad)}
            append(out/'journal.jsonl',{'event':'update_completed',**record});history.append(record)
            memory_guard(c)
            if state['updates']%c['validation_interval']==0:
                preds=predict(validation,'validation_head_forward_images');metric=select_threshold(preds,c['score_threshold_candidates'],c['localization_iou'])
                record.update(validation_f1=metric['f1'],validation_threshold=metric['score_threshold'])
                if metric['f1']>state['best_validation_f1']:
                    state.update(best_validation_f1=metric['f1'],threshold=metric['score_threshold'],best_update=state['updates'])
                    save_checkpoint(out/'best.pt',head,optimizer,state,c);write(out/'validation_at_best.json',preds);write(out/'best_validation_metrics.json',metric)
                save_checkpoint(out/'latest.pt',head,optimizer,state,c)
                write(out/'history.json',history)
                append(out/'journal.jsonl',{'event':'validation','update':state['updates'],'f1':metric['f1'],'threshold':metric['score_threshold']})
                print(f"{arm}/{variant}: {state['updates']}/900, validation F1={metric['f1']:.4f}",flush=True)
        checkpoint=torch.load(out/'best.pt',map_location=dev,weights_only=False)
        assert checkpoint['state']['variant']==variant and checkpoint['manifest_sha256']==EXPECTED_MANIFEST
        head.load_state_dict(checkpoint['head'],strict=True)
        predictions=predict(test,'test_head_forward_images');metric=evaluate(predictions,state['threshold'],c['localization_iou'])
        write(out/'test_predictions.json',predictions);write(out/'test_metrics.json',metric)
        write(out/'summary.json',{'status':'completed','arm':arm,'variant':variant,**state,'counters':counters,'test':metric,'sample_order_sha256':sample_digest.hexdigest(),'best_checkpoint_sha256':sha(out/'best.pt'),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'amp':False,'automatic_replay':False,'selection':'synthetic validation only; earliest update wins F1 ties, higher threshold wins within-update ties'})
        append(out/'journal.jsonl',{'event':'worker_exit','exit_code':0,'updates':state['updates']})
    except BaseException as exc:
        # Preserve completed count; a killed process may not reach this handler, so journal stays authoritative.
        write(out/'failure.json',{'utc':utc(),'exception':repr(exc),**state,'counters':counters,'automatic_resume':False})
        save_checkpoint(out/'interrupted.pt',head,optimizer,state,c)
        raise

def real_readout(run,arm,c):
    import numpy as np,torch
    from PIL import Image
    from vendor.models import QwenEncoder,MobileEncoder
    from model_v1 import LocalizationHead,decode
    verify_own_source(run);verify_bound_inputs(run)
    dev=device(c);seed_all(c['seed']);budget=Budget(run,c)
    out=run/'real_readout'/arm;out.mkdir(parents=True,exist_ok=False);(out/'features').mkdir();(out/'raw').mkdir()
    qpath=read(SOURCE_RUN/'resolved_config.json')['qwen_model_path']
    encoder=QwenEncoder(qpath,dev) if arm=='qwen' else MobileEncoder(dev,SOURCE_EXPERIMENT/'assets')
    expected=read(SOURCE_RUN/arm/'encoder_receipt.json')
    keys=['config_sha256','preprocessor_sha256','loaded_vision_tensor_sha256'] if arm=='qwen' else ['weights_url','weights_sha256']
    assert all(encoder.receipt[k]==expected[k] for k in keys)
    write(out/'encoder_receipt.json',encoder.receipt)
    rows=read(run/'real_selection_manifest.json')['records'];encoder_count=0
    for r in rows:
        budget.check();p=REAL_SOURCE/r['input_copy'];assert sha(p)==r['sha256']
        with Image.open(p) as im:feature=encoder.encode([im],c['image_size'])
        assert feature.shape==(1,2560 if arm=='qwen' else 576,14,14) and torch.isfinite(feature).all()
        np.save(out/'features'/f"{r['id']}.npy",feature[0].cpu().numpy().astype('float16'),allow_pickle=False)
        encoder_count+=1;memory_guard(c)
        append(out/'journal.jsonl',{'event':'encoder_forward','images':encoder_count,'optimization':0,'id':r['id']})
    del feature,encoder;torch.cuda.empty_cache()
    def state_sha(head):
        h=hashlib.sha256()
        for k,t in head.state_dict().items():h.update(k.encode());h.update(t.cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    for variant in c['training_variants']:
        checkpoint=torch.load(run/f'{arm}_{variant}'/'best.pt',map_location=dev,weights_only=False)
        head=LocalizationHead(2560 if arm=='qwen' else 576,c['head_initialization_seed']).to(dev)
        head.load_state_dict(checkpoint['head'],strict=True);head.eval().requires_grad_(False);before=state_sha(head)
        threshold=checkpoint['state']['threshold'];preds=[]
        with torch.no_grad():
            for r in rows:
                budget.check();a=np.load(out/'features'/f"{r['id']}.npy",allow_pickle=False)
                obj,raw=head(torch.from_numpy(a[None]).to(dev,dtype=torch.float32));p=decode(obj,raw,variant)[0]
                np.savez_compressed(out/'raw'/f"{r['id']}_{variant}.npz",objectness_logits=obj[0,0].cpu().numpy(),raw_boxes=raw[0].cpu().numpy())
                preds.append({'id':r['id'],'index':r['preview_index'],'filename':r['filename'],'image_sha256':r['sha256'],'known_boxes':r['known_boxes'],'candidate':p,'threshold':threshold,'output_present':p['score']>=threshold})
                memory_guard(c)
                append(out/'journal.jsonl',{'event':'head_forward','variant':variant,'images':len(preds),'optimization':0,'id':r['id']})
        assert state_sha(head)==before
        write(out/f'predictions_{variant}.json',preds)
        write(out/f'receipt_{variant}.json',{'images':30,'optimization':0,'head_unchanged_sha256':before,'checkpoint_sha256':sha(run/f'{arm}_{variant}'/'best.pt'),'threshold':threshold,'real_labels_used_for_training_or_selection':False})
        del head,checkpoint;torch.cuda.empty_cache()
    write(out/'completion.json',{'status':'completed','new_real_encoder_forward_images':encoder_count,'new_real_head_forward_images':60,'new_real_optimization':0})

def check_only():
    c=read(ROOT/'config.json');out=ROOT/'checks'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
    r=subprocess.run([sys.executable,'-B',str(ROOT/'selftest.py'),'--out',str(out/'selftest.json')],cwd=str(ROOT),env=env)
    if r.returncode:raise RuntimeError('CPU selftest failed')
    prepare_inputs(out,c)
    write(out/'check_completion.json',{'status':'PASS','source_binding':binding(),'new_gpu_forward':0,'formal_updates':0,'scope':'CPU-only; GPU runtime and formal training not started'})
    print('CHECK ONLY PASS: '+str(out),flush=True)

def execute():
    c=read(ROOT/'config.json');validate_config(c)
    initial_gpu_check=gpu_idle_guard()
    if shutil.disk_usage(ROOT).free<c['min_disk_free_gib']*1024**3:raise RuntimeError('Insufficient free disk')
    run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True);(run/'logs').mkdir();(run/'source').mkdir()
    write(ROOT/'active_run.lock',{'pid':os.getpid(),'utc':utc(),'run':str(run)})
    write(run/'gpu_idle_before_start.json',initial_gpu_check)
    write(run/'run_receipt.json',{'utc':utc(),'started_unix':time.time(),'pid':os.getpid(),'python':sys.executable,'source_binding':binding(),'formal_updates_planned':3600,'new_synthetic_encoder_forward_images':0,'new_real_encoder_forward_images_planned':60,'real_head_forward_images_planned':120,'max_hours_including_all_phases':c['max_hours']})
    for rel in binding():
        dest=run/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    write(run/'resolved_config.json',c);write(ROOT/'latest_run.json',{'run':str(run),'status':'running'})
    print('RUN: '+str(run),flush=True)
    try:
        child(run,'cpu_selftest',[str(ROOT/'selftest.py'),'--out',str(run/'selftest.json')],c,cpu=True)
        prepare_inputs(run,c);Budget(run,c).check(True)
        for arm in c['encoders']:
            for variant in c['training_variants']:
                child(run,f'{arm}_{variant}',[str(ROOT/'pipeline.py'),'--worker','train','--run',str(run),'--arm',arm,'--variant',variant],c)
        for arm in c['encoders']:
            child(run,f'real_{arm}',[str(ROOT/'pipeline.py'),'--worker','real','--run',str(run),'--arm',arm],c)
        child(run,'report_audit',[str(ROOT/'reports.py'),'--run',str(run)],c,cpu=True)
        verify_own_source(run);verify_bound_inputs(run,deep=True);Budget(run,c).check(True)
        write(run/'completion_receipt.json',{'utc':utc(),'status':'PASS','formal_updates':3600,'new_synthetic_encoder_forwards':0,'new_real_encoder_forwards':60,'new_real_head_forwards':120,'new_real_optimization':0,'cpu_audit_sha256':sha(run/'integrity_audit.json'),'report_sha256':sha(run/'结果总览.html'),'real_f1':None,'real_f1_reason':'possible missing annotations; no unmatched prediction treated as FP'})
        write(ROOT/'latest_run.json',{'run':str(run),'status':'completed'})
        print('ALL COMPLETED: '+str(run/'结果总览.html'),flush=True)
        if c['open_report_when_complete'] and os.name=='nt':os.startfile(str(run/'结果总览.html'))
    except BaseException as exc:
        write(run/'failure.json',{'utc':utc(),'exception':repr(exc),'traceback':traceback.format_exc(),'automatic_resume':False,'all_children_waited_or_terminated':True})
        write(ROOT/'latest_run.json',{'run':str(run),'status':'failed','evidence':str(run/'failure.json')})
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');p.add_argument('--worker',choices=['train','real']);p.add_argument('--run');p.add_argument('--arm',choices=['qwen','mobilenet']);p.add_argument('--variant',choices=['baseline','v1']);args=p.parse_args()
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if args.worker:
        if not args.run or not args.arm:raise ValueError('Worker requires a bound run and arm')
        run=Path(args.run).resolve();c=read(run/'resolved_config.json')
        # A worker cannot be launched independently of the currently running manual driver.
        lock=read(ROOT/'active_run.lock')
        if lock.get('run')!=str(run):raise RuntimeError('Worker run does not own active lock')
        if args.worker=='train':
            if not args.variant:raise ValueError('Missing variant')
            train(run,args.arm,args.variant,c)
        else:real_readout(run,args.arm,c)
        return
    if args.check_only:check_only();return
    lock=ROOT/'active_run.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    # Root-level GPU claim shared by future localization-head trials. Never steal stale locks.
    shared=ROOT.parent/'localization_head_gpu.lock';shared_fd=None
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'utc':utc(),'run':None},f)
        shared_fd=os.open(shared,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        with os.fdopen(shared_fd,'w',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'utc':utc(),'owner':str(ROOT)},f)
        shared_fd=-1
        execute()
    finally:
        if shared_fd is not None and shared_fd==-1:shared.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)

if __name__=='__main__':main()
