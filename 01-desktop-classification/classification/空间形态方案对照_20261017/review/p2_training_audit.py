"""Independent P2: read-only signatures, training records, strict restore and predictions.

Run with D:\\CodexEnvs\\classification\\python.exe -B review/p2_training_audit.py.
Writes only review/p2_training_audit.json and review/p2_training_audit.log.
Does not call any production runner/evaluator writer, retrain, repair or select weights.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONHASHSEED', '2026')
import csv, gc, hashlib, json, math, random, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'review'
sys.path.insert(0, str(ROOT / 'code'))
import common
import morphology_model as mm

OUT = REVIEW / 'p2_training_audit.json'
LOG = REVIEW / 'p2_training_audit.log'
EXPECTED_P1 = '7804c9e86730ddfe0b46138f651504e45fcd2cac9319c2382557c659f225f6cc'
EXPECTED_BINDING = '8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33'
START = datetime.now(timezone.utc).isoformat()
T0 = time.perf_counter()
report = dict(status='RUNNING', started_at=START, reviewer='independent P2 training audit subagent',
    command=[sys.executable, '-B', str(Path(__file__).resolve())], root=str(ROOT),
    check_count=0, failures=[], evidence_sha256={}, runs=[],
    fixed_forward_batches=[list(range(i,i+4)) for i in (0,460,1088)],
    strict_policy='Exact equality for SHA, identity, counts, epochs, order, augmentation, GPU float32 predictions and fixed forward logits. Numeric metric comparisons use the same GPU float32 batch path; float64 derived rates use absolute tolerance 1e-15.',
    limitations=[
        'Training sample consumption is verified from signed data identity plus complete per-epoch records and latest journals; past device execution cannot be re-observed without retraining.',
        'Fresh forward verification covers 12 fixed validation samples for each of 28 best/final weights; all 1095 saved predictions per weight are independently checked and their metrics recomputed.',
        'Cache/GT localization numerical audit and final visual/font QA are separate P2 reviews.',
        'All39 localization images were historically observed; internal comparison is not a new blind test, shortcut elimination or task3/external generalization evidence.'
    ])
log_stream = LOG.open('w', encoding='utf-8', newline='\n')

def log(msg):
    line = datetime.now(timezone.utc).isoformat() + ' ' + str(msg)
    print(line, flush=True); log_stream.write(line+'\n'); log_stream.flush()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): d.update(b)
    return d.hexdigest()
def evidence(path):
    path=Path(path).resolve(); value=sha(path); report['evidence_sha256'][str(path)]=value; return value
def check(condition, label, details=None):
    report['check_count']+=1
    if not bool(condition):
        entry=dict(check=label, details=details)
        report['failures'].append(entry); log('FAIL '+label+' '+str(details))
        raise AssertionError(label+' '+str(details))
def close(a,b): return abs(float(a)-float(b))<=1e-15
def file_check(path, expected, label):
    actual=evidence(path); check(actual==expected,label,dict(path=str(path),expected=expected,actual=actual)); return actual
def tensor_state_sha(state):
    h=hashlib.sha256()
    for key in sorted(state):
        value=state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(value.dtype).encode('ascii')); h.update(str(tuple(value.shape)).encode('ascii'))
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def derived_seed(seed,epoch,path):
    return int.from_bytes(hashlib.sha256(f'{seed}|{epoch}|{path}'.encode()).digest()[:8],'big')%(2**63)
def finite_tree(value,label):
    if isinstance(value,dict):
        for key,item in value.items(): finite_tree(item,label+'/'+str(key))
    elif isinstance(value,(list,tuple)):
        for i,item in enumerate(value): finite_tree(item,label+'/'+str(i))
    elif isinstance(value,(float,np.floating)): check(math.isfinite(value),'finite/'+label)

def prediction_audit(path, metric, val, weights, device, batch_size=4):
    pr=rows(path); evidence(path)
    check(len(pr)==1095,'prediction count/'+str(path))
    check([p['relative_path'] for p in pr]==[r['relative_path'] for r in val], 'prediction order/'+str(path))
    check([p['sha256'] for p in pr]==[r['sha256'] for r in val], 'prediction input SHA/'+str(path))
    y=np.array([int(p['true_id']) for p in pr]); pred=np.array([int(p['predicted_id']) for p in pr])
    logits=torch.tensor([[float(p['logit_0']),float(p['logit_1'])] for p in pr],dtype=torch.float32,device=device)
    probs=torch.tensor([[float(p['probability_0']),float(p['probability_1'])] for p in pr],dtype=torch.float32,device=device)
    check(np.array_equal(y,np.array([r['class_id'] for r in val])), 'prediction labels/'+str(path))
    check(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(probs).all()),'finite predictions/'+str(path))
    check(np.array_equal(pred,logits.argmax(1).cpu().numpy()),'logit argmax/'+str(path))
    numerator=denominator=0.
    for begin in range(0,len(pr),batch_size):
        xx=logits[begin:begin+batch_size]; yy=torch.tensor(y[begin:begin+batch_size],dtype=torch.long,device=device)
        check(torch.equal(xx.softmax(1),probs[begin:begin+batch_size]),'exact saved softmax/'+str(path)+'/'+str(begin))
        numerator+=float(F.cross_entropy(xx,yy,weight=weights,reduction='sum').item())
        denominator+=float(weights[yy].sum().item())
    cm=np.zeros((2,2),dtype=np.int64); np.add.at(cm,(y,pred),1)
    p=[]; r=[]; f=[]
    for c in (0,1):
        precision=int(cm[c,c])/max(int(cm[:,c].sum()),1); recall=int(cm[c,c])/max(int(cm[c,:].sum()),1)
        p.append(precision);r.append(recall);f.append(2*precision*recall/(precision+recall) if precision+recall else 0.)
    pp=probs[:,1].cpu().numpy(); positives=pp[y==1]; negatives=pp[y==0]
    auc=float(((positives[:,None]>negatives[None,:]).sum()+.5*(positives[:,None]==negatives[None,:]).sum())/(len(positives)*len(negatives)))
    result=dict(samples=len(y),correct=int(np.trace(cm)),accuracy=float(np.trace(cm)/len(y)),precision=p[1],recall=r[1],f1=f[1],macro_f1=float(np.mean(f)),balanced_accuracy=float(np.mean(r)),confusion_matrix=cm.tolist(),roc_auc=auc,loss=numerator/denominator)
    for key,value in result.items():
        check(metric[key]==value if isinstance(value,(list,int)) else close(metric[key],value),'recomputed metric/'+str(path)+'/'+key,dict(expected=metric[key],actual=value))
    return pr,result

def main():
    config=read(ROOT/'config.json'); binding=read(ROOT/'results/binding.json')
    report['prior_audit_attempts']=[]
    for attempt,reason in ((1,'Audit implementation error: Windows NumPy int32 labels were passed to CUDA cross_entropy; corrected to explicit torch.long.'),(2,'Audit implementation error: direct 2TP/(2TP+FP+FN) changed floating-point operation order; corrected to the original precision/recall/F1 sequence with exact comparison. All28 weight and GPU checks had already passed.')):
        files=[REVIEW/f'p2_training_audit_run{attempt}.json',REVIEW/f'p2_training_audit_run{attempt}.log']
        if attempt==2: files.append(REVIEW/'p2_training_audit_run2.py')
        if all(path.exists() for path in files):
            report['prior_audit_attempts'].append(dict(attempt=attempt,status='FAIL',reason=reason,artifacts={str(path):evidence(path) for path in files},frozen_artifacts_modified=False,tolerance_relaxed=False))
    file_check(ROOT/'results/binding.json',EXPECTED_BINDING,'binding SHA')
    file_check(REVIEW/'p1_acceptance.json',EXPECTED_P1,'P1 SHA')
    p1=read(REVIEW/'p1_acceptance.json'); check(p1['status']=='PASS','original P1 status')
    for key in ('source_sha256','asset_sha256','data_sha256','source_checkpoint_sha256'):
        check(binding[key]==p1[key],'P1 binding '+key)
    check(binding['p1_sha256']==EXPECTED_P1,'binding P1 expected')
    check({str(x):sha(x) for x in common.tracked_paths()}==binding['source_sha256'],'complete tracked source set and SHA')
    for group in ('source_sha256','asset_sha256'):
        for path,digest in binding[group].items(): file_check(path,digest,group)
    actual_assets={str(p.resolve()):sha(p) for p in (ROOT/'assets').rglob('*') if p.is_file() and p.suffix.lower() not in ('.pyc','.tmp','.lock') and not any(x in p.parts for x in ('__pycache__','.git','.cache'))}
    check(actual_assets==binding['asset_sha256'],'complete asset set and SHA')
    file_check(config['source_checkpoint'],binding['source_checkpoint_sha256'],'source checkpoint SHA')
    source=torch.load(config['source_checkpoint'],map_location='cpu',weights_only=False)
    check(source['epoch']==96,'source epoch96'); source_state_digest=tensor_state_sha(source['model'])
    check(all(bool(torch.isfinite(t).all()) for t in source['model'].values()),'source finite tensors')
    del source
    data_root=Path(read(ROOT.parent/'补充实验_任务1_2_4_5/protocol.json')['classification_data_root'])
    manifest=[]
    for split in ('train','val'):
        check(sorted(p.name for p in (data_root/split).iterdir() if p.is_dir())==['0','1'],'existing class directories/'+split)
        for c in ('0','1'):
            for path in sorted((p for p in (data_root/split/c).rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}),key=lambda p:p.relative_to(data_root).as_posix()):
                manifest.append(dict(split=split,class_id=int(c),relative_path=path.relative_to(data_root).as_posix(),absolute_path=str(path),size_bytes=path.stat().st_size,sha256=sha(path)))
    counts={split:sum(x['split']==split for x in manifest) for split in ('train','val')}
    check(counts==dict(train=4380,val=1095),'full unchanged split counts',counts)
    digest=hashlib.sha256(json.dumps([{k:r[k] for k in ('split','class_id','relative_path','size_bytes','sha256')} for r in manifest],sort_keys=True).encode()).hexdigest()
    check(digest==binding['data_sha256']==config['expected_data_sha256'],'full original data digest',digest)
    stored=rows(ROOT/'results/input_manifest.csv'); evidence(ROOT/'results/input_manifest.csv')
    check(len(stored)==len(manifest),'stored input count')
    for s,a in zip(stored,manifest):
        check(all(str(a[k])==s[k] for k in a),'stored full input manifest row/'+a['relative_path'])
    report['data']=dict(counts=counts,data_sha256=digest,raw_files_hashed=len(manifest),source_state_sha256=source_state_digest)
    log('PASS signatures and all5475 original input file digests')
    selection=read(ROOT/'results/selection.json'); selection_sha=evidence(ROOT/'results/selection.json')
    check(selection['candidate_arms']==['c4'] and selection['fallback_unqualified_candidate'] is True,'locked unqualified c4')
    expected_runs=[('screen',a,2026) for a in config['arms']]+[('confirmation',a,s) for s in (26,42) for a in ('baseline','highres','c4')]
    directories=sorted((ROOT/'results/training').glob('*/*/seed_*/run_status.json'))
    check(len(directories)==len(expected_runs)==14,'exact14 run set')
    check({(p.parents[2].name,p.parents[1].name,int(p.parent.name.split('_')[1])) for p in directories}==set(expected_runs),'run plan membership')
    check(config['epochs']==12 and selection['planned_training_arm_epochs']==168 and 168<=config['maximum_arm_epochs']==192,'epoch budget')
    train=sorted([r for r in manifest if r['split']=='train'],key=lambda r:r['relative_path'])
    val=sorted([r for r in manifest if r['split']=='val'],key=lambda r:r['relative_path'])
    train_counts=np.bincount([r['class_id'] for r in train],minlength=2)
    torch.set_num_threads(config['torch_threads']); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:0'); check(torch.cuda.is_available(),'fresh GPU forward available')
    report['environment']=dict(executable=sys.executable,python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),deterministic=True)
    weights=torch.tensor(len(train)/(2*train_counts),dtype=torch.float32,device=device)
    legacy=common.legacy_training()
    sample_inputs=[]
    ds=legacy.PairedDataset(val)
    for ids in report['fixed_forward_batches']: sample_inputs.append(torch.stack([ds[i][0] for i in ids]).to(device))
    shared_by_seed={}; paired={}; run_statuses=[]
    for stage,arm,seed in expected_runs:
        directory=ROOT/'results/training'/stage/arm/f'seed_{seed}'
        name=f'{stage}/{arm}/seed_{seed}'; log('AUDIT '+name)
        status=read(directory/'run_status.json'); evidence(directory/'run_status.json'); run_statuses.append(status)
        check(status['status']=='completed' and status['completed_epoch']==12,'completed12/'+name)
        init=read(directory/'initialization.json'); evidence(directory/'initialization.json')
        check(init['source_checkpoint_epoch']==96 and init['source_checkpoint_sha256']==binding['source_checkpoint_sha256'],'initial source/'+name)
        check(init['seed']==seed and init['class_counts']==train_counts.tolist(),'initial seed/counts/'+name)
        check(init['class_weights']==weights.cpu().tolist(),'initial class weights/'+name)
        history=rows(directory/'epoch_metrics.csv'); evidence(directory/'epoch_metrics.csv')
        check([int(r['epoch']) for r in history]==list(range(1,13)),'12 sequential epochs/'+name)
        best_correct=885; best_epoch=0
        for row in history:
            e=int(row['epoch']); check(int(row['train_samples'])==4380 and int(row['val_samples'])==1095,'epoch sample coverage/'+name+'/'+str(e))
            check(row['stage']==stage and row['arm']==arm and int(row['seed'])==seed,'epoch identity/'+name+'/'+str(e))
            order=list(range(4380)); random.Random(derived_seed(seed,e,'__order__')).shuffle(order)
            order_digest=hashlib.sha256('\n'.join(train[i]['relative_path'] for i in order).encode()).hexdigest()
            aug_digest=hashlib.sha256('\n'.join(str(derived_seed(seed,e,r['relative_path'])) for r in train).encode()).hexdigest()
            check(row['sample_order_sha256']==order_digest and row['augmentation_schedule_sha256']==aug_digest,'independent paired schedules/'+name+'/'+str(e))
            paired.setdefault((seed,e),(order_digest,aug_digest)); check(paired[(seed,e)]==(order_digest,aug_digest),'within-seed pairing/'+name+'/'+str(e))
            strength=0. if arm=='baseline' else .5*min(1.,max(0.,(e-1)/2))
            check(float(row['branch_strength'])==strength,'scheduled branch strength/'+name+'/'+str(e))
            lr=config['lr']*(.1+.9*(1+math.cos(math.pi*(e-1)/12))/2)
            check(close(row['used_lr'],lr),'scheduled backbone lr/'+name+'/'+str(e))
            lrs=json.loads(row['used_lrs']); check(len(lrs)==2 and close(lrs[1],lr*10),'scheduled added lr/'+name+'/'+str(e))
            for k,v in row.items():
                if k not in ('stage','arm','sample_order_sha256','augmentation_schedule_sha256','used_lrs'): check(math.isfinite(float(v)),'epoch finite/'+name+'/'+str(e)+'/'+k)
            if int(row['val_correct'])>best_correct: best_correct,best_epoch=int(row['val_correct']),e
            check(int(row['best_epoch'])==best_epoch,'best validation earliest tie/'+name+'/'+str(e))
        check(status['best_epoch']==best_epoch,'best epoch status/'+name)
        check(status['total_amp_retries']==sum(int(r['amp_retries']) for r in history),'retry sum/'+name)
        journal=torch.load(directory/'latest.pt',map_location='cpu',weights_only=False); evidence(directory/'latest.pt')
        check(journal['epoch']==12 and len(journal['history'])==12,'latest complete journal/'+name)
        check(journal['best_correct']==best_correct and journal['best_epoch']==best_epoch,'latest best selection/'+name)
        for rr,ss in zip(journal['history'],history):
            check(all(json.loads(ss[k])==v if isinstance(v,(list,dict)) else (str(v)==ss[k] if isinstance(v,str) else close(v,ss[k])) for k,v in rr.items()),'journal CSV exact history/'+name+'/'+str(rr['epoch']))
        journal_final_sha=tensor_state_sha(journal['model']); journal_best_sha=tensor_state_sha(journal['best_snapshot']['model'])
        journal_identity=journal['identity']; del journal; gc.collect()
        # Build a fresh source-initialized model independently of saved restore metadata.
        model=mm.build_model(config['source_checkpoint'],arm=arm,seed=seed,device='cpu',model_config=config['model_config'])
        initial_sha=tensor_state_sha(model.state_dict())
        check(initial_sha==init['initial_state_sha256'],'fresh full initial state/'+name)
        shared_initial=mm.shared_state_sha256(model)
        check(shared_initial==init['shared_initial_state_sha256'],'fresh shared initial state/'+name)
        shared_by_seed.setdefault(seed,shared_initial); check(shared_by_seed[seed]==shared_initial,'shared initialization within seed/'+name)
        check(tensor_state_sha({k:v for k,v in model.state_dict().items() if not k.startswith('morph_')})==source_state_digest,'same source backbone initial/'+name)
        check(sum(p.numel() for p in model.parameters())==init['parameters'],'model parameter count/'+name)
        model=model.to(device).eval()
        zero=read(directory/'epoch_zero_metrics.json'); evidence(directory/'epoch_zero_metrics.json')
        check(zero==init['epoch_zero_classification'] and zero['correct']==885,'epoch0 oracle/'+name)
        zero_pr,zero_recomputed=prediction_audit(directory/'epoch_zero_predictions.csv',zero,val,weights,device)
        records=[]
        for kind in ('best','final'):
            path=directory/(kind+'.pt'); actual_sha=file_check(path,status[kind+'_checkpoint_sha256'],'actual '+kind+' SHA/'+name)
            payload=torch.load(path,map_location='cpu',weights_only=False)
            expected_config=dict(config,seed=seed,run_stage=stage,arm=arm)
            expected_identity=dict(arm=arm,seed=seed,stage=stage,config=expected_config,binding=binding,selection_sha256=selection_sha if stage=='confirmation' else None)
            check(payload['config']==expected_config and payload['identity']==expected_identity==journal_identity,'checkpoint full identity/'+name+'/'+kind)
            check(payload['format_version']=='morphology_ppcam_v1' and payload['arm']==arm and payload['seed']==seed and payload['stage']==stage,'checkpoint architecture identity/'+name+'/'+kind)
            expected_epoch=12 if kind=='final' else best_epoch
            check(payload['epoch']==expected_epoch,'checkpoint chosen epoch/'+name+'/'+kind)
            check(payload['source_checkpoint_epoch']==96 and payload['source_checkpoint_sha256']==binding['source_checkpoint_sha256'],'checkpoint source metadata/'+name+'/'+kind)
            metadata=dict(initial_state_sha256=initial_sha,shared_initial_state_sha256=shared_initial,source_checkpoint_sha256=binding['source_checkpoint_sha256'],data_sha256=binding['data_sha256'],source_sha256=binding['source_sha256'])
            check(payload['metadata']==metadata and payload['shared_initial_state_sha256']==shared_initial,'checkpoint binding metadata/'+name+'/'+kind)
            check(payload['model_config']==model.model_config,'strict model architecture/'+name+'/'+kind)
            check(all(bool(torch.isfinite(t).all()) for t in payload['model'].values()),'all finite model tensors/'+name+'/'+kind)
            tensor_sha=tensor_state_sha(payload['model'])
            check(tensor_sha==(journal_final_sha if kind=='final' else journal_best_sha),'checkpoint journal tensor match/'+name+'/'+kind)
            incompatible=model.load_state_dict(payload['model'],strict=True)
            check(not incompatible.missing_keys and not incompatible.unexpected_keys,'fresh strict load_state_dict/'+name+'/'+kind)
            model.set_branch_strength(payload['branch_strength']); model.eval()
            expected_strength=0. if arm=='baseline' or expected_epoch<2 else (.25 if expected_epoch==2 else .5)
            check(payload['branch_strength']==expected_strength,'restored branch strength/'+name+'/'+kind)
            metric=read(directory/(kind+'_metrics.json')); evidence(directory/(kind+'_metrics.json'))
            check(metric==status[kind] and metric['checkpoint_sha256']==actual_sha and metric['checkpoint_epoch']==expected_epoch and metric['strict_reload'] is True,'metrics status binding/'+name+'/'+kind)
            check({k:metric[k] for k in payload['metrics']}==payload['metrics'],'checkpoint saved metrics/'+name+'/'+kind)
            pr,recomputed=prediction_audit(directory/(kind+'_predictions.csv'),metric,val,weights,device)
            sample_diffs=[]
            with torch.inference_mode():
                for ids,xx in zip(report['fixed_forward_batches'],sample_inputs):
                    fresh=model.forward_logits(xx).detach().cpu()
                    expected=torch.tensor([[float(pr[i]['logit_0']),float(pr[i]['logit_1'])] for i in ids],dtype=torch.float32)
                    diff=float((fresh-expected).abs().max())
                    check(torch.equal(fresh,expected),'fresh GPU exact fixed12 logits/'+name+'/'+kind+'/'+str(ids[0]),dict(max_absolute_difference=diff))
                    sample_diffs.append(diff)
            records.append(dict(kind=kind,path=str(path),sha256=actual_sha,state_sha256=tensor_sha,epoch=expected_epoch,strict_reload=True,finite_tensors=len(payload['model']),prediction_count=1095,recomputed_metrics=recomputed,fresh_gpu_samples=12,fresh_gpu_max_absolute_difference=max(sample_diffs)))
            del payload;gc.collect()
        del model;gc.collect();torch.cuda.empty_cache()
        report['runs'].append(dict(stage=stage,arm=arm,seed=seed,epochs=12,train_samples_per_epoch=4380,validation_samples_per_epoch=1095,initial_state_sha256=initial_sha,shared_initial_state_sha256=shared_initial,best_epoch=best_epoch,amp_retries=status['total_amp_retries'],weights=records))
        log('PASS '+name+' all12 epochs; best/final strict finite bound and exact GPU fixed12')
    summary=read(ROOT/'results/training_summary.json'); evidence(ROOT/'results/training_summary.json')
    check(summary==run_statuses,'training summary exact complete14 status sequence')
    status=read(ROOT/'results/pipeline_status.json'); evidence(ROOT/'results/pipeline_status.json')
    check(status['status']=='computations_complete_pending_independent_p2' and status['completed_training_runs']==14 and status['completed_arm_epochs']==168 and status['selection_sha256']==selection_sha,'pipeline completed168 identity')
    report['shared_initial_by_seed']=shared_by_seed
    report['totals']=dict(training_runs=14,epochs=168,best_final_weights=28,classification_predictions_recomputed=28*1095,epoch_zero_predictions_recomputed=14*1095,fresh_gpu_forward_samples=28*12,train_sample_epoch_records=168*4380,validation_sample_epoch_records=168*1095)
    # Independent selection reconstruction from stored screen development evidence.
    screen=read(ROOT/'results/screen_summary.json'); evidence(ROOT/'results/screen_summary.json')
    confirmation=read(ROOT/'results/confirmation_summary.json'); evidence(ROOT/'results/confirmation_summary.json')
    mechanism=read(ROOT/'results/mechanism_summary.json'); evidence(ROOT/'results/mechanism_summary.json')
    ranks={}
    for result in screen:
        if result['arm']=='source': continue
        loc=[r for r in result['localization_summaries'] if r['map']=='M3_PSA_x_SAF' and r['gate']=='ungated' and r['fold']=='development']
        neg=[r for r in result['negative_summaries'] if r['map']=='M3_PSA_x_SAF' and r['gate']=='ungated']
        check(len(loc)==len(neg)==1,'unique screening primary/'+result['arm'])
        l,n=loc[0],neg[0]
        check(l['image_count']==27 and l['gt_count']==32,'screen development coverage/'+result['arm'])
        precision=l['tp']/(l['tp']+l['fp']) if l['tp']+l['fp'] else 0.
        recall=l['tp']/(l['tp']+l['fn']) if l['tp']+l['fn'] else 0.
        recomputed_f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        check(l['f1']==recomputed_f1,'screen dev F1 from counts/'+result['arm'])
        check(n['image_count']==40 and n['f1'] is None and n['recall'] is None,'negative metric null/'+result['arm'])
        ranks[result['arm']]=dict(arm=result['arm'],f1=float(l['f1']),tp=int(l['tp']),fp=int(l['fp']),fn=int(l['fn']),negative_fp_per_image=float(n['fp_per_image']),parameters=int(result['parameter_count']),classification_accuracy=float(result['classification']['accuracy']),checkpoint_sha256=result['checkpoint_sha256'])
        p=ROOT/'results/training/screen'/result['arm']/'seed_2026/final.pt'
        check(result['checkpoint_sha256']==sha(p),'screen fixed final identity/'+result['arm'])
    ordered=sorted([v for k,v in ranks.items() if k!='baseline'],key=lambda x:(-x['f1'],-x['tp'],x['negative_fp_per_image'],x['parameters'],x['arm']))
    qualified=[]
    for item in ordered:
        item['qualification_checks']=[]
        for ref in (['baseline'] if item['arm']=='highres' else ['baseline','highres']):
            r=ranks[ref];rule=config['selection']
            item['qualification_checks'].append(dict(reference=ref,f1_pass=item['f1']>=r['f1']+rule['minimum_f1_absolute_gain']-1e-12,tp_pass=item['tp']>=r['tp']+rule['minimum_tp_gain'],negative_pass=item['negative_fp_per_image']<=r['negative_fp_per_image']+rule['maximum_negative_fp_per_image_increase']+1e-12))
        item['qualified']=all(all(c[k] for k in ('f1_pass','tp_pass','negative_pass')) for c in item['qualification_checks'])
        if item['qualified']:qualified.append(item['arm'])
    check(ordered==selection['ranked_adaptations'],'independently rebuilt entire rank and three threshold checks')
    candidates=qualified[:config['maximum_selected_candidates']] or [ordered[0]['arm']]
    plan=[dict(arm='source',seed=2026,stage='confirmation',training_required=False)]
    plan += [dict(arm=a,seed=s,stage='confirmation',training_required=s!=2026) for s in (2026,26,42) for a in dict.fromkeys(['baseline','highres',*candidates])]
    check(candidates==selection['candidate_arms'] and selection['diagnostic_arm']==candidates[0] and selection['fallback_unqualified_candidate']==(not qualified),'selection fixed candidate fallback')
    check(plan==selection['confirmation_plan'],'independent confirmation plan')
    check(selection['screen_checkpoint_sha256']=={r['arm']:r['checkpoint_sha256'] for r in screen},'selection screen weight binding')
    check(len(confirmation)==10 and {(r['arm'],r['seed']) for r in confirmation}=={(r['arm'],r['seed']) for r in plan},'confirmation result exact planned membership')
    for result in confirmation:
        a,s=result['arm'],result['seed']
        if a=='source': expected=config['source_checkpoint']
        else: expected=ROOT/'results/training'/('screen' if s==2026 else 'confirmation')/a/f'seed_{s}'/'final.pt'
        check(Path(result['checkpoint']).resolve()==Path(expected).resolve() and result['checkpoint_sha256']==sha(expected),'confirmation correct reused final weight/'+a+'/'+str(s))
    check(len(mechanism)==4 and [r['mechanism_strength'] for r in mechanism]==config['mechanism_strengths'],'four fixed mechanism strengths')
    for result in mechanism:
        check(result['checkpoint_sha256']==ranks['c4']['checkpoint_sha256'] and result['seed']==2026 and result['arm']=='c4','same c4 seed2026 final mechanism identity')
    finite_tree(selection,'selection');finite_tree(screen,'screen');finite_tree(confirmation,'confirmation');finite_tree(mechanism,'mechanism')
    report['selection']=dict(status='PASS',rank_order=[x['arm'] for x in ordered],candidate_arms=candidates,qualified_arms=qualified,fallback_unqualified=True,planned_training_arm_epochs=168,selection_sha256=selection_sha)
    # Verify no frozen source changed during this audit.
    for group in ('source_sha256','asset_sha256'):
        for path,digest in binding[group].items(): file_check(path,digest,'post-audit '+group)
    file_check(ROOT/'results/binding.json',EXPECTED_BINDING,'post-audit binding SHA')
    file_check(REVIEW/'p1_acceptance.json',EXPECTED_P1,'post-audit P1 SHA')
    report['status']='PASS'

try:
    main()
except BaseException as error:
    report['status']='FAIL';report['exception']=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
    log(report['exception']['traceback'])
finally:
    report['finished_at']=datetime.now(timezone.utc).isoformat();report['elapsed_seconds']=time.perf_counter()-T0
    report['audit_script_sha256']=sha(Path(__file__))
    log('FINAL '+report['status']+' checks='+str(report['check_count']))
    log_stream.close(); report['execution_log_sha256']=sha(LOG)
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
if report['status']!='PASS':sys.exit(1)
