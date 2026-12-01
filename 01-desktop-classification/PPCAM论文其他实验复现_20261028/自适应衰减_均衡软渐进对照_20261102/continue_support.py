"""Explicit manual continuation after a proven postprocessing-only failure; no replay."""
from pathlib import Path
import hashlib,json,shutil,sys

ROOT=Path(__file__).resolve().parent
ORIGIN=ROOT/'runs/20261102_193302_312588'
HISTORY=ROOT/'repair_history/20261102_summary_inf'
LABELS=['qwen_uniform_fixed','qwen_uniform_plateau']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify_origin():
    assert read(ORIGIN/'driver_exit.json')['exit_code']==1
    assert 'qwen_uniform_plateau exited 1' in read(ORIGIN/'failure.json')['exception']
    # Verify the frozen sources actually used, rather than pretending patched sources ran earlier.
    for i,(name,digest) in enumerate(read(ORIGIN/'source_binding.json').items()):
        assert sha(ORIGIN/'source'/f'{i:02}_{Path(name).name}')==digest
    assert 'Out of range float values are not JSON compliant: inf' in (ORIGIN/'logs/qwen_uniform_plateau.log').read_text(encoding='utf-8')
    assert 'mode_worse' in (ORIGIN/'qwen_uniform_plateau/summary.json.tmp').read_text(encoding='utf-8')
    return True

def reconstruct_summary():
    import torch
    from adaptive_lr import json_lr_state
    from experiment import CONFIG,make_plans
    from vendor.metrics import evaluate
    group=ORIGIN/'qwen_uniform_plateau';failure=read(group/'failure.json')
    ex=read(ORIGIN/'qwen_uniform_plateau_process_exit.json')
    assert ex['durable_wait'] and ex['exit_code']==1
    assert failure['updates']==failure['attempts_started']==900
    assert failure['counters']=={'train_head_forward_images':14400,'validation_head_forward_images':6912,'test_head_forward_images':768,'new_encoder_forward_images':0}
    cp=torch.load(group/'latest.pt',map_location='cpu',weights_only=False)
    assert cp['state']['updates']==900 and all(int(x['step'])==900 for x in cp['optimizer']['state'].values())
    assert cp['lr_control']['scheduler']['mode_worse']==float('inf')
    h=hashlib.sha256()
    for k,v in cp['head'].items():h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    digest=hashlib.sha256();plan=read(ORIGIN/'plan_uniform.json')
    for e in plan:digest.update(json.dumps(e['row_ids'],separators=(',',':')).encode())
    for name in ['final','best']:
        preds=read(group/f'test_{name}_predictions.json');assert len(preds)==384
        expected=read(group/'test_metrics.json')[name]
        assert evaluate(preds,.5,.5)==expected['fixed']
        assert evaluate(preds,cp['state']['threshold'],.5)==expected['validation_selected_threshold']
    return {'status':'training_and_test_completed_CPU_summary_reconstructed','summary_only_repair':True,
        **cp['state'],'counters':failure['counters'],'sample_order_sha256':digest.hexdigest(),
        'initial_head_sha256':read(group/'initialization.json')['head_sha256'],'final_head_sha256':h.hexdigest(),
        'peak_cuda_allocated_bytes':None,'peak_memory_missing_reason':'not durably preserved in valid summary; not guessed',
        'amp':False,'replay':False,'encoder_frozen':True,'real_inference':0,'lr_control':json_lr_state(cp['lr_control']),
        'original_process_exit_code':1,'new_model_forwards_for_repair':0,'new_optimization_for_repair':0}

def prepare_cpu_reuse():
    import torch
    from datetime import datetime
    torch.set_num_threads(4)
    from experiment import CONFIG,make_plans,code_binding
    from analyze import audit_group
    verify_origin();assert read(ORIGIN/'config.json')==CONFIG
    out=HISTORY/('cpu_reuse_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(ORIGIN/'dataset_manifest.json',out/'dataset_manifest.json')
    plans,_=make_plans(read(out/'dataset_manifest.json')['rows'])
    for policy,plan in plans.items():assert plan==read(ORIGIN/f'plan_{policy}.json')
    summary=reconstruct_summary();audits={};source_files={}
    for label in LABELS:
        source=ORIGIN/label;target=out/label
        source_hashes={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
        shutil.copytree(source,target)
        repaired=label=='qwen_uniform_plateau'
        if repaired:write(target/'summary.json',summary)
        ex=read(ORIGIN/f'{label}_process_exit.json')
        write(out/f'{label}_reuse.json',{'source_run':str(ORIGIN),'source_group_sha256':source_hashes,
            'original_process_exit':ex,'cpu_only_summary_repair':repaired,'original_error_preserved':True,
            'new_model_forwards':0,'new_optimization':0})
        _,a,_=audit_group(out,'qwen','uniform','plateau' if repaired else 'fixed',plans);audits[label]=a
        for rel,digest in source_hashes.items():source_files[str(source/rel)]=digest
        source_files[str(ORIGIN/f'{label}_process_exit.json')]=sha(ORIGIN/f'{label}_process_exit.json')
        print('CPU REUSE AUDIT PASS '+label,flush=True)
    assert not torch.cuda.is_initialized()
    stage_files={str(p):sha(p) for p in out.rglob('*') if p.is_file()}
    receipt={'status':'CPU_REUSE_AUDITED','origin_run':str(ORIGIN),'stage':str(out),'reused_labels':LABELS,
        'reused_updates':1800,'remaining_new_updates':5400,'original_process_exit_codes':{'qwen_uniform_fixed':0,'qwen_uniform_plateau':1},
        'new_model_forwards':0,'new_optimization':0,'cuda_initialized':False,'group_audits':audits,
        'origin_files_sha256':source_files,'stage_files_sha256':stage_files,'repair_source_binding':code_binding()}
    write(HISTORY/'reuse_preparation.json',receipt)
    print('EXPLICIT MANUAL CONTINUATION READY; no GPU training started',flush=True)

def checked_preparation():
    p=HISTORY/'reuse_preparation.json'
    if not p.exists():raise RuntimeError('CPU reuse preparation missing; do not silently restart training')
    receipt=read(p);assert receipt['status']=='CPU_REUSE_AUDITED'
    for section in ['origin_files_sha256','stage_files_sha256','repair_source_binding']:
        for name,digest in receipt[section].items():
            if sha(name)!=digest:raise RuntimeError('Continuation provenance changed: '+name)
    return receipt

def install_reuse(run):
    receipt=checked_preparation();stage=Path(receipt['stage'])
    assert read(run/'dataset_manifest.json')==read(stage/'dataset_manifest.json')
    for label in LABELS:
        shutil.copytree(stage/label,run/label)
        shutil.copy2(stage/f'{label}_reuse.json',run/f'{label}_reuse.json')
    write(run/'explicit_reuse_receipt.json',receipt)
    # Bind every original/staged reused artifact as an input of the new run.
    binding=read(run/'input_binding.json')
    for section in ['origin_files_sha256','stage_files_sha256']:
        binding.update(receipt[section])
    write(run/'input_binding.json',binding)
    return receipt

if __name__=='__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(ROOT))
    prepare_cpu_reuse()
