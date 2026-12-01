"""Freeze a prepared method after its single gated GPU preflight. Does not launch."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import hashlib
import shutil

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('method',choices=['BCAM','TSCAM','CATR']);args=parser.parse_args()
    run=ROOT/args.method;rev=run/'review';now=datetime.now().astimezone().isoformat()
    assert not (rev/'freeze.json').exists(),'Already frozen; never replace binding'
    assert not (rev/'run_start.json').exists(),'Already started; never re-initialize'
    previous=ROOT/{'BCAM':'CAM','TSCAM':'BCAM','CATR':'TSCAM'}[args.method]
    assert (previous/'review/completion_receipt.json').exists(),'Previous technical delivery pending'
    for n in ['worker_exit','worker_process_exit','audit_exit','supervisor_exit','train_wrapper_exit']:
        assert load(previous/'review'/f'{n}.json')['exit_code']==0,n
    assert load(previous/'review/integrity_audit.json')['status']=='PASS'
    seal=load(rev/'CPU_preparation_receipt.json')
    for f in seal['sealed_inputs']:assert sha(run/f['path'])==f['sha256'],'Prepared input changed: '+f['path']
    cpu=load(rev/'cpu_check.json');gpu=load(rev/'gpu_preflight.json')
    assert cpu['status']==gpu['status']=='PASS'
    assert gpu['synthetic_actual_updates_discarded']==3 and gpu['real_preflight_optimizer_updates']==0
    assert gpu['synthetic_AMP_skips']<=16
    p=load(run/'protocol.json');before=sha(run/'protocol.json')
    p.update(frozen_at=now,preflight_accounting={
        'actual_updates_discarded':3,'AMP_skips_total':gpu['synthetic_AMP_skips'],
        'explicit_synthetic_replay_updates':1,'real_preflight_optimizer_updates':0,'real_preflight_forward_images':8,
        'formal_updates_before_launch':0},
        wall_time_anchor='review/gpu_preflight_start.json monotonic, includes GPU preflight and all later attempts')
    write(run/'protocol.json',p)
    old=ROOT.parent/'PPCAM原方案复现_20261027'
    files=[q for base in ['code','data','source_snapshot'] for q in (run/base).rglob('*') if q.is_file() and '__pycache__' not in q.parts]
    files += [run/'protocol.json',run/'README.md',rev/'cpu_check.json',rev/'gpu_preflight.json',rev/'gpu_preflight_start.json',rev/'CPU_preparation_receipt.json']
    if (rev/'author_runtime.diff').exists():files.append(rev/'author_runtime.diff')
    if (rev/'MSE_dimension_fixture.json').exists():files.append(rev/'MSE_dimension_fixture.json')
    if (rev/'vendor_compatibility.diff').exists():files.append(rev/'vendor_compatibility.diff')
    items=[{'path':f.relative_to(run).as_posix(),'sha256':sha(f),'bytes':f.stat().st_size} for f in files]
    for x in load(old/'review/freeze.json')['files']:
        items.append({'path':str((old/x['path']).resolve()),'sha256':x['sha256'],'bytes':x['bytes']})
    items += [{'path':str((old/'review/freeze.json').resolve()),'sha256':sha(old/'review/freeze.json'),'bytes':(old/'review/freeze.json').stat().st_size}]
    write(rev/'freeze.json',{'time':now,'files':items,'protocol_sha256':sha(run/'protocol.json'),'old_binding_sha256':sha(old/'review/freeze.json')})
    total=sum(q.stat().st_size for q in ROOT.rglob('*') if q.is_file())
    own=sum(q.stat().st_size for q in run.rglob('*') if q.is_file())
    assert own<4*2**30 and total<16*2**30 and shutil.disk_usage(ROOT).free>=20*2**30
    write(rev/'freeze_receipt.json',{'time':now,'method':args.method,'binding_sha256':sha(rev/'freeze.json'),'items':len(items),
      'protocol_sha256':sha(run/'protocol.json'),'sealed_protocol_draft_sha256':before,
      'changes_after_CPU_plan':'frozen_at and preflight accounting plus wall-anchor metadata only; no training hyperparameter change',
      'new_formal_updates':0,'preflight_updates_discarded':3,'preflight_AMP_skips':gpu['synthetic_AMP_skips'],'group_bytes':total,'method_bytes':own})
    write(rev/'milestones.json',{'preparation_reported':True,'preflight_reported':False,'launch_reported':False,'last_epoch_reported':0,'training_complete_reported':False,'delivery_reported':False})
    print(json.dumps(load(rev/'freeze_receipt.json'),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
