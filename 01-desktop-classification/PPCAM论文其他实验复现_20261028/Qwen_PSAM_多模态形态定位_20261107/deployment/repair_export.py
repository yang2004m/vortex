"""Explicit post-training export repair. Original sealed code/results remain intact."""
import importlib.util,json,os,sys,time,traceback
from pathlib import Path

BASE=Path('/root/autodl-tmp/multimodal_deploy_20261107')
ROOT=BASE/'aurora_multimodal';sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from mm.common import read,write,sha,utc
from mm.runtime import exclusive_gpu,verify_code

def main():
    original=ROOT/'runs/20261107_142313_607398'
    output=original/('export_repair_'+str(time.time_ns()));output.mkdir()
    status_path=BASE/'export_repair_status.json'
    write(status_path,dict(status='RUNNING',utc=utc(),pid=os.getpid(),output=str(output),optimizer_updates=0))
    try:
        with exclusive_gpu():
            sealed=verify_code();suite=read(original/'training_suite_receipt.json')
            assert suite['status']=='PASS' and suite['jobs']==4 and suite['formal_updates']==28080
            exits=list((original/'process_exits').glob('M[0146]_seed26_*.json'))
            assert len(exits)==4 and all(read(p)['exit_code']==0 for p in exits)
            spec=read(original/'suite.json');weights={}
            for job in spec['jobs']:
                folder=original/'jobs'/job['id']
                for stage in ['source_final','final']:
                    p=folder/f'{stage}.pt';digest=sha(p)
                    assert digest==read(folder/f'{stage}_receipt.json')['sha256'];weights[str(p)]=digest
            write(output/'suite.json',spec);write(output/'inputs.json',read(original/'inputs.json'))
            (output/'jobs').symlink_to(original/'jobs',target_is_directory=True)
            src=ROOT/'mm/evaluate.py';before=src.read_text(encoding='utf-8')
            old="label=int(r['label'])";new="label=int(r.get('label',-1))"
            assert before.count(old)==1
            patched=before.replace(old,new);patch=output/'evaluate_unknown_label_fix.py';patch.write_text(patched,encoding='utf-8')
            write(output/'repair_policy.json',dict(utc=utc(),reason="Display-only target rows have no label field; retain unknown label -1 and exclude from classification metrics.",
                original_failure=str(original/'failure.json'),original_evaluate_sha256=sha(src),patched_evaluate_sha256=sha(patch),
                exact_replacement=dict(old=old,new=new),training_updates_added=0,encoder_forwards_added=0,
                failed_export_head_images_completed=477,failed_export_note='461 fully saved images plus a completed 16-image target batch before first-row KeyError; original partial exports preserved.',
                expected_new_head_images=4488,weights_before=weights,code_manifest_sha256=sealed))
            module_spec=importlib.util.spec_from_file_location('mm.export_repair_evaluate',patch)
            module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
            from mm.metrics import classification
            assert classification([-1],[1])['images']==0
            import mm.infer as inference
            inference.evaluate=module.evaluate
            result=inference.export_run(output,ROOT)
            assert result['counts']['inference_head_started']==result['counts']['inference_head_completed']==4488
            from mm.report import build
            page=build(output)
            assert all(sha(Path(p))==h for p,h in weights.items()) and verify_code()==sealed
            for job in spec['jobs']:
                for stage in ['source_final','final']:
                    rows=read(output/'exports'/job['id']/stage/'target/predictions.json')
                    assert len(rows)==100 and all(r['label']==-1 for r in rows)
            write(output/'completion_receipt.json',dict(status='PASS',utc=utc(),training_jobs=4,formal_updates_existing=28080,
                optimizer_updates_added=0,encoder_forwards_added=0,head_counts=result['counts'],weights_unchanged=True,
                sealed_code_unchanged=True,report=str(page),original_failed_run_preserved=str(original)))
            write(status_path,dict(status='COMPLETE',utc=utc(),pid=os.getpid(),output=str(output),report=str(page),optimizer_updates=0))
            print('EXPORT_REPAIR_PASS',page,flush=True)
    except BaseException:
        write(output/'failure.json',dict(utc=utc(),traceback=traceback.format_exc(),automatic_retry=False))
        write(status_path,dict(status='FAILED',utc=utc(),output=str(output),optimizer_updates=0));raise

if __name__=='__main__':
    code=0
    try:main()
    except BaseException:code=1;raise
    finally:write(BASE/'export_repair_worker_exit.json',dict(exit_code=code,utc=utc(),pid=os.getpid()))
