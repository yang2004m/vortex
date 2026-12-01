"""Standalone locked readout after the original parent-PID check failed before any forward."""
from pathlib import Path
import os,sys,shutil,traceback
RUN=Path(__file__).resolve().parents[2];ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from common import read,write,sha,utc,source_binding,Budget,append
from run_all import single_run_lock
from real_inference_preview import execute
from train_prepared import report
def main():
    repair=Path(__file__).resolve().parent;code=1
    assert read(RUN/'training_process_exit.json')['exit_code']==1
    assert read(RUN/'real_preview_process_exit.json')['exit_code']==1
    assert all(read(RUN/f'{a}_process_exit.json')['exit_code']==0 for a in ['mobilenet','qwen'])
    assert source_binding()==read(RUN/'training_launch_receipt.json')['source_binding']
    assert not list((RUN/'real_preview/images').glob('*')) and not list((RUN/'real_preview').glob('predictions_*.json'))
    assert not (RUN/'real_preview/journal.jsonl').exists()
    assert not (RUN/'real_preview_repair_process_exit.json').exists()
    for f in ['training_failure.json','training_process_exit.json','real_preview_process_exit.json']:shutil.copy2(RUN/f,repair/('original_'+f))
    shutil.copy2(ROOT/'real_inference_preview.py',repair/'original_real_inference_preview.py')
    write(repair/'repair_plan.json',{'utc':utc(),'cause_observed':'os.getppid did not equal the explicit managed-parent argument; assertion happened before execute()',
        'exact_intermediate_parent_not_captured':True,'action':'use existing standalone lock and unchanged execute() implementation',
        'formal_training_replayed':False,'prior_real_forwards':0,'prior_real_updates':0,
        'original_source_sha256':sha(ROOT/'real_inference_preview.py'),'original_weights_sha256':{a:sha(RUN/a/'best.pt') for a in ['mobilenet','qwen']}})
    with single_run_lock():
        try:
            Budget(RUN,read(RUN/'resolved_config.json')).check(force=True)
            append(RUN/'journal.jsonl',{'event':'standalone_real_readout_start','pid':os.getpid(),'formal_updates_added':0})
            execute(RUN/'real_preview')
            assert source_binding()==read(RUN/'training_launch_receipt.json')['source_binding']
            report(RUN,read(RUN/'resolved_config.json'))
            append(RUN/'journal.jsonl',{'event':'standalone_real_readout_complete','pid':os.getpid(),'formal_updates_added':0})
            write(ROOT/'latest_run.json',{'run':str(RUN),'phase':'both 900-update arms complete; standalone real preview complete; original PID-check error retained'})
            code=0
        except BaseException as e:
            write(repair/'failure.json',{'utc':utc(),'message':str(e),'traceback':traceback.format_exc(),'automatic_replay':False});raise
        finally:write(RUN/'real_preview_repair_process_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':code,'formal_training_replayed':False})
if __name__=='__main__':main()
