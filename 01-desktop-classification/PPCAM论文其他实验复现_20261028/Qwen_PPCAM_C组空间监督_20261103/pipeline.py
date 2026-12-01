"""Manual single-GPU serial C run, immutable preparation, no encoder extraction/retry."""
import os,json,traceback
from pathlib import Path
from datetime import datetime
from common import ROOT,OLD,PRIOR,CROP_RUN,read,write,sha,utc,binding,verify,budget
from vendor.runtime_original import guard,run_child

def main():
    lock=ROOT/'manual_run.lock';owned=False;run=None
    try:
        with lock.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'utc':utc()},f);f.flush();os.fsync(f.fileno())
        owned=True;budget(ROOT);g=guard();c=read(ROOT/'config.json');prep=read(ROOT/'checks/preparation.json');check=read(ROOT/'checks/selftest.json')
        assert prep['status']=='CPU_PASS_VISUAL_REVIEWED' and check['status']=='PASS';verify(check['source_binding'])
        for p,key in [('source.json','source_manifest_sha256'),('input_binding.json','input_binding_sha256'),('real_feature_binding.json','real_feature_binding_sha256')]:
            assert sha(ROOT/'data'/p)==prep[key]
        assert sha(PRIOR/'H/real_best.pt')==prep['original_checkpoint_sha256']
        assert sha(OLD/'data/reuse_01/real.json')==prep['real_manifest_sha256']
        assert read(CROP_RUN/'supervisor_exit.json')['exit_code']==0
        run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
        write(run/'source_binding.json',binding());write(run/'config.json',c);write(run/'input_receipt.json',prep)
        write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'gpu_guard':g,'manual_launch':True,'new_encoder_forwards':0,'automatic_resume':False})
        write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()});print('RUN '+str(run),flush=True)
        run_child(run,'verify_inputs',['audit.py','inputs','--run',str(run)],cpu=True)
        run_child(run,'gpu_preflight',['worker.py','preflight','--run',str(run)])
        for arm in ['baseline','C_mask']:run_child(run,arm,['worker.py','train','--run',str(run),'--arm',arm])
        run_child(run,'audit',['audit.py','outputs','--run',str(run)],cpu=True)
        run_child(run,'report',['report.py','--run',str(run)],cpu=True);verify(read(run/'source_binding.json'))
        write(run/'supervisor_exit.json',{'exit_code':0,'utc':utc(),'status':'COMPLETED','all_children_durably_waited':True})
        print('COMPLETED '+str(run/'review/index.html'),flush=True)
    except BaseException as e:
        if run:
            write(run/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'automatic_retry':False})
            write(run/'supervisor_exit.json',{'exit_code':1,'utc':utc(),'all_children_durably_waited':True})
        else:
            stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            write(ROOT/'checks/launch_failures'/f'{stamp}.json',{'utc':utc(),'pid':os.getpid(),'stage':'before_run_creation',
                'exception':repr(e),'traceback':traceback.format_exc(),'formal_training_started':False,'automatic_retry':False})
        raise
    finally:
        if owned and lock.exists() and read(lock).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':main()
