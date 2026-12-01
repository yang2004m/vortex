"""Bounded serial manual entry point; every child durably waited, no retry/resume."""
import json,os,sys,time,traceback
from pathlib import Path
from datetime import datetime
from common import ROOT,OLD,PRIOR,read,write,append,sha,utc,binding,verify,budget
from vendor.runtime_original import run_child,guard

def main():
    lock=ROOT/'manual_run.lock';run=None;owned=False
    try:
        # An exclusive file prevents double-clicks from starting a second supervisor.
        with lock.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'utc':utc()},f);f.flush();os.fsync(f.fileno())
        owned=True;budget(ROOT);guard_result=guard()
        c=read(ROOT/'config.json');pointer=read(ROOT/'data/current.json');manifest=Path(pointer['path'])/'manifest.json'
        assert sha(manifest)==pointer['manifest_sha256']
        assert read(PRIOR/'supervisor_exit.json')['exit_code']==0
        assert read(PRIOR/'H/integrity_audit.json')['status']=='PASS'
        check=read(ROOT/'checks/cpu_selftest.json');assert check['status']=='PASS'
        verify(check['source_binding']);assert sha(manifest)==check['crop_manifest_sha256']
        checked_data=read(ROOT/'checks/crop_dataset.json');assert checked_data['status']=='PASS'
        assert checked_data['manifest_sha256']==sha(manifest)
        # Preparation is immutable; running this command never regenerates prior datasets.
        prep=read(Path(pointer['path'])/'receipt.json');assert prep['images']>0
        run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
        write(run/'source_binding.json',binding());write(run/'config.json',c)
        inputs={'crop_manifest':str(manifest),'crop_manifest_sha256':sha(manifest),
            'synthetic_manifest_sha256':sha(OLD/'data/reuse_01/synthetic.json'),
            'real_manifest_sha256':sha(OLD/'data/reuse_01/real.json'),
            'initial_checkpoint_sha256':sha(PRIOR/'H/real_best.pt'),'preparation':prep}
        write(run/'inputs.json',inputs);write(run/'launch_receipt.json',{'pid':os.getpid(),'utc':utc(),'gpu_guard':guard_result,
            'manual_command':True,'auto_resume':False,'new_run':str(run),'scope':'frozen encoder, 1154 semantic parameters only'})
        write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()})
        print('RUN '+str(run),flush=True)
        # The prepared crops pass through the real encoder, never a resized old feature map.
        run_child(run,'extract',['experiment.py','extract','--run',str(run)])
        run_child(run,'gpu_preflight',['experiment.py','preflight','--run',str(run)])
        for arm in ['baseline',*c['arms']]:
            run_child(run,arm,['experiment.py','train','--run',str(run),'--arm',arm])
        run_child(run,'audit',['audit.py','--run',str(run)],cpu=True)
        run_child(run,'report',['report.py','--run',str(run)],cpu=True)
        verify(read(run/'source_binding.json'))
        write(run/'supervisor_exit.json',{'exit_code':0,'utc':utc(),'status':'COMPLETED','all_children_durably_waited':True})
        print('COMPLETED '+str(run/'review/index.html'),flush=True)
    except BaseException as e:
        if run:write(run/'failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'utc':utc(),'automatic_retry':False})
        if run:write(run/'supervisor_exit.json',{'exit_code':1,'utc':utc(),'error':repr(e),'all_children_durably_waited':True})
        raise
    finally:
        # Only remove this process's own coordination file after its children were waited.
        if owned and lock.exists() and read(lock).get('pid')==os.getpid():lock.unlink()

if __name__=='__main__':main()
