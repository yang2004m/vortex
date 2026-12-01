import os,time,traceback
from datetime import datetime
from common import *
from runtime import guard,run_child,single_gpu_lock
def main():
    run=None;stamp=f'{datetime.now():%Y%m%d_%H%M%S_%f}';diagnostic=ROOT/'checks/startup_diagnostics'/f'{stamp}.json'
    try:
        with single_gpu_lock():
            budget();g=guard(diagnostic);prep=read(ROOT/'checks/preparation.json');test=read(ROOT/'checks/selftest.json');assert test['status']=='PASS';verify(test['source_binding'])
            run=ROOT/'runs'/stamp;run.mkdir(parents=True,exist_ok=False)
            write(run/'source_binding.json',binding());write(run/'config.json',read(ROOT/'config.json'));write(run/'preparation_receipt.json',prep)
            write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'manual_GPU_launch':True,'gpu_guard':g,'automatic_resume':False,'new_encoder_forwards':0,'doc001_sha256_at_launch':sha(ROOT.parent/'001.md')})
            write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()});print('RUN '+str(run),flush=True)
            run_child(run,'verify_inputs',['audit.py','inputs','--run',str(run)],cpu=True)
            run_child(run,'gpu_preflight',['worker.py','preflight','--run',str(run)])
            for arm in read(ROOT/'config.json')['arms']:run_child(run,arm,['worker.py','train','--run',str(run),'--arm',arm])
            run_child(run,'audit',['audit.py','outputs','--run',str(run)],cpu=True)
            run_child(run,'report',['report.py','--run',str(run)],cpu=True);verify(read(run/'source_binding.json'))
            write(run/'supervisor_exit.json',{'exit_code':0,'utc':utc(),'all_children_durably_waited':True,'status':'COMPLETED','001_md_auto_modified':False})
            print('COMPLETED '+str(run/'review/index.html'),flush=True)
    except BaseException as e:
        out=run if run else ROOT/'checks/launch_failures'/stamp
        write(out/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'automatic_retry':False,'manual_action_required':True})
        if run:write(run/'supervisor_exit.json',{'exit_code':1,'utc':utc(),'all_children_durably_waited':True})
        print('Stopped; inspect '+str(out/'failure.json')+' and '+str(diagnostic),flush=True);raise
if __name__=='__main__':main()
