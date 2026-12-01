import os,json,time,traceback
from datetime import datetime
from common import *
from vendor.runtime_original import guard,run_child
def main():
    owned=False;run=None;lock=ROOT/'manual_run.lock';start=time.time()
    try:
        with lock.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'utc':utc()},f);f.flush();os.fsync(f.fileno())
        owned=True;budget();g=guard();prep=read(ROOT/'checks/preparation.json');test=read(ROOT/'checks/selftest.json');assert test['status']=='PASS';verify(test['source_binding'])
        run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
        write(run/'source_binding.json',binding());write(run/'config.json',read(ROOT/'config.json'));write(run/'preparation_receipt.json',prep)
        write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'gpu_guard':g,'user_authorized_execution':True,'automatic_resume':False,'no_encoder_extraction':True})
        write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()});print('RUN '+str(run),flush=True)
        run_child(run,'verify_inputs',['audit.py','inputs','--run',str(run)],cpu=True)
        run_child(run,'gpu_preflight',['worker.py','preflight','--run',str(run)])
        for arm in ['original_init','C_init']:
            if time.time()-start>read(ROOT/'config.json')['total_hours']*3600:raise RuntimeError('Total serial GPU time budget')
            run_child(run,arm,['worker.py','train','--run',str(run),'--arm',arm])
        run_child(run,'audit',['audit.py','outputs','--run',str(run)],cpu=True)
        run_child(run,'report',['report.py','--run',str(run)],cpu=True);verify(read(run/'source_binding.json'))
        write(run/'supervisor_exit.json',{'exit_code':0,'utc':utc(),'all_children_durably_waited':True,'status':'COMPLETED'})
        print('COMPLETED '+str(run/'review/index.html'),flush=True)
    except BaseException as e:
        p=run if run else ROOT/'checks/launch_failures'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        write(p/'failure.json',{'utc':utc(),'exception':repr(e),'traceback':traceback.format_exc(),'automatic_retry':False})
        if run:write(run/'supervisor_exit.json',{'exit_code':1,'utc':utc(),'all_children_durably_waited':True})
        raise
    finally:
        if owned and lock.exists() and read(lock).get('pid')==os.getpid():lock.unlink()
if __name__=='__main__':main()
