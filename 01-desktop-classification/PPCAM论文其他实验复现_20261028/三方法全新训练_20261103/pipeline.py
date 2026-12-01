import argparse,os,sys,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from common import ROOT,read,write,binding,verify,utc,budget,sha
from runtime import single_gpu_lock,guard,run_child

def cpu_checks():
    import prepare
    prepare.main()
    receipt=ROOT/'checks/cpu_selftest.json'
    if not receipt.exists():
        import subprocess
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        log=ROOT/'checks/cpu_selftest.log'
        with log.open('w',encoding='utf-8') as f:
            p=subprocess.run([sys.executable,'-B',str(ROOT/'worker.py'),'cpu_test','--run',str(ROOT/'checks')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError('CPU integration test failed; see '+str(log))
    assert read(receipt)['status']=='PASS'
    if (ROOT/'checks/validated_source.json').exists():verify(read(ROOT/'checks/validated_source.json'))
    else:write(ROOT/'checks/validated_source.json',binding())

def main(check_only=False):
    cpu_checks();budget()
    with single_gpu_lock():
        stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        diagnostic=ROOT/'checks/startup_diagnostics'/(stamp+'.json')
        try:gpu=guard(diagnostic)
        except BaseException as e:
            if not diagnostic.exists():write(diagnostic,{'utc':utc(),'error':repr(e),'CUDA_training_started':False})
            raise
        if check_only:
            print('CPU and startup checks PASS; no GPU forward or formal training started.');return
        run=ROOT/'runs'/stamp;run.mkdir(parents=True,exist_ok=False)
        write(run/'source_binding.json',binding());c=read(ROOT/'config.json')
        write(run/'config.json',c)
        write(run/'protocol.json',{'utc':utc(),'methods':c['arms'],'config':c,'seed':c['seed'],
            'target_directory':str(ROOT.parent.parent/'1'),'input_binding_sha256':sha(ROOT/'data/input_binding.json'),
            'initialization':'Both PPCAM arms start random, pretrained=False, identical state. Qwen trainable head/PSAM start random. Only official frozen visual encoder pretrained weights/features are used.',
            'PPCAM_source':'byte-identical snapshot of user code_stable; original model, transforms, CE class weights, AdamW and epoch cosine; Windows loader num_workers=0; instrumented serial wrapper saves checkpoints and journals',
            'PPCAM_map':'Native model return map (coupled patch-to-patch sum times positive class feature), not old CLS PSA adapter',
            'PPCAM_supervision':'A real class labels only; C synthetic class labels then real class labels only; no box/mask loss',
            'Qwen_supervision':'Synthetic objectness/box/pattern-mask + classification, then real image/presence classification with synthetic replay; no real box loss',
            'data':'Existing 415 real train, 93 real validation, 77 held-out originals; 1536 synthetic train, 384 validation, 384 test. No re-splitting. Folder 1 only inference; overlap flags disclosed.',
            'selection':'Main comparison uses fixed final100 real stage, fixed final20 source transfer, no F1 or visual choice',
            'fairness':'A/C isolate extra synthetic classification pretraining under identical stable architecture and real sample order. Qwen differs in backbone, official pretraining, supervision, replay and preprocessing; this is a workflow comparison, not an isolated architecture superiority test.',
            'automatic_recovery':False})
        write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'initial_gpu_guard':gpu,'manual_user_launch':True})
        write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()})
        status='FAILED'
        try:
            run_child(run,'gpu_preflight',[str(ROOT/'worker.py'),'preflight','--run',str(run)])
            for arm in c['arms']:
                run_child(run,arm+'_train',[str(ROOT/'worker.py'),'train','--run',str(run),'--arm',arm])
                run_child(run,arm+'_infer',[str(ROOT/'infer.py'),'--run',str(run),'--arm',arm])
            run_child(run,'delivery',[str(ROOT/'delivery.py'),'--run',str(run)],cpu=True)
            assert read(run/'completion_receipt.json')['status']=='PASS';status='COMPLETE'
            print('Open comparison: '+str(run/'index.html'),flush=True)
        except BaseException:
            write(run/'failure.json',{'utc':utc(),'traceback':traceback.format_exc(),'automatic_retry':False});raise
        finally:
            write(run/'supervisor_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':0 if status=='COMPLETE' else 1,'status':status})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args();main(a.check_only)
