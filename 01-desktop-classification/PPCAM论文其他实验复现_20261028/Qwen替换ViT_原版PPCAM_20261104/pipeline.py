import argparse,os,sys,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from common import ROOT,read,write,verify,binding,sha,utc,budget
from runtime import single_gpu_lock,guard,run_child

def main(check_only=False):
    import prepare
    prepare.main();verify(read(ROOT/'checks/validated_source.json'))
    assert read(ROOT/'checks/cpu_selftest.json')['status']=='PASS' and read(ROOT/'checks/flow_test_latest.json')['status']=='PASS'
    budget()
    with single_gpu_lock():
        stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f');p=ROOT/'checks/startup_diagnostics'/(stamp+'.json')
        try:g=guard(p)
        except BaseException as e:
            if not p.exists():write(p,{'utc':utc(),'error':repr(e),'training_started':False})
            raise
        if check_only:print('STARTUP CHECK PASS; no GPU forward or training.');return
        run=ROOT/'runs'/stamp;run.mkdir(parents=True,exist_ok=False);c=read(ROOT/'config.json')
        write(run/'source_binding.json',binding());write(run/'config.json',c)
        write(run/'protocol.json',{'utc':utc(),'config':c,
            'architecture':'Frozen official Qwen visual encoder -> LN2560 + linear2560-to512 -> original PPCAM 8 coupled blocks + original 2-class S head / GAP. Original pixel patch embedding replaced; new197-token position embedding. P*S native formula retained.',
            'training':'Fresh task seed26; real415 train/93 validation only,100epochs; batch8 micro2; AdamW1e-4 WD.05 cosine to0; AMP; only image-level class weighted CE.',
            'preprocessing':'440 grayscale3/flip/ColorJitter before official Qwen448 processor. Actual online augmentation under no_grad, no feature cache.',
            'selection':'fixed final100; no F1, IoU or visual choice','baseline':'signed original A predictions/panels display only; no historical weights loaded',
            'limits':'Qwen itself is ViT; original coupled blocks retained as task readout. Pretraining/freeze, bridge, grid14vs20 and input normalization differ, not isolated architecture superiority.',
            'input_binding_sha256':sha(ROOT/'data/input_binding.json'),'automatic_retry_or_resume':False})
        write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'manual_user_launch':True,'gpu_guard':g});write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()});done=False
        try:
            run_child(run,'gpu_preflight',[str(ROOT/'worker.py'),'preflight','--run',str(run)])
            run_child(run,'train',[str(ROOT/'worker.py'),'train','--run',str(run)])
            run_child(run,'infer',[str(ROOT/'infer.py'),'--run',str(run)])
            run_child(run,'delivery',[str(ROOT/'delivery.py'),'--run',str(run)],cpu=True)
            assert read(run/'completion_receipt.json')['status']=='PASS';done=True
        except BaseException:
            write(run/'failure.json',{'utc':utc(),'traceback':traceback.format_exc(),'automatic_retry':False});raise
        finally:write(run/'supervisor_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':0 if done else 1})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    try:main(a.check_only)
    except RuntimeError as e:
        if 'Another experiment owns the GPU training lock' not in str(e):raise
        stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        write(ROOT/'checks/startup_diagnostics'/(stamp+'_busy.json'),{'utc':utc(),'status':'WAIT_FOR_EXISTING_EXPERIMENT',
            'reason':str(e),'new_GPU_forwards':0,'formal_training_started':False,'automatic_retry':False,'exit_code':75})
        print('已有实验持有训练锁；本次未启动训练。请等上一实验退出后再手动运行。',flush=True)
        sys.exit(75)
