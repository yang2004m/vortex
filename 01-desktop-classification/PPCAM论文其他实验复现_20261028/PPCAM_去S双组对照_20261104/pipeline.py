import argparse,os,subprocess,sys,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
from common import ROOT,read,write,verify,binding,sha,utc,budget
from runtime import guard,single_gpu_lock,run_child

def checks():
    import prepare
    prepare.main();assert read(ROOT/'checks/cpu_selftest.json')['status']=='PASS'
    assert read(ROOT/'checks/flow_test_latest.json')['status']=='PASS'
    verify(read(ROOT/'checks/validated_source.json'));budget()

def main(check_only=False):
    checks()
    with single_gpu_lock():
        stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        diagnostic=ROOT/'checks/startup_diagnostics'/(stamp+'.json')
        try:g=guard(diagnostic)
        except BaseException as e:
            if not diagnostic.exists():write(diagnostic,{'utc':utc(),'error':repr(e),'training_started':False})
            raise
        if check_only:print('STARTUP CHECK PASS; no GPU forward or training.');return
        run=ROOT/'runs'/stamp;run.mkdir(parents=True,exist_ok=False);c=read(ROOT/'config.json')
        write(run/'source_binding.json',binding());write(run/'config.json',c)
        write(run/'protocol.json',{'utc':utc(),'config':c,'target_directory':str(ROOT.parent.parent/'1'),
            'architecture':'Unchanged native PPCAM backbone features; detached exact coupled patch-attention incoming P; full feature bypass + bounded lightweight P correction; objectness map + independent global classifier; no dense S map, no box head',
            'pure_weak_supervision':'Both source and real stages use image class labels only. No synthetic/real boxes or masks loaded into training records.',
            'loss':'inverse-class-frequency weighted image BCE + 0.5 image-level objectness logsumexp-presence BCE; identical in both stages and both new groups',
            'training':'Fresh identical random seed26. A real100; C synthetic20 then real100; same real LR1e-4, AdamW WD.05, cosine to0, real sample order. Source-to-real optimizer reset. Effective batch8 via micro2 accumulation.',
            'P_gradient':'P prior detached; original backbone remains trainable through full feature path. Chunked FP32 P construction to avoid quadratic extra backward storage.',
            'display':'fixed source20/real100; no F1/IoU or visual-result selection. Relative threshold0.2 inside fixed camera grid circle, max connected component, at most1. Objectness heatmap fixed0..1; auxiliary P normalized.',
            'baseline_comparison_limit':'Old original A/C results reused for display only; new head, loss, camera mask and old-C real learning rate differ, so before/after is not a single-variable S-removal ablation. Within-new A/C is matched except extra synthetic classification pretraining.',
            'data_binding_sha256':sha(ROOT/'data/input_binding.json'),'historical_weights_loaded':False,'automatic_retry_or_resume':False})
        write(run/'launch_receipt.json',{'utc':utc(),'pid':os.getpid(),'manual_user_launch':True,'gpu_guard':g})
        write(ROOT/'latest_run.json',{'path':str(run),'utc':utc()});complete=False
        try:
            run_child(run,'gpu_preflight',[str(ROOT/'worker.py'),'preflight','--run',str(run)])
            for arm in c['arms']:
                run_child(run,arm+'_train',[str(ROOT/'worker.py'),'train','--run',str(run),'--arm',arm])
                run_child(run,arm+'_infer',[str(ROOT/'infer.py'),'--run',str(run),'--arm',arm])
            run_child(run,'delivery',[str(ROOT/'delivery.py'),'--run',str(run)],cpu=True)
            assert read(run/'completion_receipt.json')['status']=='PASS';complete=True
            print('OPEN '+str(run/'index.html'),flush=True)
        except BaseException:
            write(run/'failure.json',{'utc':utc(),'traceback':traceback.format_exc(),'automatic_retry':False});raise
        finally:write(run/'supervisor_exit.json',{'utc':utc(),'pid':os.getpid(),'exit_code':0 if complete else 1})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args();main(a.check_only)
