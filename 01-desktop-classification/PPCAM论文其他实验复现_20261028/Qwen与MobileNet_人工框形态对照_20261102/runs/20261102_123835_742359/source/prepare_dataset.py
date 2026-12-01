"""Create and freeze the full new dataset before any GPU training starts."""
from datetime import datetime
from pathlib import Path
import os,shutil,time,traceback
from common import ROOT,read,write,source_binding,utc,sha

def main():
    assert not (ROOT/'active_run.lock').exists()
    lock=ROOT/'data_prepare.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    run=ROOT/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run.mkdir(parents=True,exist_ok=False)
    (run/'logs').mkdir();(run/'source').mkdir()
    try:
        c=read(ROOT/'config.json')
        write(run/'run_receipt.json',{'utc':utc(),'started_unix':time.time(),'pid':os.getpid(),'phase':'CPU dataset preparation','source_binding':source_binding()})
        write(run/'resolved_config.json',c)
        for p in list(ROOT.glob('*.py'))+list(ROOT.glob('*.ps1'))+[ROOT/'config.json']:shutil.copy2(p,run/'source'/p.name)
        shutil.copytree(ROOT/'generator',run/'source/generator')
        write(ROOT/'latest_run.json',{'run':str(run),'phase':'CPU dataset preparation'})
        from data import prepare
        prepare(run,c)
        from gallery import build
        build(run)
        write(run/'dataset_ready_receipt.json',{'utc':utc(),'manifest_sha256':sha(run/'dataset/manifest.json'),'images':read(run/'dataset/manifest.json')['rendered_images'],
            'new_model_forward':0,'new_optimizer_updates':0,'training_started':False})
        write(ROOT/'latest_run.json',{'run':str(run),'phase':'dataset and complete gallery ready; no training yet'})
        print(str(run),flush=True)
    except BaseException as e:
        write(run/'failure.json',{'utc':utc(),'phase':'CPU preparation','message':str(e),'traceback':traceback.format_exc(),'automatic_replay':False});raise
    finally:lock.unlink()
if __name__=='__main__':main()
