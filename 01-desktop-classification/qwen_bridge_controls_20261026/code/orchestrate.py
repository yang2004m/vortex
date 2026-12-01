"""One-shot bounded orchestration. No polling, no retry, no auto resume."""
from shared import *
import subprocess,sys,traceback

def child(script,args,name,python):
    limits();anchor=read(ROOT/'review/gpu_budget_anchor.json')
    remaining=read(ROOT/'protocol.json')['budget']['wall_seconds_max']-(time.time()-anchor['started_unix'])
    assert remaining>0
    with (ROOT/'logs'/f'{name}_stdout.log').open('xb') as out,(ROOT/'logs'/f'{name}_stderr.log').open('xb') as err:
        proc=subprocess.Popen([python,'-B',str(ROOT/'code'/script)]+args,cwd=ROOT,stdout=out,stderr=err,
             stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        dump(ROOT/'review'/f'{name}_process.json',{'launcher_pid':proc.pid,'script':script,'args':args,'time':utc()},new=True)
        try:code=proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            # Only the newly created, recorded child tree, never old/unknown processes.
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=30,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            code=proc.wait(timeout=30)
            dump(ROOT/'review'/f'{name}_timeout.json',{'time':utc(),'launcher_pid':proc.pid,'budget_exhausted':True},new=True)
            raise RuntimeError('Bounded study wall exhausted; preserved all evidence')
    dump(ROOT/'review'/f'{name}_exit.json',{'exit_code':code,'time':utc(),'launcher_pid':proc.pid},new=True)
    assert code==0,(name,code)

def bind_parent_results():
    p=read(ROOT/'protocol.json');source=Path(p['source_root']);gallery=read(source/'results/gallery.json')
    files={}
    for name in ['results/gallery.json','results/summary.json','results/evaluation.lock.json','results/开发损失.csv',
          'review/integrity_audit.json','review/technical_visual_acceptance.json','review/completion_receipt.json']:
        path=source/name;files[name]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
    assert len(gallery['records'])==46
    for im in gallery['records']:
        assert set(im['predictions'])=={'0:B_knowledge','1200:B_knowledge'}
        for pred in im['predictions'].values():
            path=source/pred['output_path'];assert sha(path)==pred['output_sha256']
            files[pred['output_path']]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
    dump(ROOT/'review/parent_result_binding.json',{'time':utc(),'source_binding_sha256':p['source_binding_sha256'],
       'files':list(files.values()),'inherited_raw_answers':92,'new_generations':0,'correctness':'Human review remains separate'},new=True)

def main():
    from gates import all_gates
    gate=all_gates(True);assert gate['ready'],gate
    p=read(ROOT/'protocol.json');binding=verify_binding(True)
    dump(ROOT/'review/orchestrator_launch.json',{'pid':os.getpid(),'time':utc(),'binding_sha256':binding},new=True)
    dump(ROOT/'review/gpu_budget_anchor.json',{'started_unix':time.time(),'time':utc(),'wall_seconds_max':43200},new=True)
    bind_parent_results()
    for arm in ['reference144']+p['arms']:child('gpu_preflight.py',[arm],f'preflight_{arm}',p['runtime_python'])
    proofs={a:read(ROOT/'review/preflight'/f'{a}.json') for a in p['arms']}
    assert all(x['state']=='PASS' and x['binding_sha256']==binding for x in proofs.values())
    assert sum(x['synthetic_optimizer_updates'] for x in proofs.values())==6
    # Synthetic probes share the real image token grid and MD length. Conservative estimate, not a timing guarantee.
    train=sum(1200*max(x['step_seconds'])*1.35 for x in proofs.values())
    eval_seconds=92*90+92*max(max(x['step_seconds']) for x in proofs.values())/4+600
    elapsed=time.time()-read(ROOT/'review/gpu_budget_anchor.json')['started_unix']
    forecast={'train_seconds_with_margin':train,'evaluation_seconds_with_wall_caps':eval_seconds,
              'preflight_seconds':elapsed,'fits_budget':elapsed+train+eval_seconds<=43200}
    dump(ROOT/'review/gpu_preflight.json',{'state':'PASS' if forecast['fits_budget'] else 'NEEDS_BUDGET_REVIEW',
         'time':utc(),'binding_sha256':binding,'arms':proofs,'forecast':forecast,'real_preflight_forwards':0,
         'synthetic_successful_updates':6,'synthetic_generations':0},new=True)
    assert forecast['fits_budget'],'Measured forecast exceeds12h, no real training launched'
    child('run.py',[],'worker',p['runtime_python'])
    child('audit.py',[],'audit',p['runtime_python'])
    dump(ROOT/'review/orchestrator_exit.json',{'exit_code':0,'time':utc()},new=True)
    event('technical_computations_complete_visual_review_pending')

if __name__=='__main__':
    try:main()
    except BaseException as e:
        failure={'exit_code':1,'time':utc(),'error':repr(e),'traceback':traceback.format_exc()}
        path=ROOT/'review/orchestrator_exit.json'
        if not path.exists():dump(path,failure,new=True)
        event('study_failed',**failure);traceback.print_exc();sys.exit(1)
