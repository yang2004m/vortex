import json,os,subprocess,sys,time
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'workspace';C=W/'predict_boxes_all_schemes/code';status=[]
jobs=[('AuroraAlign-CSDM',['run_csdm.py','--stage','all']),('AuroraAlign_B',['run_auroralign.py','--split','B']),('AuroraAlign-MSP_B',['run_msp.py','--split','B']),('AuroraAlign-HVRG_B',['run_hvrg.py','--split','B']),('AuroraAlign-SP_B',['run_sp.py','--split','B'])]
for name,args in jobs:
    t=time.time()
    with (R/'logs'/f'{name}_repair.log').open('w') as f:p=subprocess.run([sys.executable,str(C/args[0]),*args[1:]],cwd=C,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'))
    status.append({'scheme':name,'returncode':p.returncode,'seconds':round(time.time()-t,2)});(R/'repair_status.json').write_text(json.dumps(status,indent=2));print(status[-1],flush=True)
for script in ['summarize.py','top1_stats.py','agreement.py','verify.py']:
    with (R/'logs'/(script[:-3]+'_final.log')).open('w') as f:p=subprocess.run([sys.executable,str(C/script)],cwd=C,stdout=f,stderr=subprocess.STDOUT)
    print(script,p.returncode,flush=True)
(R/'history_repaired.done').touch()
