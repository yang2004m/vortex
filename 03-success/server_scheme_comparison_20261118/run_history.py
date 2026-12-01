import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;W=ROOT/'workspace';CODE=W/'predict_boxes_all_schemes/code'
logs=ROOT/'logs';logs.mkdir(exist_ok=True)
jobs=[('AuroraAlign',['run_auroralign.py','--split','A','--verify']),('AuroraAlign-CDG',['run_cdg.py']),('AuroraAlign-CSDM',['run_csdm.py','--stage','A']),('AuroraAlign-MSP',['run_msp.py','--split','A','--check']),('AuroraAlign-ECPR',['run_ecpr.py']),('AuroraAlign-HVRG',['run_hvrg.py','--split','A']),('AuroraAlign-SP',['run_sp.py','--split','A','--verify']),('GeoAurora-VL',['run_geoa_aurora.py']),('GeoAurora-VL-v2',['run_geoa_v2.py','--do','all','--reuse-fold-models'])]
evidence=['AuroraEvidence-100','AuroraEvidence-300','AuroraEvidence-L120-100','AuroraEvidence-L120-300','AuroraEvidence-L300-100','AuroraEvidence-L300-300']
status=[]
for name,args in jobs+[(n,['EVIDENCE',n]) for n in evidence]:
    t=time.time();log=logs/(name+'.log')
    cmd=[sys.executable,str(CODE/args[0]),*args[1:]] if args[0]!='EVIDENCE' else [sys.executable,str(ROOT/'eval_evidence.py'),str(W/name)]
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run(cmd,cwd=CODE if args[0]!='EVIDENCE' else W/name,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'))
    status.append({'scheme':name,'returncode':p.returncode,'seconds':round(time.time()-t,2),'log':str(log),'command':cmd})
    (ROOT/'history_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print(json.dumps(status[-1]),flush=True)
for script in ['summarize.py','top1_stats.py','agreement.py','verify.py']:
    with (logs/script.replace('.py','.log')).open('w') as f:subprocess.run([sys.executable,str(CODE/script)],cwd=CODE,stdout=f,stderr=subprocess.STDOUT)
(ROOT/'history_attempt.done').touch()
