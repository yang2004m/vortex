"""One-off durable cloud execution; no credentials, network model APIs or test tuning."""
import json,os,shutil,subprocess,sys,threading,time
from datetime import datetime,timezone
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1];BASE=PROJECT.parent
STATUS=BASE/'deploy/cloud_job_status.json';EVENTS=BASE/'deploy/cloud_job_events.jsonl'
lock=threading.Lock();state=dict(state='initializing',pid=os.getpid());stop=threading.Event()

def stamp(**values):
 with lock:
  state.update(values);state['updated_utc']=datetime.now(timezone.utc).isoformat()
  temporary=STATUS.with_suffix('.tmp');temporary.write_text(json.dumps(state,ensure_ascii=False,indent=2));temporary.replace(STATUS)

def event(**values):
 stamp(**values)
 with EVENTS.open('a') as f:f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),**values))+'\n')

def monitor():
 while not stop.wait(30):
  info={}
  log=state.get('active_log')
  if log and Path(log).exists():
   with Path(log).open('rb') as f:
    f.seek(max(0,Path(log).stat().st_size-16000));tail=f.read().decode('utf-8','replace')
   for line in reversed(tail.splitlines()):
    try:
     row=json.loads(line)
     if 'total_requested' in row:info['generation_progress']=row;break
    except Exception:pass
  try:
   info['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True,timeout=10).strip()
  except Exception:pass
  stamp(**info)

def execute(command,stage,seed=None):
 log=BASE/'deploy'/f'{stage}_seed{seed if seed is not None else "all"}.log'
 event(state='running',stage=stage,seed=seed,active_log=str(log))
 print('START',stage,'seed',seed,flush=True)
 start=time.perf_counter()
 with log.open('a') as f:
  result=subprocess.run([str(BASE/'env/bin/python'),'-u',*command],cwd=PROJECT,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(f'{stage} seed={seed} exit={result.returncode}; inspect {log}')
 print('DONE',stage,'seed',seed,flush=True)
 event(state='running',stage=stage,seed=seed,last_stage_completed=stage,last_stage_seconds=time.perf_counter()-start)

def merge_history(source,target):
 """Append missing attempts, preserving previous seeds and refusing conflicting outputs."""
 if not source.exists():return
 if not target.exists():shutil.copyfile(source,target);return
 known={}
 with target.open() as f:
  for line in f:
   if line.strip():
    row=json.loads(line);known[(row['key'],row['attempt'])]=row['raw_response']
 with source.open() as f,target.open('a') as output:
  for line in f:
   if not line.strip():continue
   row=json.loads(line);key=(row['key'],row['attempt'])
   if key in known:
    if known[key]!=row['raw_response']:raise ValueError('Conflicting generation cache for the same input/attempt')
   else:output.write(line if line.endswith('\n') else line+'\n');known[key]=row['raw_response']

def count(path):
 if not path.exists():return 0
 with path.open('rb') as f:return sum(bool(line.strip()) for line in f)

def main():
 os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',MPLBACKEND='Agg',TOKENIZERS_PARALLELISM='false')
 download=json.loads((BASE/'deploy/model_download_status.json').read_text())
 if download['status']!='complete':raise RuntimeError('Model SHA verification incomplete')
 preflight=PROJECT/'runs/corrected_v2_seed0/preflight'
 if json.loads((preflight/'status.json').read_text())['status']!='passed_schema':raise RuntimeError('4B smoke run failed')
 if json.loads((preflight/'embedding_status.json').read_text())['status']!='passed':raise RuntimeError('2B cache smoke run failed')
 benchmarks=json.loads((preflight/'batch_benchmark.json').read_text())
 import yaml
 config=PROJECT/'configs/qwen_instruct.yaml';cfg=yaml.safe_load(config.read_text())
 if cfg['generation']['batch_size']!=benchmarks['chosen_batch']:
  cfg['generation']['batch_size']=benchmarks['chosen_batch'];config.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
 subprocess.run([str(BASE/'env/bin/python'),'-m','pip','list','--format=json'],stdout=(BASE/'deploy/cloud_packages.json').open('w'),check=True)
 shared=PROJECT/'runs/shared_generation';shared.mkdir(parents=True,exist_ok=True)
 # Preflight globals have the exact same keys only when the final batch profile agrees.
 if not (shared/'global.jsonl').exists():shutil.copyfile(preflight/'global_attempts.jsonl',shared/'global.jsonl')
 physical=[]
 for seed in range(3):
  os.environ['HVRG_SEED']=str(seed);run=PROJECT/'runs'/f'corrected_v2_seed{seed}';os.environ['HVRG_RUN_DIR']=str(run)
  execute(['run_all.py','--seed',str(seed),'--only','phase0','phase1'],'prepare',seed)
  paths={}
  for kind,directory in [('global','global_captions'),('patch','patch_captions')]:
   target=run/'data'/directory/(kind+'_captions.jsonl');target.parent.mkdir(parents=True,exist_ok=True)
   pool=shared/(kind+'.jsonl')
   merge_history(pool,target)
   paths[kind]=(target,pool,count(target))
  try:execute(['run_all.py','--seed',str(seed),'--from','global'],'pipeline',seed)
  finally:
   for kind,(target,pool,before) in paths.items():
    if target.exists():
     after=count(target);merge_history(target,pool)
     physical.append(dict(seed=seed,kind=kind,incoming_pool_records=before,final_records=after,new_physical_attempts=after-before))
   (BASE/'deploy/physical_generation_counts.json').write_text(json.dumps(physical,indent=2))
  execute(['experiments/make_figures.py'],'figures',seed)
  pause_file=BASE/'deploy/pause_after_seed.json'
  if pause_file.exists() and seed>=int(json.loads(pause_file.read_text())['seed']):
   event(state='paused',stage='seed_complete',seed=seed,last_stage_completed='figures',
         pause_reason='User requested review before the next seed',
         results=str(run),next_seed=seed+1,physical_generation_counts=physical)
   print('CLOUD_PROJECT_PAUSED_AFTER_SEED',seed,flush=True)
   return
 execute(['cloud_deploy/aggregate_results.py'],'aggregate')
 event(state='completed',stage='complete',seed=None,summary=str(PROJECT/'runs/cloud_summary/CLOUD_RESEARCH_RESULTS_中文.md'),physical_generation_counts=physical)
 print('CLOUD_PROJECT_COMPLETED',flush=True)

if __name__=='__main__':
 thread=threading.Thread(target=monitor,daemon=True);thread.start()
 try:main()
 except Exception as error:
  event(state='failed',error=str(error));print('CLOUD_PROJECT_FAILED',str(error),flush=True);raise
 finally:stop.set();thread.join(timeout=2)
