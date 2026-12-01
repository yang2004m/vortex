from pathlib import Path
import sys,os,subprocess,time,json,hashlib,psutil,traceback
ROOT=Path(__file__).resolve().parent
R=ROOT/'results';R.mkdir(exist_ok=True)
def dump(p,x):
 t=p.with_suffix(p.suffix+'.writing');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if not (ROOT/'asset_manifest.json').exists():raise SystemExit('Assets not yet verified; no inference started.')
if (R/'smoke_result.json').exists():raise SystemExit('Completed result already exists; no duplicate inference.')
if (R/'run_status.json').exists():raise SystemExit('Prior inference attempt exists; review it before any restart.')
binding={'protocol_sha256':sha(ROOT/'protocol.json'),'script_sha256':sha(ROOT/'smoke_test.py'),'samples_sha256':sha(ROOT/'sample_selection.json'),'assets_sha256':sha(ROOT/'asset_manifest.json'),'model_revision':json.loads((ROOT/'asset_manifest.json').read_text(encoding='utf-8'))['revision'],'scope':'exactly two generated image queries; no optimizer; local pixels only','storage':str(ROOT)}
dump(ROOT/'inference_binding.json',binding)
env=os.environ.copy()
for k,v in {'TEMP':'tmp','TMP':'tmp','HF_HOME':'hf_cache','TORCH_HOME':'torch_cache','XDG_CACHE_HOME':'cache'}.items():env[k]=str(ROOT/v)
env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_XET='1')
start=time.time();samples=[];code=None
with (ROOT/'logs'/'smoke_stdout.log').open('w',encoding='utf-8') as out,(ROOT/'logs'/'smoke_stderr.log').open('w',encoding='utf-8') as err:
 p=subprocess.Popen([sys.executable,'-B',str(ROOT/'smoke_test.py')],cwd=str(ROOT),env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 launch={'child_pid':p.pid,'supervisor_pid':os.getpid(),'started_unix':start,'started_iso':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'binding':binding,'max_wall_seconds':1000,'stdout':str(ROOT/'logs'/'smoke_stdout.log'),'stderr':str(ROOT/'logs'/'smoke_stderr.log')}
 dump(ROOT/'launch.json',launch)
 print(json.dumps({'event':'started','pid':p.pid}),flush=True)
 last_gpu=0
 while p.poll() is None:
  row={'seconds':time.time()-start}
  try:row['child_RSS_MiB']=psutil.Process(p.pid).memory_info().rss/2**20
  except psutil.Error:pass
  if row['seconds']-last_gpu>=5:
   last_gpu=row['seconds']
   try:
    row['gpu_used_MiB']=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5).strip())
   except Exception:pass
  samples.append(row)
  if time.time()-start>1000:
   p.terminate();code=p.wait(timeout=20);break
  time.sleep(1)
 code=p.wait() if code is None else code
receipt={'child_pid':p.pid,'supervisor_pid':os.getpid(),'exit_code':code,'elapsed_seconds':time.time()-start,'peak_child_RSS_MiB_sampled':max([s.get('child_RSS_MiB',0) for s in samples],default=0),'peak_total_gpu_used_MiB_sampled':max([s.get('gpu_used_MiB',0) for s in samples],default=0),'binding':binding,'samples':samples}
dump(R/('launcher_exit_'+str(os.getpid())+'.json'),receipt)
print(json.dumps({k:v for k,v in receipt.items() if k not in ['samples','binding']}),flush=True)
sys.exit(code)
