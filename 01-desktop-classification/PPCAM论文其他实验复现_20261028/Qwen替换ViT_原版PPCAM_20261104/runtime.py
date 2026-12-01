"""GPU process guard with native Windows identity fallback, no mandatory CIM."""
import os,sys,subprocess,shutil,time,random,struct,ntpath,xml.etree.ElementTree as ET,ctypes
from ctypes import wintypes as w
from pathlib import Path
from contextlib import contextmanager
from common import ROOT,read,write,utc,budget
DESKTOP={'explorer.exe','searchhost.exe','startmenuexperiencehost.exe','textinputhost.exe','applicationframehost.exe',
 'shellexperiencehost.exe','snippingtool.exe','notepad.exe','lockapp.exe','shellhost.exe','acrobat.exe','windowsterminal.exe',
 'chatgpt.exe','codex.exe','dwm.exe','chrome.exe','msedge.exe','msedgewebview2.exe','wechatappex.exe','weixin.exe',
 'wechat.exe','qqmusic.exe','taskmgr.exe','v2rayn.exe','dji studio.exe','awesun.exe','promecefpluginhost.exe','microsoft.cmdpal.ui.exe'}
COMPUTE_PREFIX=('python','torchrun','accelerate','deepspeed','ollama','llama','lm studio','lmstudio','comfyui','kobold','vllm')
def kernel():
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
    k.QueryFullProcessImageNameW.argtypes=[w.HANDLE,w.DWORD,w.LPWSTR,ctypes.POINTER(w.DWORD)];k.QueryFullProcessImageNameW.restype=w.BOOL
    k.GetExitCodeProcess.argtypes=[w.HANDLE,ctypes.POINTER(w.DWORD)];k.GetExitCodeProcess.restype=w.BOOL
    k.CloseHandle.argtypes=[w.HANDLE];k.CloseHandle.restype=w.BOOL
    return k
def process_names():
    class Entry(ctypes.Structure):
        _fields_=[('dwSize',w.DWORD),('cntUsage',w.DWORD),('th32ProcessID',w.DWORD),('heap',ctypes.c_size_t),('module',w.DWORD),('threads',w.DWORD),('parent',w.DWORD),('priority',w.LONG),('flags',w.DWORD),('exe',w.WCHAR*260)]
    k=kernel();k.CreateToolhelp32Snapshot.argtypes=[w.DWORD,w.DWORD];k.CreateToolhelp32Snapshot.restype=w.HANDLE
    k.Process32FirstW.argtypes=[w.HANDLE,ctypes.POINTER(Entry)];k.Process32NextW.argtypes=[w.HANDLE,ctypes.POINTER(Entry)]
    h=k.CreateToolhelp32Snapshot(2,0)
    if h==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_last_error(),'Process snapshot failed')
    rows={};e=Entry();e.dwSize=ctypes.sizeof(e)
    try:
        ok=k.Process32FirstW(h,ctypes.byref(e))
        while ok:rows[int(e.th32ProcessID)]=e.exe;ok=k.Process32NextW(h,ctypes.byref(e))
    finally:k.CloseHandle(h)
    return rows
def identity(pid,names):
    k=kernel();h=k.OpenProcess(0x1000,False,pid)
    if not h:
        error=ctypes.get_last_error();return {'pid':pid,'name':names.get(pid,''),'path':None,'alive':False if error==87 else None,'query_error':error}
    try:
        code=w.DWORD();k.GetExitCodeProcess(h,ctypes.byref(code))
        if code.value!=259:return {'pid':pid,'name':names.get(pid,''),'path':None,'alive':False,'exit_code':code.value}
        buf=ctypes.create_unicode_buffer(32768);n=w.DWORD(len(buf));ok=k.QueryFullProcessImageNameW(h,0,buf,ctypes.byref(n))
        path=buf.value if ok else None
        return {'pid':pid,'name':ntpath.basename(path) if path else names.get(pid,''),'path':path,'alive':True,'query_error':0 if ok else ctypes.get_last_error()}
    finally:k.CloseHandle(h)
def subsystem(path):
    if not path:return None
    try:
        with open(path,'rb') as f:
            if f.read(2)!=b'MZ':return None
            f.seek(60);off=struct.unpack('<I',f.read(4))[0];f.seek(off)
            if f.read(4)!=b'PE\0\0':return None
            f.seek(off+24+68);return struct.unpack('<H',f.read(2))[0]
    except (OSError,struct.error):return None
def classify(row):
    name=(row.get('name') or '').lower();kind=row.get('type','');path=row.get('path')
    if row.get('alive') is False:return 'exited','Native process handle confirms exit; stale driver entry'
    if name.startswith(COMPUTE_PREFIX) or name in {'r.exe','rscript.exe','julia.exe','matlab.exe','nvidia-cuda-mps-server.exe'}:return 'blocked','Compute/training runtime identity'
    if kind=='C':return 'blocked','Dedicated GPU compute process'
    if kind=='G':return 'desktop','Driver reports graphics process'
    if kind!='C+G':return 'blocked','Unrecognized driver process type'
    if name=='dwm.exe' and row.get('query_error')==5 and row.get('native_snapshot_verified'):
        return 'desktop','Protected Windows desktop compositor verified in native process snapshot; limited-query path denial is expected'
    if not path or row.get('alive') is not True:return 'blocked','GPU process identity could not be verified'
    if name in DESKTOP or name.startswith('powertoys.'):return 'desktop','Recognized desktop app with live PID image path'
    if row.get('pe_subsystem')==2:return 'desktop','Live Windows GUI application; C+G alone is not evidence of training'
    return 'blocked','Unresolved C+G executable; inspect diagnostic rather than disabling guard'
def guard(destination=None):
    smi=shutil.which('nvidia-smi')
    if not smi:raise RuntimeError('nvidia-smi unavailable; driver diagnostic required')
    p=subprocess.run([smi,'-q','-x'],capture_output=True,text=True,timeout=25,check=True);tree=ET.fromstring(p.stdout)
    names=process_names();rows=[]
    for x in tree.findall('.//process_info'):
        pid=int(x.findtext('pid'));v=identity(pid,names);v['native_snapshot_verified']=pid in names;v['type']=x.findtext('type');v['pe_subsystem']=subsystem(v.get('path'));v['decision'],v['reason']=classify(v);rows.append(v)
    gpu=tree.find('gpu');free=int(gpu.findtext('fb_memory_usage/free').split()[0]);blocked=[r for r in rows if r['decision']=='blocked']
    result={'utc':utc(),'method':'NVIDIA XML + native Toolhelp snapshot + live PID image path + PE GUI classification; no CIM dependency',
        'free_gpu_mib':free,'minimum_free_gpu_mib':read(ROOT/'config.json')['min_free_gpu_mib'],'processes':rows,'blocked':blocked,
        'scope':'Training-runtime and resource-conflict guard, not a proof that arbitrary GUI applications never compute. No processes are killed by this check.'}
    if destination:write(destination,result)
    if rows and all(r.get('query_error')==5 and not r.get('path') for r in rows):
        raise RuntimeError('This execution sandbox hides all external process identities. Run the same -CheckOnly command in a normal Windows PowerShell terminal; do not disable process checks. Diagnostic saved; no CUDA work started.')
    if blocked:raise RuntimeError('GPU startup check blocked: '+str([{'pid':r['pid'],'name':r['name'],'reason':r['reason']} for r in blocked])+'. See saved startup diagnostic; no training started.')
    if free<result['minimum_free_gpu_mib']:raise RuntimeError(f'GPU free memory {free}MiB is below declared minimum; see diagnostic.')
    return result
@contextmanager
def single_gpu_lock():
    k=kernel();k.CreateMutexW.argtypes=[ctypes.c_void_p,w.BOOL,w.LPCWSTR];k.CreateMutexW.restype=w.HANDLE
    k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];k.ReleaseMutex.argtypes=[w.HANDLE]
    h=k.CreateMutexW(None,False,'Local\\Aurora_Manual_Training_GPU0');code=k.WaitForSingleObject(h,0)
    if code not in [0,0x80]:k.CloseHandle(h);raise RuntimeError('Another experiment owns the GPU training lock; no launch')
    try:yield
    finally:k.ReleaseMutex(h);k.CloseHandle(h)
def seed(value):
    import numpy as np,torch
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
def cuda():
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; formal training never falls back to CPU')
    torch.set_num_threads(2);return torch.device('cuda:0')
def memory():
    import torch
    if torch.cuda.max_memory_allocated()>read(ROOT/'config.json')['max_cuda_gib']*1024**3:raise RuntimeError('CUDA allocation budget exceeded')
def run_child(run,label,args,cpu=False):
    run=Path(run);check=None if cpu else guard(run/f'{label}_gpu_check.json');env=os.environ.copy()
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    log=run/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True);started=time.time();proc=None
    with log.open('w',encoding='utf-8') as f:
        proc=subprocess.Popen([sys.executable,'-B',*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        write(run/f'{label}_launch.json',{'pid':proc.pid,'argv':args,'utc':utc(),'gpu_guard':check})
        try:
            with log.open(encoding='utf-8',errors='replace') as reader:
                while True:
                    try:code=proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:code=None
                    chunk=reader.read()
                    if chunk:print(chunk,end='',flush=True)
                    if code is not None:break
                    budget(run,started)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
            raise
        finally:write(run/f'{label}_process_exit.json',{'pid':proc.pid,'exit_code':proc.returncode,'durable_wait':proc.returncode is not None,'utc':utc()})
    if code:raise RuntimeError(f'{label} failed with exit {code}; log {log}; no automatic retry')
if __name__=='__main__':
    from datetime import datetime
    p=ROOT/'checks/startup_diagnostics'/f'{datetime.now():%Y%m%d_%H%M%S_%f}.json'
    try:
        x=guard(p);print('STARTUP CHECK PASS; verified desktop apps='+str(sum(r['decision']=='desktop' for r in x['processes']))+'; free GPU MiB='+str(x['free_gpu_mib'])+'; no CUDA training/forward executed.',flush=True)
    except BaseException as e:
        if not p.exists():write(p,{'utc':utc(),'exception':repr(e),'training_started':False})
        raise
