"""User-requested OS stop at next completed epoch; never edits frozen code."""
import ctypes,json,os,shutil,time,traceback,hashlib
from ctypes import wintypes
from pathlib import Path
from datetime import datetime,timezone,timedelta
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1];PID=51784
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
k=ctypes.WinDLL('kernel32',use_last_error=True);nt=ctypes.WinDLL('ntdll')
k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
k.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)];k.QueryFullProcessImageNameW.restype=wintypes.BOOL
k.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)];k.GetProcessTimes.restype=wintypes.BOOL
k.TerminateProcess.argtypes=[wintypes.HANDLE,wintypes.UINT];k.TerminateProcess.restype=wintypes.BOOL
k.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];k.WaitForSingleObject.restype=wintypes.DWORD
k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetExitCodeProcess.restype=wintypes.BOOL
k.CloseHandle.argtypes=[wintypes.HANDLE];nt.NtSuspendProcess.argtypes=[wintypes.HANDLE];nt.NtSuspendProcess.restype=ctypes.c_long
handle=k.OpenProcess(0x1000|0x0800|0x0001|0x100000,False,PID)
if not handle:raise ctypes.WinError(ctypes.get_last_error())
buf=ctypes.create_unicode_buffer(32768);n=wintypes.DWORD(len(buf));assert k.QueryFullProcessImageNameW(handle,0,buf,ctypes.byref(n))
assert Path(buf.value).as_posix().lower()=='d:/codexenvs/classification/python.exe'
times=[wintypes.FILETIME() for _ in range(4)];assert k.GetProcessTimes(handle,*[ctypes.byref(t) for t in times])
creation=((times[0].dwHighDateTime<<32)|times[0].dwLowDateTime)/1e7-11644473600
assert abs(creation-1793154169.712)<2,'PID reused or wrong worker'
with (BASE/'pause_request.json').open('x',encoding='utf-8') as f:json.dump({'time':now(),'instruction':'先暂停当前的训练，准备随时继续','pid':PID,'expected_creation_unix':1793154169.712,'controller_pid':os.getpid(),'strategy':'next completed epoch -> suspend -> copy and verify full checkpoint -> terminate only this worker with user-pause code99','frozen_source_edited':False},f,ensure_ascii=False,indent=2)
try:
 journal=ROOT/'results/events.jsonl';last_epoch=0
 with journal.open(encoding='utf-8') as f:
  while line:=f.readline():
   if not line.endswith('\n'):f.seek(f.tell()-len(line));break
   r=json.loads(line)
   if r.get('event')=='epoch_complete':last_epoch=r['epoch']
  target=last_epoch+1;print(f'WAITING_NEXT_DURABLE_EPOCH {target}',flush=True);begin=time.monotonic();reason='next_epoch'
  while True:
   pos=f.tell();line=f.readline()
   if line and line.endswith('\n'):
    r=json.loads(line)
    if r.get('event')=='epoch_complete' and r['epoch']>=target:break
   else:
    f.seek(pos)
    if time.monotonic()-begin>420:reason='bounded_wait_timeout_use_last_full_checkpoint';break
    time.sleep(.005)
 assert nt.NtSuspendProcess(handle)==0,'OS suspend failed'
 write(BASE/'worker_suspended.json',{'time':now(),'pid':PID,'creation_unix':creation,'reason':reason,'observed_completed_epoch_target':target})
 source=ROOT/'results/checkpoints/last.pt';assert source.exists()
 destination=BASE/'pause_checkpoint.pt';temporary=BASE/'pause_checkpoint.pt.copying'
 shutil.copyfile(source,temporary);os.replace(temporary,destination);assert sha(source)==sha(destination)
 import torch
 state=torch.load(destination,map_location='cpu',weights_only=False)
 for key in ['model','optimizer','scheduler','scaler','rng_python','rng_numpy','rng_torch','rng_cuda','epoch_completed','attempts','actual_optimizer_updates','AMP_skips','protocol_sha256']:assert key in state
 assert state['protocol_sha256']==sha(ROOT/'protocol.json')
 assert len(state['model'])==152 and all(torch.isfinite(v).all() for v in state['model'].values())
 assert {int(v['step'].item()) for v in state['optimizer']['state'].values()}=={state['actual_optimizer_updates']}
 assert state['scheduler']['T_max']==200 and state['attempts']==state['epoch_completed']*684
 counts={'batch_start':0,'batch_complete':0,'updated':0,'AMP_skips':0};tail=[]
 with journal.open(encoding='utf-8') as f:
  for line in f:
   if not line.endswith('\n'):continue
   r=json.loads(line)
   if r['event'] in ['batch_start','batch_complete']:counts[r['event']]+=1
   if r['event']=='batch_complete':counts['updated' if r['updated'] else 'AMP_skips']+=1
   if r.get('attempt',0)>state['attempts']:tail.append(r)
 assert k.TerminateProcess(handle,99),'OS stop failed'
 assert k.WaitForSingleObject(handle,10000)==0,'no durable process exit'
 code=wintypes.DWORD();assert k.GetExitCodeProcess(handle,ctypes.byref(code)) and code.value==99
 anchor=json.loads((ROOT/'review/gpu_preflight_start.json').read_text(encoding='utf-8'));used=time.monotonic()-anchor['monotonic']
 receipt={'time':now(),'status':'USER_PAUSED_DURABLE_CHECKPOINT_READY','pid':PID,'worker_exit_code':99,'exit_reason':'explicit user pause, not numerical failure','epoch_completed':state['epoch_completed'],'next_epoch':state['epoch_completed']+1,'checkpoint_attempts':state['attempts'],'checkpoint_updates':state['actual_optimizer_updates'],'checkpoint_AMP_skips':state['AMP_skips'],'journal_observed_counts':counts,'tail_after_checkpoint':tail,'checkpoint':str(destination),'checkpoint_sha256':sha(destination),'source_last_checkpoint_sha256':sha(source),'protocol_sha256':sha(ROOT/'protocol.json'),'freeze_sha256':sha(ROOT/'review/freeze.json'),'active_elapsed_seconds_used':used,'remaining_active_budget_seconds':max(0,8*3600-used),'paused_time_excluded_from_future_active_budget':True,'state_fields':list(state),'new_optimizer_updates':0,'resume_not_launched':True,'partial_uncommitted_step_possible':any(r['event']=='batch_start' for r in tail)}
 write(BASE/'pause_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=True),flush=True)
except BaseException:
 write(BASE/'pause_controller_error.json',{'time':now(),'traceback':traceback.format_exc()});raise
finally:k.CloseHandle(handle)
