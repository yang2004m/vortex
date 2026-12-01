"""Read-only local result server; mutable files opened with Windows delete sharing.
Does not modify training code, optimizer, data, or frozen binding.
"""
from pathlib import Path
import os,sys,json,ctypes,io,http.server,msvcrt
from ctypes import wintypes
R=Path(__file__).resolve().parents[1]
_k=ctypes.WinDLL('kernel32',use_last_error=True)
_k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
_k.CreateFileW.restype=wintypes.HANDLE
_k.CloseHandle.argtypes=[wintypes.HANDLE];_k.CloseHandle.restype=wintypes.BOOL

def open_shared(path):
 h=_k.CreateFileW(str(Path(path).resolve()),0x80000000,1|2|4,None,3,0x80,None)
 if h==wintypes.HANDLE(-1).value:raise ctypes.WinError(ctypes.get_last_error())
 try:fd=msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY)
 except BaseException:_k.CloseHandle(h);raise
 return os.fdopen(fd,'rb')

def read_json_shared(path):
 with open_shared(path) as f:return json.loads(f.read().decode('utf-8-sig'))

class Handler(http.server.SimpleHTTPRequestHandler):
 def __init__(self,*a,**k):super().__init__(*a,directory=str(R),**k)
 def send_head(self):
  p=Path(self.translate_path(self.path))
  if p.is_dir():return super().send_head()
  try:f=open_shared(p)
  except OSError:self.send_error(404,'File unavailable');return None
  try:
   st=os.fstat(f.fileno());self.send_response(200);self.send_header('Content-Type',self.guess_type(str(p)));self.send_header('Content-Length',str(st.st_size));self.send_header('Last-Modified',self.date_time_string(st.st_mtime))
   if p.suffix=='.json':self.send_header('Cache-Control','no-store')
   self.end_headers();return f
  except BaseException:f.close();raise

def tests():
 d=R/'review/io_fixture';d.mkdir(exist_ok=True);p=d/'controlled_state.json';tmp=d/'controlled_next.json';p.write_text('{"n":0}',encoding='utf-8');tmp.write_text('{"n":1}',encoding='utf-8')
 ordinary_blocked=False
 with p.open('rb') as f:
  try:os.replace(tmp,p)
  except PermissionError as e:ordinary_blocked=True;ordinary_winerror=e.winerror
 assert ordinary_blocked,'Expected Windows ordinary read handle to deny replacement'
 tmp.write_text('{"n":2}',encoding='utf-8')
 with open_shared(p) as f:
  before=json.loads(f.read().decode());os.replace(tmp,p);f.seek(0);still_old=json.loads(f.read().decode())
 assert before==still_old and read_json_shared(p)=={'n':2}
 return {'state':'PASS','ordinary_open_read_reproduces_Windows_replace_denial':ordinary_blocked,'ordinary_winerror':ordinary_winerror,'shared_delete_read_allows_atomic_replace_while_open':True,'open_reader_preserves_old_snapshot':True,'training_updates':0,'training_files_changed':False,'does_not_establish_original_lock_owner':True}
if __name__=='__main__':
 if '--test' in sys.argv:print(json.dumps(tests()));sys.exit(0)
 if '--status' in sys.argv:print(json.dumps(read_json_shared(R/'results/pipeline_status.json'),ensure_ascii=True));sys.exit(0)
 http.server.ThreadingHTTPServer.allow_reuse_address=True
 with http.server.ThreadingHTTPServer(('127.0.0.1',7951),Handler) as server:
  print(json.dumps({'state':'serving_read_only','port':7951,'root':str(R),'pid':os.getpid(),'mutable_reads_allow_shared_delete':True},ensure_ascii=True),flush=True);server.serve_forever()
