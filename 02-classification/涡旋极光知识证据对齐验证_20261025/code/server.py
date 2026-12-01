from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs,unquote
import json,secrets,mimetypes,sys,argparse,traceback,os,re
from store import Store,Conflict,ROOT,utc

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=7953);p.add_argument('--storage');p.add_argument('--test',action='store_true');a=p.parse_args();store=Store(a.storage,test_mode=a.test);token=secrets.token_urlsafe(32);origin='http://127.0.0.1:'+str(a.port)
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,fmt,*values):sys.stderr.write(utc()+' '+fmt%values+'\n');sys.stderr.flush()
  def respond(self,obj,code=200):
   raw=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_safe_headers('application/json; charset=utf-8',len(raw));self.end_headers();self.wfile.write(raw)
  def send_safe_headers(self,kind,size):
   self.send_header('Content-Type',kind);self.send_header('Content-Length',str(size));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','same-origin');self.send_header('X-Frame-Options','DENY');self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
  def file(self,p,download=False):
   p=Path(p)
   if not p.is_file():raise KeyError('文件不存在')
   self.send_response(200);self.send_safe_headers(mimetypes.guess_type(p.name)[0] or 'application/octet-stream',p.stat().st_size)
   if download:self.send_header('Content-Disposition','attachment; filename="'+p.name+'"')
   self.end_headers()
   with p.open('rb') as f:
    for b in iter(lambda:f.read(1048576),b''):self.wfile.write(b)
  def route(self,post=False):
   if self.headers.get('Host') not in ('127.0.0.1:'+str(a.port),'localhost:'+str(a.port)):return self.respond({'error':'Host不允许'},403)
   u=urlparse(self.path);parts=[unquote(x) for x in u.path.strip('/').split('/') if x];q=parse_qs(u.query)
   if post:
    if self.headers.get('Origin') not in (None,origin,'http://localhost:'+str(a.port)):return self.respond({'error':'来源不允许'},403)
    if not secrets.compare_digest(self.headers.get('X-Evidence-Token',''),token):return self.respond({'error':'请刷新页面后再保存'},403)
    if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('仅接受JSON')
    n=int(self.headers.get('Content-Length','0'))
    if not 0<n<=256000:raise ValueError('保存内容大小无效')
    def bad(v):raise ValueError('不接受非有限数值')
    payload=json.loads(self.rfile.read(n),parse_constant=bad)
    if not isinstance(payload,dict):raise ValueError('请求格式无效')
    if len(parts)==3 and parts[:2]==['api','save']:return self.respond({'annotation':store.save(parts[2],payload),'counts':store.counts()})
    if parts==['api','export']:return self.respond(store.export())
    raise KeyError('接口不存在')
   if not parts:return self.file(ROOT/'web/index.html')
   if parts in (['app.js'],['style.css']):return self.file(ROOT/'web'/parts[0])
   if parts==['api','bootstrap']:return self.respond({'token':token,'schema':store.schema,'knowledge':store.knowledge,'knowledge_preview_sha256':store.config['knowledge_preview_sha256'],'counts':store.counts(),'test_mode':a.test,'project_id':store.config['project_id'],'training_state':'paused_for_human_annotations'})
   if parts==['api','list']:return self.respond(store.listing(q.get('scope',['priority'])[0],q.get('search',[''])[0],q.get('pending',['0'])[0]=='1'))
   if len(parts)==3 and parts[:2]==['api','case']:return self.respond(store.case(parts[2]))
   if len(parts)==2 and parts[0]=='original':return self.file(store.original(parts[1]))
   if len(parts)==4 and parts[:2]==['api','export'] and parts[3]=='download' and re.fullmatch(r'\d{8}_\d{6}_[a-f0-9]{8}',parts[2]):return self.file(store.storage/'exports'/(parts[2]+'.zip'),True)
   raise KeyError('页面不存在')
  def call(self,post=False):
   try:self.route(post)
   except (ConnectionResetError,BrokenPipeError):pass
   except Conflict as e:self.respond({'error':str(e)},409)
   except (ValueError,TypeError,json.JSONDecodeError) as e:self.respond({'error':str(e)},400)
   except KeyError as e:self.respond({'error':str(e)},404)
   except Exception:traceback.print_exc();self.respond({'error':'服务处理失败，日志已保留'},500)
  def do_GET(self):self.call()
  def do_POST(self):self.call(True)
 server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);server.daemon_threads=True
 info={'state':'serving_annotation_only_training_paused','port':a.port,'pid':os.getpid(),'test_mode':a.test,'storage':str(store.storage),'started_utc':utc(),'optimizer_updates':0}
 (store.storage/'server_status.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'url':origin,'pid':os.getpid(),'priority_images':len(store.queue),'total':len(store.records),'test_mode':a.test}),flush=True);server.serve_forever()
if __name__=='__main__':main()