from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parent.parent
class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*a,**kw):super().__init__(*a,directory=str(ROOT),**kw)
 def log_message(self,*a):pass
 def end_headers(self):
  self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');super().end_headers()
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',7954),Handler)
 (ROOT/'review/server_process.json').write_text(json.dumps({'pid':os.getpid(),'port':7954,'read_only':True}),encoding='utf-8')
 server.serve_forever()
