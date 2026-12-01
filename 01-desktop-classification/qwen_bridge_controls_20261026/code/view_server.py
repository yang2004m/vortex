"""Read-only local inspection UI. Never reads a replacing training status file."""
from shared import *
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse
import argparse

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=urlparse(self.path).path
        if route=='/':path=ROOT/'web/index.html';mime='text/html; charset=utf-8'
        elif route=='/api/status':return self.payload(status())
        elif route=='/api/gallery':
            if not (ROOT/'review/integrity_audit.json').exists():return self.payload({'records':[],'human_review':'pending'})
            return self.payload(read(ROOT/'results/gallery.json'))
        elif route.startswith('/image/'):
            key=route.removeprefix('/image/').removesuffix('.jpg')
            records={r['id']:r for r in read(ROOT/'data/development_inputs.json')['records']}
            if key not in records:return self.send_error(404)
            path=ROOT/records[key]['path'];assert sha(path)==records[key]['sha256'];mime='image/jpeg'
        else:return self.send_error(404)
        body=path.read_bytes();self.send_response(200);self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def payload(self,value):
        body=json.dumps(value,ensure_ascii=False,allow_nan=False).encode();self.send_response(200)
        self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--status',action='store_true');parser.add_argument('--port',type=int,default=7963);args=parser.parse_args()
    if args.status:print(json.dumps(status(),ensure_ascii=False))
    else:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
        dump(ROOT/'review/view_server_process.json',{'pid':os.getpid(),'port':args.port,'time':utc()},new=True)
        print(json.dumps({'pid':os.getpid(),'port':args.port}),flush=True);server.serve_forever()
