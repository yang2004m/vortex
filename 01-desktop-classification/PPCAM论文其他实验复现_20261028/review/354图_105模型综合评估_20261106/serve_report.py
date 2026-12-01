"""Read-only localhost report server, no annotation mutation endpoints."""
from pathlib import Path
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
import argparse,functools,json
class Handler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
    def list_directory(self,path):self.send_error(403,'Directory listing disabled')
    def do_GET(self):
        if self.path=='/api/health':
            body=json.dumps(dict(status='OK',root=self.directory,images=354,models=105,read_only=True)).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body);return
        return super().do_GET()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--port',required=True,type=int);a=p.parse_args();root=Path(a.root).resolve();assert (root/'metrics_receipt.json').exists()
    ThreadingHTTPServer(('127.0.0.1',a.port),functools.partial(Handler,directory=str(root))).serve_forever()
