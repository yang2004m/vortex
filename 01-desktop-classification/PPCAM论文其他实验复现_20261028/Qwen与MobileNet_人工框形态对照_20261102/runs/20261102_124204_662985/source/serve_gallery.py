"""Read-only loopback gallery server for one explicit generated run."""
from pathlib import Path
import argparse,json,os,time
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import quote
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--port',type=int,default=7997)
    args=ap.parse_args();run=Path(args.run).resolve()
    assert (run/'run_receipt.json').is_file()
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(run),**kw)
        def do_GET(self):
            if self.path=='/api/progress':
                files=list((run/'dataset/images').glob('*.png'));ready=(run/'gallery_receipt.json').exists()
                data=json.dumps({'images':len(files),'expected':2304,'gallery_ready':ready,'training_started':False},ensure_ascii=False).encode('utf-8')
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            elif self.path=='/':
                self.send_response(302);self.send_header('Location','/'+quote('全部新合成图.html'));self.end_headers()
            else:super().do_GET()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    receipt=run/'gallery_server_receipt.json'
    receipt.write_text(json.dumps({'pid':os.getpid(),'run':str(run),'host':'127.0.0.1','port':args.port,'read_only':True},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Gallery http://127.0.0.1:{args.port}/',flush=True)
    server.serve_forever()
if __name__=='__main__':main()
