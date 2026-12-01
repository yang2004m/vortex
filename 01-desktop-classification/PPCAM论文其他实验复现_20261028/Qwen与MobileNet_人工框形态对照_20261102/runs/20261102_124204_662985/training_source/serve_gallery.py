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
            if self.path=='/api/images':
                manifest=run/'dataset/manifest.json'
                if manifest.exists():
                    rows=json.loads(manifest.read_text(encoding='utf-8'))['rows']
                else:
                    groups={}
                    for p in (run/'dataset/geometry').glob('*.json'):
                        try:groups[p.stem]=json.loads(p.read_text(encoding='utf-8'))
                        except (ValueError,OSError):continue
                    rows=[]
                    for p in sorted((run/'dataset/images').glob('*.png')):
                        fields=p.stem.rsplit('_d',1);gid=fields[0]
                        if len(fields)!=2 or gid not in groups:continue
                        difficulty,present=map(int,fields[1].split('_'));g=groups[gid]
                        rows.append({'id':p.stem,'image':'images/'+p.name,'split':g['split'],'present':bool(present),'difficulty':difficulty,
                            'reference_index':g['reference_index'],'boxes':[g['bbox_xyxy']] if present else []})
                data=json.dumps({'rows':rows,'expected':2304,'complete':manifest.exists(),'gallery_ready':(run/'gallery_receipt.json').exists()},ensure_ascii=False).encode('utf-8')
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            elif self.path=='/api/progress':
                files=list((run/'dataset/images').glob('*.png'));ready=(run/'gallery_receipt.json').exists()
                data=json.dumps({'images':len(files),'expected':2304,'gallery_ready':ready,'training_started':False},ensure_ascii=False).encode('utf-8')
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            elif self.path=='/':
                self.send_response(302);self.send_header('Location','/live_gallery.html');self.end_headers()
            else:super().do_GET()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    receipt=run/'gallery_server_receipt.json'
    receipt.write_text(json.dumps({'pid':os.getpid(),'run':str(run),'host':'127.0.0.1','port':args.port,'read_only':True},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Gallery http://127.0.0.1:{args.port}/',flush=True)
    server.serve_forever()
if __name__=='__main__':main()
