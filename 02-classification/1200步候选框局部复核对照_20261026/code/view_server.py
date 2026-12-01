from shared import *
import argparse,mimetypes
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse

def status():
    rows=events();p=read(ROOT/'protocol.json')
    starts=[x for x in rows if x['event']=='generation_start'];ends=[x for x in rows if x['event']=='generation_complete']
    result={'state':'PREPARING','new_training_updates':0,'checkpoint_step':1200,'completed':len(ends),
        'started':len(starts),'total':p['counts']['unique_new_generation_tasks'],'cached_old_outputs':138,
        'candidate_boxes':138,'decision_counts':{},'last':ends[-1] if ends else None}
    from collections import Counter
    result['decision_counts']=dict(Counter(x['decision'] for x in ends))
    if rows:result['state']='RUNNING'
    if any(x['event']=='failure' for x in rows):result['state']='FAILED'
    if any(x['event']=='inference_complete' for x in rows):result['state']='AUDITING'
    if (ROOT/'review/supervisor_exit.json').exists():
        result['state']='NUMERIC_DONE_VISUAL_PENDING' if read(ROOT/'review/supervisor_exit.json')['exit_code']==0 else 'FAILED'
    if (ROOT/'review/completion_receipt.json').exists():result['state']=read(ROOT/'review/completion_receipt.json')['state']
    return result

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=urlparse(self.path).path
        if route=='/api/status':return self.send(json.dumps(status(),ensure_ascii=False).encode(),'application/json')
        if route in ['/api/summary','/api/gallery']:
            name='summary.json' if route.endswith('summary') else 'gallery.json';path=ROOT/'results'/name
            # These files are only exposed after the audit process has durably exited.
            if not (ROOT/'review/audit_exit.json').exists() or not path.exists():return self.send(b'{}','application/json')
            return self.send(path.read_bytes(),'application/json')
        if route.startswith('/image/'):
            identity=route.split('/')[-1]
            rec=next((r for r in read(ROOT/'data/eval_inputs.json')['records'] if r['id']==identity),None)
            if not rec:return self.send_error(404)
            return self.send(Path(rec['path']).read_bytes(),'image/jpeg')
        allowed={'/':'web/index.html','/app.js':'web/app.js','/style.css':'web/style.css',
            '/comparison.csv':'results/comparison.csv','/decisions.csv':'results/decisions.csv',
            '/coordinates.csv':'results/original_coordinates.csv','/report.md':'1200步局部复核报告.md'}
        if route.startswith('/views/'):
            path=ROOT/'data/views'/Path(route).name
            if path.suffix!='.png':return self.send_error(404)
        elif route in allowed:path=ROOT/allowed[route]
        else:return self.send_error(404)
        if not path.exists():return self.send_error(404)
        return self.send(path.read_bytes(),mimetypes.guess_type(path)[0] or 'text/plain; charset=utf-8')
    def send(self,data,mime):
        self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--status',action='store_true');ap.add_argument('--port',type=int,default=7958);a=ap.parse_args()
    if a.status:print(json.dumps(status(),ensure_ascii=True))
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
