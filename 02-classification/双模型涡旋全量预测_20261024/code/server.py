from job_io import *
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit,parse_qs
import mimetypes,io
CASES={c['id']:c for c in cases()}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,data,kind='application/json; charset=utf-8'):
  if not isinstance(data,bytes):data=(json.dumps(data,ensure_ascii=False,allow_nan=False) if not isinstance(data,str) else data).encode('utf-8')
  self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
 def do_GET(self):
  try:
   u=urlsplit(self.path);q=parse_qs(u.query);path=u.path
   if path=='/api/list':
    cat=read(ROOT/'web/catalog.json') if (ROOT/'web/catalog.json').exists() else dict(records=[],counts={});search=q.get('search',[''])[0].casefold();filt=q.get('filter',['all'])[0];page=max(1,int(q.get('page',['1'])[0]));rr=cat['records']
    if search:rr=[r for r in rr if search in (r['filename']+' '+r['id']).casefold()]
    if filt=='different':rr=[r for r in rr if r['qwen'] and r['detector'] and r['qwen']['count']!=r['detector']['count']]
    if filt in ['qwen_empty','detector_empty']:
     m=filt.split('_')[0];rr=[r for r in rr if r[m] and r[m]['count']==0]
    if filt=='both':rr=[r for r in rr if r['qwen'] and r['detector']]
    if filt=='conflict':rr=[r for r in rr if r['folder_label_conflict']]
    if filt=='legacy':rr=[r for r in rr if r['legacy39_id']]
    out=dict(total=P['cases'],filtered=len(rr),page=page,page_size=12,counts=cat.get('counts',{}),updated_utc=cat.get('updated_utc'),records=rr[(page-1)*12:page*12]);out['status']=read(ROOT/'results/pipeline_status.json') if (ROOT/'results/pipeline_status.json').exists() else {'state':'preparing'}
    out['workers']={m:read(ROOT/'results'/('status_'+m+'.json')) for m in ['detector','qwen'] if (ROOT/'results'/('status_'+m+'.json')).exists()};return self.send(out)
   if path.startswith('/api/case/'):
    ident=path.rsplit('/',1)[1];c=CASES[ident];return self.send(dict(case=c,predictions={m:read(pred_path(m,c)) if pred_path(m,c).exists() else None for m in ['qwen','detector']}))
   if path.startswith('/original/'):
    c=CASES[path.rsplit('/',1)[1]];return self.send(Path(c['path']).read_bytes(),'image/jpeg')
   if path.startswith('/render/'):
    parts=path.split('/');m,ident=parts[2:];assert m in ['qwen','detector'] and ident in CASES;p=ROOT/'renders'/m/(ident+'.jpg');return self.send(p.read_bytes(),'image/jpeg')
   downloads={'coordinates.csv':ROOT/'results/box_coordinates.csv','images.csv':ROOT/'results/image_results.csv','sources.csv':ROOT/'data/source_aliases.csv','qwen.json':ROOT/'results/predictions_qwen.json','detector.json':ROOT/'results/predictions_detector.json'}
   if path.startswith('/download/'):
    p=downloads[path.rsplit('/',1)[1]];return self.send(p.read_bytes(),'text/csv; charset=utf-8' if p.suffix=='.csv' else 'application/json; charset=utf-8')
   if path in ['/','/index.html']:return self.send((ROOT/'web/index.html').read_text(encoding='utf-8-sig'),'text/html; charset=utf-8')
   self.send_error(404)
  except (KeyError,FileNotFoundError):self.send_error(404)
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as e:self.send_error(500,str(e))
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',7947),Handler);dump(ROOT/'results/gallery_server.json',dict(pid=os.getpid(),url='http://127.0.0.1:7947/',time=utc(),readonly=True));print('Gallery http://127.0.0.1:7947/',flush=True);server.serve_forever()
