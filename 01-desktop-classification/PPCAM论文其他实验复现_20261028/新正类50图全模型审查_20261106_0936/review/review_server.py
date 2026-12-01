"""Local human review of existing outputs. No model inference; source images read-only."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import argparse,json,threading,datetime,uuid,os,math,hashlib,urllib.parse,csv,io,mimetypes,functools
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
class Conflict(ValueError):pass
class Store:
    def __init__(self,root,data):
        self.root=Path(root);self.data=data;self.images={x['key']:x for x in data['images']};self.models={x['job']:x for x in data['models_data']};self.lock=threading.Lock()
        self.pred={(m['job'],r['key']):r for m in data['models_data'] for r in m['records']}
        (self.root/'state/current').mkdir(parents=True,exist_ok=True);(self.root/'state/history').mkdir(parents=True,exist_ok=True)
    def all(self):return {k:read(self.root/'state/current'/f'{k}.json') for k in self.images if (self.root/'state/current'/f'{k}.json').exists()}
    def save(self,payload):
        key=payload.get('image_key');assert key in self.images,'Unknown image'
        im=self.images[key];label=payload.get('label');assert label is None or type(label) is int and label in (0,1),'Bad class label'
        box=payload.get('box');job=payload.get('source_job');source=None
        if job:
            assert job in self.models,'Unknown source model';pr=self.pred[job,key]
            source=dict(job=job,configuration=self.models[job]['id'],seed=self.models[job]['seed'],
                predicted_boxes=pr['predictions'],classification_logit=pr['classification_logit'],classifier_trained=self.models[job]['classifier_trained'])
        if label==1:
            assert isinstance(box,list) and len(box)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in box),'Need one finite box'
            box=list(map(float,box));x1,y1,x2,y2=box;assert 0<=x1<x2<=im['width'] and 0<=y1<y2<=im['height'],'Box outside image or degenerate'
        else:assert box is None,'Negative/uncertain record must have no final box'
        note=payload.get('note','');assert isinstance(note,str) and len(note)<=4000
        assert payload.get('confirmation')=='explicit_human_save','Explicit human save required'
        with self.lock:
            current=self.root/'state/current'/f'{key}.json';previous=read(current) if current.exists() else None;rev=previous['revision'] if previous else 0
            if payload.get('expected_revision',0)!=rev:raise Conflict('This image was changed in another window. Reload the saved review before saving.')
            original_box=source['predicted_boxes'][0]['xyxy'] if source and source['predicted_boxes'] else None
            edited=box is not None and (original_box is None or any(abs(a-b)>1e-6 for a,b in zip(box,original_box)))
            state='uncertain' if label is None else ('negative' if label==0 else 'accepted')
            record=dict(schema='human_single_box_review_v1',image_key=key,filename=im['filename'],original_image_path=im['original_path'],image_sha256=im['image_sha256'],
                width=im['width'],height=im['height'],coordinate_convention='continuous original-image xyxy',label=label,box=box,status=state,
                source=source,manually_adjusted=edited,human_confirmed=True,note=note,revision=rev+1,
                reviewed_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                inference_phase='fixed final',frame_name_training_overlap=im.get('frame_name_training_overlap',False),
                annotation_provenance='Human selection/edit assisted by existing model candidates; not independent blind benchmark truth')
            hist=self.root/'state/history'/key;hist.mkdir(exist_ok=True)
            content=json.dumps(record,ensure_ascii=False,indent=2);history=hist/(f'revision_{rev+1:04d}_'+uuid.uuid4().hex+'.json')
            with history.open('x',encoding='utf-8') as f:f.write(content);f.flush();os.fsync(f.fileno())
            tmp=current.with_suffix('.'+uuid.uuid4().hex+'.tmp')
            with tmp.open('x',encoding='utf-8') as f:f.write(content);f.flush();os.fsync(f.fileno())
            os.replace(tmp,current)
            with (self.root/'state/review_journal.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(image_key=key,revision=rev+1,status=state,history=str(history.relative_to(self.root)),reviewed_china=record['reviewed_china']),ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            return record
    def export(self):
        reviews=self.all();return dict(schema='human_single_box_dataset_v1',dataset_path=self.data['dataset_path'],total_images=len(self.images),reviewed_images=len(reviews),
            unreviewed=[k for k in self.images if k not in reviews],records=list(reviews.values()),independent_blind_evaluation=False,
            note='Only explicit human decisions are included; unreviewed model boxes are not final annotations.')
    @functools.lru_cache(maxsize=512)
    def heat(self,job,key,kind="objectness"):
        import numpy as np,cv2
        from PIL import Image
        if not hasattr(self,'heat_array'):
            with self.lock:
                if not hasattr(self,'heat_array'):self.heat_array=np.load(self.root/'compact_outputs/compact_heatmaps.npz',allow_pickle=False)
        mi,ri=self.pred[job,key]['heat_grid_index'];grid=self.heat_array["P_uint8" if kind=="P" else "objectness_uint8"][mi,ri]
        heat=np.asarray(Image.fromarray(grid).resize((440,440),Image.Resampling.BILINEAR))
        rgb=cv2.cvtColor(cv2.applyColorMap(heat,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        with Image.open(self.root/self.images[key]['image']) as im:original=np.asarray(im.convert('RGB'))
        result=Image.fromarray(np.uint8(.55*original+.45*rgb));buf=io.BytesIO();result.save(buf,format='JPEG',quality=90);return buf.getvalue()

def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args):pass
        def send(self,data,status=200,kind='application/json; charset=utf-8',filename=None):
            if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store' if kind.startswith('application/json') or kind.startswith('text/html') else 'private, max-age=86400')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer')
            if filename:self.send_header('Content-Disposition','attachment; filename="'+filename+'"')
            self.end_headers();self.wfile.write(data)
        def file(self,p):
            p=Path(p);assert p.is_file();self.send(p.read_bytes(),kind=mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
        def do_GET(self):
            path=urllib.parse.urlsplit(self.path).path
            try:
                if path=='/report.html':return self.file(store.root/'report.html')
                if path in ('/','/index.html'):return self.file(store.root/'index.html')
                if path=='/api/health':return self.send(dict(status='OK',root=str(store.root),images=len(store.images),models=len(store.models),new_inference_forwards=0))
                if path=='/api/data':return self.send(store.data)
                if path=='/api/reviews':return self.send(store.all())
                if path=='/api/export':return self.send(store.export(),filename='human_final_annotations.json')
                if path=='/api/export.csv':
                    buf=io.StringIO();w=csv.writer(buf);w.writerow(['filename','image_sha256','human_label','status','x1','y1','x2','y2','source_configuration','source_seed','manually_adjusted','revision','note'])
                    for r in store.all().values():
                        src=r['source'] or {};w.writerow([r['filename'],r['image_sha256'],r['label'],r['status'],*(r['box'] or ['']*4),src.get('configuration',''),src.get('seed',''),r['manually_adjusted'],r['revision'],r['note']])
                    return self.send(('\ufeff'+buf.getvalue()).encode('utf-8'),kind='text/csv; charset=utf-8',filename='human_final_annotations.csv')
                if path.startswith('/image/'):
                    key=urllib.parse.unquote(path[len('/image/'):]);assert key in store.images;return self.file(store.root/store.images[key]['image'])
                if path.startswith('/pattern/'):
                    parts=path.split('/');assert len(parts)==4;job,key=parts[2:];assert store.models[job].get('has_pattern');return self.send(store.heat(job,key,'P'),kind='image/jpeg')
                if path.startswith('/heat/'):
                    parts=path.split('/');assert len(parts)==4;job,key=parts[2:];assert (job,key) in store.pred
                    return self.send(store.heat(job,key),kind='image/jpeg')
                self.send(dict(error='Not found'),404)
            except (AssertionError,KeyError,FileNotFoundError):self.send(dict(error='Not found'),404)
        def do_POST(self):
            try:
                assert self.path=='/api/save';assert self.headers.get('X-Aurora-Review')=='1','Missing review header'
                origin=self.headers.get('Origin');expected='http://'+self.headers.get('Host','')
                assert origin in (None,expected),'Invalid origin'
                length=int(self.headers.get('Content-Length','0'));assert 0<length<=65536
                payload=json.loads(self.rfile.read(length));self.send(dict(status='SAVED',record=store.save(payload)))
            except Conflict as e:self.send(dict(error=str(e)),409)
            except (AssertionError,ValueError,TypeError,KeyError) as e:self.send(dict(error=str(e)),400)
    return Handler

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,required=True);a=parser.parse_args()
    data=read(ROOT/'review_data.json');receipt=read(ROOT/'scope_receipt.json');assert hashlib.sha256((ROOT/'review_data.json').read_bytes()).hexdigest()==receipt['review_data_sha256']
    store=Store(ROOT,data);lock=(ROOT/'state/server.lock').open('a+b');lock.seek(0)
    if os.name=='nt':
        import msvcrt
        if not lock.read(1):lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(store));print('REVIEW_READY',a.port,flush=True);server.serve_forever()
if __name__=='__main__':main()
