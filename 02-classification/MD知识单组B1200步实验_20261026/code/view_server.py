"""Loopback journal viewer and append-only human review; never invokes the model."""
from shared import *
import argparse, csv, io, mimetypes, secrets, sqlite3, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs


class Conflict(ValueError):pass


class ReviewStore:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.execute('CREATE TABLE IF NOT EXISTS revisions (n INTEGER PRIMARY KEY AUTOINCREMENT, item TEXT NOT NULL, revision INTEGER NOT NULL, request_id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, created TEXT NOT NULL, UNIQUE(item,revision))')
    def load(self,item):
        with sqlite3.connect(self.path) as c:
            r=c.execute('SELECT revision,payload,created FROM revisions WHERE item=? ORDER BY revision DESC LIMIT 1',(item,)).fetchone()
        return {'revision':r[0],'value':json.loads(r[1]),'created':r[2]} if r else {'revision':0,'value':{'labels':{},'note':''}}
    def save(self,item,expected,request_id,value):
        payload=json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)
        with sqlite3.connect(self.path,timeout=10) as c:
            c.execute('PRAGMA synchronous=FULL');c.execute('BEGIN IMMEDIATE')
            previous=c.execute('SELECT item,revision,payload FROM revisions WHERE request_id=?',(request_id,)).fetchone()
            if previous:
                if previous[0]!=item or previous[2]!=payload:raise Conflict('同一保存请求内容不一致，请重新保存。')
                return {'revision':previous[1],'value':json.loads(previous[2]),'idempotent':True}
            latest=c.execute('SELECT MAX(revision) FROM revisions WHERE item=?',(item,)).fetchone()[0] or 0
            if expected!=latest:raise Conflict('此项已在其他窗口更新，请刷新后再保存。')
            created=utc();revision=latest+1
            c.execute('INSERT INTO revisions(item,revision,request_id,payload,created) VALUES(?,?,?,?,?)',
                      (item,revision,request_id,payload,created))
        return {'revision':revision,'value':value,'created':created}
    def export(self):
        with sqlite3.connect(self.path) as c:
            data=c.execute('SELECT item,revision,payload,created FROM revisions ORDER BY n').fetchall()
        return [{'item':i,'revision':r,'value':json.loads(p),'created':t} for i,r,p,t in data]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--status',action='store_true');ap.add_argument('--port',type=int,default=7962)
    ap.add_argument('--qa',action='store_true');args=ap.parse_args()
    if args.status:print(json.dumps(status(),ensure_ascii=True));return
    token=secrets.token_urlsafe(32);origin=f'http://127.0.0.1:{args.port}'
    state_root=ROOT/('review/qa' if args.qa else 'manual_review')
    store=ReviewStore(state_root/'reviews.sqlite3')
    inputs={r['id']:r for r in read(ROOT/'data/development_inputs.json')['records']}
    def gallery():
        if args.qa:
            value=read(ROOT/'review/qa/gallery.json');assert value['fabricated_UI_fixture'] is True
            return value
        receipt=ROOT/'review/integrity_audit.json'
        if not receipt.exists() or read(receipt)['state']!='PASS':return None
        return read(ROOT/'results/gallery.json')
    def selected(query):
        value=gallery()
        if value is None:raise ValueError('结果尚未完成完整性核验。')
        record=next((r for r in value['records'] if r['id']==query['id']),None)
        if record is None:raise ValueError('未知图片。')
        stage=int(query['stage']);arm=query['arm'];prediction=record['predictions'].get(f'{stage}:{arm}')
        if prediction is None:raise ValueError('该阶段或组别不存在。')
        item=f'{stage}:{arm}:{record["id"]}'
        return record,prediction,item

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*values):pass
        def send(self,code,data,content='application/json; charset=utf-8'):
            if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
            self.send_response(code);self.send_header('Content-Type',content);self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(data)
        def do_GET(self):
            try:
                if self.headers.get('Host')!=f'127.0.0.1:{args.port}':return self.send(403,{'error':'Invalid host'})
                url=urlsplit(self.path);q={k:v[0] for k,v in parse_qs(url.query).items()}
                if url.path=='/api/bootstrap':
                    return self.send(200,{'status':status(),'token':token,'qa':args.qa,'review_ready':gallery() is not None,
                        'protocol':{'arms':read(ROOT/'protocol.json')['arms'],'stages':[0,1200],'correctness':'human_only'}})
                if url.path=='/api/status':return self.send(200,{'status':status(),'review_ready':gallery() is not None})
                if url.path=='/api/gallery':return self.send(200,gallery() or {'records':[],'pending':True})
                if url.path=='/api/review':
                    record,prediction,item=selected(q);return self.send(200,store.load(item))
                if url.path=='/api/export':
                    value={'experiment_root':str(ROOT),'qa':args.qa,'kind':'Human judgments, no derived accuracy scores',
                           'exported':utc(),'revisions':store.export()}
                    return self.send(200,value)
                if url.path=='/api/losses':
                    records=[{k:r[k] for k in ['arm','step','primary_loss','auxiliary_loss']} for r in journal() if r['event']=='update_complete']
                    dev=[r for r in journal() if r['event']=='development_loss_complete']
                    return self.send(200,{'training':records,'development':dev})
                if url.path.startswith('/image/'):
                    ident=url.path[len('/image/'):]
                    if ident not in inputs:return self.send(404,{'error':'Unknown image'})
                    file=ROOT/inputs[ident]['path'];return self.send(200,file.read_bytes(),mimetypes.guess_type(str(file))[0] or 'image/jpeg')
                downloads={'/download/report':ROOT/'results/实验记录.md','/download/coordinates':ROOT/'results/原图坐标.csv',
                           '/download/train-loss':ROOT/'results/训练损失.csv','/download/dev-loss':ROOT/'results/开发损失.csv'}
                if url.path in downloads:
                    file=downloads[url.path]
                    if not file.exists():return self.send(404,{'error':'尚未生成'})
                    return self.send(200,file.read_bytes(),'text/plain; charset=utf-8')
                files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
                if url.path not in files:return self.send(404,{'error':'Not found'})
                file=ROOT/'web'/files[url.path];return self.send(200,file.read_bytes(),mimetypes.guess_type(str(file))[0]+'; charset=utf-8')
            except (ValueError,KeyError) as error:self.send(400,{'error':str(error)})
            except BaseException as error:self.send(500,{'error':type(error).__name__})
        def do_POST(self):
            try:
                if (self.headers.get('Host')!=f'127.0.0.1:{args.port}' or self.headers.get('Origin')!=origin or
                    not secrets.compare_digest(self.headers.get('X-Review-Token',''),token)):
                    return self.send(403,{'error':'请从本机核查页面保存。'})
                if self.path!='/api/review':return self.send(404,{'error':'Not found'})
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=100000:return self.send(400,{'error':'Invalid request size'})
                body=json.loads(self.rfile.read(size).decode('utf-8'))
                record,prediction,item=selected(body)
                labels=body['labels'];note=body.get('note','')
                if not isinstance(labels,dict) or not isinstance(note,str) or len(note)>10000:raise ValueError('Invalid labels or note')
                for index,label in labels.items():
                    if index not in {str(i) for i in range(len(prediction['parsed']['boxes']))} or label not in ['correct','incorrect','uncertain']:
                        raise ValueError('Invalid prediction index or label')
                request_id=body['request_id']
                if not isinstance(request_id,str) or not 8<=len(request_id)<=100:raise ValueError('Invalid request id')
                expected=body['expected_revision']
                if type(expected)!=int or expected<0:raise ValueError('Invalid revision')
                value={'labels':labels,'note':note,'output_sha256':prediction['output_sha256'],
                       'image_sha256':record['sha256'],'stage':int(body['stage']),'arm':body['arm'],'id':record['id']}
                return self.send(200,store.save(item,expected,request_id,value))
            except Conflict as error:self.send(409,{'error':str(error)})
            except (ValueError,KeyError,TypeError) as error:self.send(400,{'error':str(error)})
            except BaseException as error:self.send(500,{'error':type(error).__name__})
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(json.dumps({'url':origin,'pid':os.getpid(),'qa':args.qa,'no_model_calls':True}),flush=True)
    server.serve_forever()


if __name__=='__main__':main()
