"""Read-only Event comparison. Native image coordinates, no automatic annotation."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import argparse,functools,io,json,mimetypes,os,socket,subprocess,sys,time,urllib.parse,urllib.request,webbrowser
import numpy as np
from PIL import Image
from prepare import ROOT,read,write,sha

def build(out,rows,models,test):
    write(out/'review_data.json',dict(images=rows,models=models,test=test,images_count=len(rows),models_count=len(models),dataset='Event',labels='unknown'))
    (out/'index.html').write_text((ROOT/'viewer.html').read_text(encoding='utf-8'),encoding='utf-8')
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv
        w=csv.writer(f);w.writerow(['job','image','image_sha256','classifier_trained','classification_logit','positive_probability','predicted_label','objectness_score','x1','y1','x2','y2','native_width','native_height'])
        for m in models:
            for r in read(out/'results'/m['job']/'predictions.json'):
                p=r['predictions'];w.writerow([m['job'],r['key'],r['image_sha256'],m['classifier_trained'],r['classification_logit'],r['positive_probability'],r['predicted_label'],p[0]['score'] if p else '',*(p[0]['xyxy'] if p else ['']*4),r['width'],r['height']])
    write(out/'review_receipt.json',dict(status='PASS',review_data_sha256=sha(out/'review_data.json'),csv_sha256=sha(out/'predictions.csv'),images=len(rows),models=len(models),test=test))

class Store:
    def __init__(self,out):
        self.root=Path(out);self.data=read(self.root/'review_data.json');self.jobs={m['job']:m for m in self.data['models']};self.images=self.data['images']
        assert sha(self.root/'review_data.json')==read(self.root/'review_receipt.json')['review_data_sha256']
    @functools.lru_cache(maxsize=105)
    def predictions(self,job):
        assert job in self.jobs
        folder=self.root/'results'/job;assert sha(folder/'predictions.json')==read(folder/'inference_receipt.json')['predictions_sha256']
        return read(folder/'predictions.json')
    @functools.lru_cache(maxsize=4)
    def raw(self,job):
        assert job in self.jobs
        folder=self.root/'results'/job;assert sha(folder/'raw_maps.npz')==read(folder/'inference_receipt.json')['raw_maps_sha256']
        with np.load(folder/'raw_maps.npz',allow_pickle=False) as v:return {k:v[k] for k in ['objectness','P']}
    @functools.lru_cache(maxsize=256)
    def heat(self,job,ix,kind):
        grid=self.raw(job)[kind][ix];assert grid.shape==(14,14)
        yy,xx=np.mgrid[:14,:14];grid=grid*((xx-6.5)**2+(yy-6.5)**2<6.9**2)
        t=np.asarray(Image.fromarray(grid.astype(np.float32)).resize((512,512),Image.Resampling.BILINEAR))
        # Fixed sequential palette; display-only, full float32 arrays retained separately.
        anchors=np.array([[.05,.02,.25],[.1,.35,.75],[.1,.75,.7],[.95,.9,.2],[.8,.1,.05]])
        rgb=np.stack([np.interp(np.clip(t,0,1),np.linspace(0,1,5),anchors[:,k]) for k in range(3)],-1)*255
        with Image.open(self.images[ix]['snapshot']) as im:original=np.asarray(im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC))
        image=Image.fromarray(np.uint8(np.clip(.55*original+.45*rgb,0,255)));b=io.BytesIO();image.save(b,format='JPEG',quality=92);return b.getvalue()

def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,v,kind='application/json; charset=utf-8',status=200):
            data=v if isinstance(v,bytes) else json.dumps(v,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-cache');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            try:
                u=urllib.parse.urlsplit(self.path);q=urllib.parse.parse_qs(u.query)
                if u.path in ['/','/index.html']:return self.send((store.root/'index.html').read_bytes(),'text/html; charset=utf-8')
                if u.path=='/api/health':return self.send(dict(root=str(store.root),images=len(store.images),models=len(store.jobs)))
                if u.path=='/api/data':return self.send(store.data)
                if u.path=='/api/predictions':
                    ix=int(q['i'][0]);assert 0<=ix<len(store.images)
                    return self.send({job:store.predictions(job)[ix] for job in store.jobs})
                if u.path=='/image':
                    ix=int(q['i'][0]);assert 0<=ix<len(store.images);r=store.images[ix];p=Path(r['snapshot']);assert sha(p)==r['sha256']
                    return self.send(p.read_bytes(),mimetypes.guess_type(p.name)[0] or 'image/png')
                if u.path=='/heat':
                    ix=int(q['i'][0]);assert 0<=ix<len(store.images);job=q['job'][0];kind=q['kind'][0];assert kind in ['objectness','P']
                    return self.send(store.heat(job,ix,kind),'image/jpeg')
                if u.path=='/predictions.csv':return self.send((store.root/'predictions.csv').read_bytes(),'text/csv; charset=utf-8')
                self.send(dict(error='Not found'),status=404)
            except (AssertionError,KeyError,ValueError,IndexError,FileNotFoundError):self.send(dict(error='Invalid request'),status=400)
    return Handler

def launch(out,no_browser=False):
    out=Path(out);chosen=None
    for port in range(8078,8120):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=.15) as r:v=json.load(r)
            if v.get('root')==str(out):chosen=port;break
        except Exception:pass
    if chosen is None:
        for port in range(8078,8120):
            with socket.socket() as s:
                try:s.bind(('127.0.0.1',port));chosen=port;break
                except OSError:pass
        assert chosen is not None
        with (out/'server.stdout.log').open('ab') as a,(out/'server.stderr.log').open('ab') as b:
            p=subprocess.Popen([sys.executable,'-B',str(ROOT/'review_server.py'),'--serve',str(out),'--port',str(chosen)],cwd=str(ROOT),stdout=a,stderr=b,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        for _ in range(60):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{chosen}/api/health',timeout=.3) as r:v=json.load(r)
                if v.get('root')==str(out):break
            except Exception:pass
            assert p.poll() is None,'Viewer server exited. Read server.stderr.log.';time.sleep(.25)
        else:raise RuntimeError('Viewer did not become ready')
    url=f'http://127.0.0.1:{chosen}/';write(out/'viewer_launch_receipt.json',dict(url=url,root=str(out)))
    if not no_browser:webbrowser.open(url)
    print('VIEWER: '+url,flush=True)
    return url

def main():
    p=argparse.ArgumentParser();p.add_argument('--serve');p.add_argument('--port',type=int);p.add_argument('--open',action='store_true');p.add_argument('--test',action='store_true');p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    if a.serve:ThreadingHTTPServer(('127.0.0.1',a.port),handler(Store(a.serve))).serve_forever()
    else:
        r=read(ROOT/('test_acceptance.json' if a.test else 'latest_full_run.json'));launch(r['run'],a.no_browser)
if __name__=='__main__':main()
