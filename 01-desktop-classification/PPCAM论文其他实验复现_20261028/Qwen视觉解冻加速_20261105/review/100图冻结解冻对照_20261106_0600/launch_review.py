from pathlib import Path
import sys,subprocess,os,json,datetime,time,urllib.request,socket,webbrowser,argparse
ROOT=Path(__file__).resolve().parent
def health(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=.4) as r:
            v=json.load(r)
        return v if v.get('root')==str(ROOT) else None
    except Exception:return None
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--no-browser',action='store_true');a=ap.parse_args()
    assert (ROOT/'scope_receipt.json').exists(),'Dataset preparation not complete'
    chosen=None;pid=None
    for port in range(8076,8100):
        if health(port):chosen=port;break
    if chosen is None:
        for port in range(8076,8100):
            with socket.socket() as s:
                try:s.bind(('127.0.0.1',port));chosen=port;break
                except OSError:pass
        assert chosen is not None,'No available local review port'
        logs=ROOT/'logs';logs.mkdir(exist_ok=True);stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        with (logs/(stamp+'.stdout.log')).open('xb') as out,(logs/(stamp+'.stderr.log')).open('xb') as err:
            flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
            p=subprocess.Popen([sys.executable,'-B',str(ROOT/'review_server.py'),'--port',str(chosen)],cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True,creationflags=flags)
        pid=p.pid
        for _ in range(40):
            if health(chosen):break
            if p.poll() is not None:raise RuntimeError('Review server exited; read local logs')
            time.sleep(.2)
        assert health(chosen),'Review server not ready'
    url=f'http://127.0.0.1:{chosen}/';receipt=dict(status='READY',url=url,pid=pid,root=str(ROOT),images=100,models=105,new_optimizer_updates=0,new_inference_forwards=0)
    (ROOT/'launch_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    if not a.no_browser:webbrowser.open(url)
    print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
