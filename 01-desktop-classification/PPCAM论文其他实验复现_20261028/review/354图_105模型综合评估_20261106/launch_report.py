from pathlib import Path
import json,subprocess,sys,socket,time,urllib.request
ROOT=Path(__file__).resolve().parent
def main():
    out=Path(json.loads((ROOT/'latest_run.json').read_text(encoding='utf-8'))['run']);assert (out/'index.html').exists()
    chosen=None
    for port in range(8081,8140):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health',timeout=.15) as r:v=json.load(r)
            if v.get('root')==str(out):chosen=port;break
        except Exception:pass
    if chosen is None:
        for port in range(8081,8140):
            with socket.socket() as s:
                try:s.bind(('127.0.0.1',port));chosen=port;break
                except OSError:continue
        assert chosen
        with (out/'server.stdout.log').open('ab') as stdout,(out/'server.stderr.log').open('ab') as stderr:
            process=subprocess.Popen([sys.executable,'-B',str(ROOT/'serve_report.py'),'--root',str(out),'--port',str(chosen)],cwd=ROOT,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        for i in range(40):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{chosen}/api/health',timeout=.3) as r:v=json.load(r)
                if v.get('root')==str(out):break
            except Exception:pass
            assert process.poll() is None,'Report server exited';time.sleep(.25)
        else:raise RuntimeError('Report server not ready')
    receipt=dict(status='READY',url=f'http://127.0.0.1:{chosen}/',root=str(out),read_only=True)
    (out/'viewer_launch_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
