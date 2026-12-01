"""Open the local morphology atlas through a loopback-only HTTP preview."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from urllib.parse import urlparse
import webbrowser

ROOT=Path(__file__).resolve().parent
ATLAS=ROOT/'auroral_knowledge_base'/'manual_shape_kb'
PREFIX='/auroral_knowledge_base/manual_shape_kb/'
HEALTH='/__vortex_atlas_health__'
APP='manual-vortex-morphology-preview'


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?',1)[0]==HEALTH:
            body=json.dumps({'app':APP,'root':str(ROOT)},ensure_ascii=False).encode('utf8')
            self.send_response(200)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path=='/':
            self.send_response(302)
            self.send_header('Location',PREFIX+'index.html#M00035')
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        super().end_headers()


def is_our_server(port):
    try:
        with urlopen(f'http://127.0.0.1:{port}{HEALTH}',timeout=.6) as response:
            data=json.load(response)
        return data.get('app')==APP and data.get('root')==str(ROOT)
    except (OSError,URLError,ValueError):
        return False


def ensure_server():
    for name in ('index.html','data.js','taxonomy.html'):
        if not (ATLAS/name).is_file():
            raise FileNotFoundError(ATLAS/name)
    ports=list(range(8765,8776))
    saved=ATLAS/'preview_url.txt'
    if saved.is_file():
        try:
            port=urlparse(saved.read_text(encoding='utf8').strip()).port
            if port in ports:
                ports.remove(port)
                ports.insert(0,port)
        except ValueError:
            pass
    for port in ports:
        if is_our_server(port):return port
    for port in ports:
        try:
            with socket.socket() as probe:probe.bind(('127.0.0.1',port))
        except OSError:
            continue
        options={}
        if sys.platform=='win32':
            options['creationflags']=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP
        with (ATLAS/'preview_server.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--serve','--port',str(port)],
                cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=log,stderr=log,**options)
        for _ in range(40):
            if is_our_server(port):return port
            if process.poll() is not None:break
            time.sleep(.15)
    raise RuntimeError('Could not start the local preview. See '+str(ATLAS/'preview_server.log'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--case-id',default='M00035')
    args=parser.parse_args()
    if args.serve:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,directory=str(ROOT)))
        server.daemon_threads=True
        server.serve_forever()
        return
    if not (len(args.case_id)==6 and args.case_id[0]=='M' and args.case_id[1:].isdigit()):
        parser.error('--case-id must look like M00035')
    port=ensure_server()
    url=f'http://127.0.0.1:{port}{PREFIX}index.html#{args.case_id}'
    (ATLAS/'preview_url.txt').write_text(url+'\n',encoding='utf8')
    print(url,flush=True)
    if not args.no_open:webbrowser.open(url,new=2)


if __name__=='__main__':
    main()
