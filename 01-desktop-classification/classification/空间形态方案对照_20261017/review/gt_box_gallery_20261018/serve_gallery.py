"""Local-only read-only gallery preview; no model or experiment code loaded."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os

root=Path(__file__).resolve().parent
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root)))
info=dict(pid=os.getpid(),host='127.0.0.1',port=server.server_port,url=f'http://127.0.0.1:{server.server_port}/index.html',scope='Existing39-image45-GT-box visualization only; no inference/training')
(root/'preview_process.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(info['url'],flush=True)
server.serve_forever()
