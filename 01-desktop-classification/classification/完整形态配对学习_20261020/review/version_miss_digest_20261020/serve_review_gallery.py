"""Loopback-only GET/HEAD review of finalized local visualization artifacts."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json,os
root=Path(__file__).resolve().parent
handler=partial(SimpleHTTPRequestHandler,directory=str(root))
with ThreadingHTTPServer(('127.0.0.1',7942),handler) as server:
 print(json.dumps({'pid':os.getpid(),'host':'127.0.0.1','port':7942,'directory':str(root),'read_only_http':True}),flush=True)
 server.serve_forever()
