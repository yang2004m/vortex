"""Read-only loopback gallery server; no GPU imports, no annotation writes."""
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import argparse
import os
import json
from datetime import datetime,timezone

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',required=True)
    args=ap.parse_args()
    root=Path(args.preview).resolve()
    assert (root/'completion_receipt.json').exists()
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root)))
    port=server.server_address[1]
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'host':'127.0.0.1',
        'port':port,'url':f'http://127.0.0.1:{port}/'+__import__('urllib.parse',fromlist=['quote']).quote('真实极光20张核查.html'),
        'root':str(root),'read_only':True,'new_optimization':0,'new_model_forward':0}
    (root/'server_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    try: server.serve_forever()
    finally: server.server_close()

if __name__=='__main__':main()
