from pathlib import Path
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote


ROOT = Path(r"C:\Users\DeepLearningGroup\Desktop\classification").resolve()
APP = Path(__file__).resolve().parent
ANNOTATIONS = APP / "annotations"
STATE = ANNOTATIONS / "state.json"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, content_type: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(self.path.split("?", 1)[0])
        if path in {"/", "/index.html"}:
            body = (APP / "index.html").read_bytes()
            return self._send(200, body, "text/html; charset=utf-8")
        if path == "/annotations/prelabels.json":
            body = (ANNOTATIONS / "prelabels.json").read_bytes()
            return self._send(200, body)
        if path == "/annotations/state.json":
            body = STATE.read_bytes() if STATE.exists() else b"{}"
            return self._send(200, body)
        target = (ROOT / path.lstrip("/")).resolve()
        if not str(target).startswith(str(ROOT)) or not target.is_file():
            return self._send(404, b'{"error":"not found"}')
        if target.suffix == ".jpg":
            return self._send(200, target.read_bytes(), "image/jpeg")
        if target.suffix == ".png":
            return self._send(200, target.read_bytes(), "image/png")
        if target.suffix in {".js", ".css"}:
            content_type = "text/javascript" if target.suffix == ".js" else "text/css"
            return self._send(200, target.read_bytes(), content_type + "; charset=utf-8")
        return self._send(200, target.read_bytes(), "text/plain; charset=utf-8")

    def do_POST(self):
        path = unquote(self.path.split("?", 1)[0])
        if path != "/annotations/save":
            return self._send(404, b'{"error":"not found"}')
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        ANNOTATIONS.mkdir(parents=True, exist_ok=True)
        STATE.write_bytes(data)
        return self._send(200, b'{"ok":true}')


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("http://127.0.0.1:8765/", flush=True)
    server.serve_forever()
