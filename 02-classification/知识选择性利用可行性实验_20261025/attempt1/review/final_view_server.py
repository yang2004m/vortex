"""Read-only review extension; frozen original viewer and training sources stay intact."""
import http.server
import importlib.util
import pathlib
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("frozen_viewer", ROOT/"code/view_server.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class Handler(original.Handler):
    def do_GET(self):
        rel = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if rel in ("/", "/review/index.html"):
            body = (ROOT/"review/index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif rel == "/original":
            self.path = "/"
            super().do_GET()
        else:
            super().do_GET()


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 7956), Handler).serve_forever()
