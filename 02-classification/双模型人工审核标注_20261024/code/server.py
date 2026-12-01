from __future__ import annotations
import argparse, json, mimetypes, secrets, socket, sys, threading, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from store import Store, Conflict, ROOT, utc, write_json

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=7948)
    parser.add_argument("--storage")
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    store=Store(args.storage)
    token=secrets.token_urlsafe(32)
    origin="http://127.0.0.1:"+str(args.port)
    class Handler(BaseHTTPRequestHandler):
        server_version="AuroraReview/1.0"
        def log_message(self,fmt,*vals):
            sys.stderr.write(utc()+" "+(fmt%vals)+"\n");sys.stderr.flush()
        def headers_safe(self):
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","same-origin")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        def respond(self,data,status=200):
            b=json.dumps(data,ensure_ascii=False,allow_nan=False).encode("utf-8")
            self.send_response(status);self.headers_safe()
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(b)));self.end_headers();self.wfile.write(b)
        def file(self,p,download=False):
            p=Path(p)
            if not p.is_file(): raise KeyError("文件不存在")
            self.send_response(200);self.headers_safe()
            self.send_header("Content-Type",mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Content-Length",str(p.stat().st_size))
            if download:self.send_header("Content-Disposition",'attachment; filename="'+p.name+'"')
            self.end_headers()
            with p.open("rb") as f:
                for b in iter(lambda:f.read(1024*1024),b""):self.wfile.write(b)
        def route(self,post=False):
            host=self.headers.get("Host","")
            if host not in ("127.0.0.1:"+str(args.port),"localhost:"+str(args.port)):return self.respond({"error":"Host不允许"},403)
            u=urlparse(self.path); parts=[unquote(x) for x in u.path.strip("/").split("/") if x];q=parse_qs(u.query)
            if post:
                if self.headers.get("Origin") not in (None,origin,"http://localhost:"+str(args.port)):return self.respond({"error":"来源不允许"},403)
                if not secrets.compare_digest(self.headers.get("X-Review-Token",""),token):return self.respond({"error":"请刷新页面后重试"},403)
                n=int(self.headers.get("Content-Length","0"))
                if n<=0 or n>256000:raise ValueError("保存内容大小无效")
                if self.headers.get("Content-Type","").split(";")[0]!="application/json":raise ValueError("仅接受JSON")
                def bad_constant(v):raise ValueError("不接受非有限数值")
                payload=json.loads(self.rfile.read(n),parse_constant=bad_constant)
                if not isinstance(payload,dict):raise ValueError("请求格式无效")
                if len(parts)==3 and parts[:2]==["api","save"]:
                    a=store.save(parts[2],payload);return self.respond({"annotation":a,"counts":store.counts()})
                if parts==["api","export"]:return self.respond(store.start_export(),202)
                raise KeyError("接口不存在")
            if not parts:return self.file(ROOT/"web/index.html")
            if parts==["app.js"]:return self.file(ROOT/"web/app.js")
            if parts==["style.css"]:return self.file(ROOT/"web/style.css")
            if parts==["api","bootstrap"]:
                return self.respond({"project_id":store.config["project_id"],"total":len(store.records),"token":token,
                "test_mode":args.test,"storage":str(store.storage),"counts":store.counts(),"port":args.port})
            if parts==["api","list"]:
                return self.respond(store.list_images(q.get("filter",["all"])[0],q.get("search",[""])[0],int(q.get("page",["1"])[0]),int(q.get("limit",["60"])[0])))
            if len(parts)==3 and parts[:2]==["api","case"]:return self.respond(store.case(parts[2]))
            if len(parts)==2 and parts[0]=="original":return self.file(store.original(parts[1]))
            if len(parts)==5 and parts[:2]==["api","artifact"]:
                return self.file(store.artifact(parts[2],int(parts[3]),parts[4]),q.get("download",["0"])[0]=="1")
            if len(parts)>=3 and parts[:2]==["api","export"]:
                j=store.export_status(parts[2])
                if len(parts)==4 and parts[3]=="download":
                    if j["status"]!="complete":raise ValueError("导出尚未完成")
                    return self.file(j["zip_path"],True)
                if len(parts)==3:return self.respond(j)
            raise KeyError("页面不存在")
        def perform(self,post=False):
            try:self.route(post)
            except (BrokenPipeError,ConnectionResetError):pass
            except Conflict as e:self.respond({"error":str(e)},409)
            except (ValueError,TypeError,json.JSONDecodeError) as e:self.respond({"error":str(e)},400)
            except KeyError as e:self.respond({"error":str(e)},404)
            except Exception:
                traceback.print_exc();self.respond({"error":"服务处理失败，详细原因已保留在日志中"},500)
        def do_GET(self):self.perform()
        def do_POST(self):self.perform(True)
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    server.daemon_threads=True
    write_json(store.storage/"server_status.json",{"state":"running","port":args.port,"test_mode":args.test,"started_utc":utc(),"pid":__import__("os").getpid(),"optimizer_updates":0})
    print(json.dumps({"url":origin,"test_mode":args.test,"total":len(store.records)},ensure_ascii=True),flush=True)
    server.serve_forever()
if __name__=="__main__":main()
