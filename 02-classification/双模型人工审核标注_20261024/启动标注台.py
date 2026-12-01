from pathlib import Path
import json, subprocess, sys, time, urllib.request, webbrowser
ROOT=Path(__file__).resolve().parent
project=json.loads((ROOT/"project.json").read_text(encoding="utf-8-sig"))
url="http://127.0.0.1:"+str(project["port"])
def running():
 try:
  with urllib.request.urlopen(url+"/api/bootstrap",timeout=1) as f:
   value=json.load(f)
   return value.get("project_id")==project["project_id"] and not value.get("test_mode")
 except Exception:return False
if not running():
 logs=ROOT/"logs";logs.mkdir(exist_ok=True)
 subprocess.Popen([project["python"],"-B",str(ROOT/"code/server.py"),"--port",str(project["port"])],cwd=ROOT,stdin=subprocess.DEVNULL,
 stdout=(logs/"server_stdout.log").open("ab"),stderr=(logs/"server_stderr.log").open("ab"),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
 for _ in range(60):
  if running():break
  time.sleep(.25)
if running():webbrowser.open(url)
else:
 import ctypes
 ctypes.windll.user32.MessageBoxW(0,"标注服务未能启动。请查看本目录 logs 中的日志，或联系协助排查。","极光标注台",16)
