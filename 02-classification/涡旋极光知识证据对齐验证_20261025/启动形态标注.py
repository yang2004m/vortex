from pathlib import Path
import json,subprocess,sys,urllib.request,time,webbrowser
R=Path(__file__).resolve().parent
url='http://127.0.0.1:7953/'
def ready():
 try:
  with urllib.request.urlopen(url+'api/bootstrap',timeout=2) as r:j=json.load(r)
  if j.get('project_id')!='aurora-evidence-20261025-v1' or j.get('test_mode'):raise RuntimeError('端口被其他程序使用，请联系检查；未启动重复服务')
  return True
 except urllib.error.URLError:return False
if not ready():
 out=(R/'logs/manual_server_stdout.log').open('ab');err=(R/'logs/manual_server_stderr.log').open('ab')
 subprocess.Popen([r'D:\CodexEnvs\classification\python.exe','-u','-B',str(R/'code/server.py'),'--port','7953'],cwd=R,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 for _ in range(40):
  if ready():break
  time.sleep(.25)
 else:raise RuntimeError('服务未就绪，请查看logs目录；未启动训练')
webbrowser.open(url)
