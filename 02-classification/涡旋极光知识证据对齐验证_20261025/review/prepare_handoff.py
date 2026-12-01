from pathlib import Path
import json
R=Path(r'D:\classification\涡旋极光知识证据对齐验证_20261025')
p=R/'web/app.js';t=p.read_text(encoding='utf-8').replace("appliedPending=false;","appliedPending=false,latestCounts={saved_images:0};")
t=t.replace("function counts(c){$('progress')","function counts(c){latestCounts=c;$('progress')")
t=t.replace("$('export').disabled=c.saved_images===0}","$('export').disabled=c.saved_images===0||busy}")
t=t.replace("$('export').disabled=annotation?.status!=='confirmed'&&listing.every(x=>x.status!=='confirmed')","$('export').disabled=latestCounts.saved_images===0")
p.write_text(t,encoding='utf-8')
p=R/'review/serve.py';t=p.read_text(encoding='utf-8').replace("('qa','production')","('qa','qa_final','production')").replace("port=7954 if role=='qa' else 7953","is_qa=role.startswith('qa');port=7954 if is_qa else 7953").replace("if role=='qa':args+=['--storage',str(R/'review/browser_qa_state'),'--test']","if is_qa:args+=['--storage',str(R/'review'/('browser_'+role+'_state')),'--test']");p.write_text(t,encoding='utf-8')
launcher='''from pathlib import Path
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
 subprocess.Popen([r'D:\\CodexEnvs\\classification\\python.exe','-u','-B',str(R/'code/server.py'),'--port','7953'],cwd=R,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 for _ in range(40):
  if ready():break
  time.sleep(.25)
 else:raise RuntimeError('服务未就绪，请查看logs目录；未启动训练')
webbrowser.open(url)
'''
(R/'启动形态标注.py').write_text(launcher,encoding='utf-8')
command='"D:\\CodexEnvs\\classification\\python.exe" "'+str(R/'启动形态标注.py')+'"'
vbs='Set w = CreateObject("WScript.Shell")\nw.Run "'+command.replace('"','""')+'", 0, False\n'
(R/'打开形态标注.vbs').write_text(vbs,encoding='utf-16')
guide='''# 形态证据标注：先读知识，再标第一批

打开 http://127.0.0.1:7953/ 。若电脑重启或页面无法访问，双击本目录“打开形态标注.vbs”。

请先阅读页面顶部“拟输入模型的知识 · 草案v1”，可展开查看完整英文、中文解释与文献来源。你也可以先读本目录“拟输入模型的知识与标注对照_v1.md”。这是待你理解和审阅的草案，尚未开始训练。

优先批次共34张，全部来自此前的训练侧：18张单目标、6张多目标、10张无目标。先做完这批即可开始检查标注规则是否一致；不要求你先完成全部321张。

1. 看完整张图，保留正确的已有人工框。框不合适可拖动框或角点；漏掉的目标用“画涡旋目标框”补上。多个真实目标分别框，不强制只留一个。
2. 对每个框分别标三项：轮廓转向或卷曲、与邻近极光弧相连、形态范围可连贯追踪。每个框都要明确点选，选项不会自动代填。
3. “可见”指有实际证据；“未见”指图像足够清楚但该特征没有出现；“无法判断”用于弱光、遮挡、边界不足等情况。无法判断不是负标签。不要因为某区域是目标，就把三项都选为可见。
4. 框出局部目标的范围，不是整条长弧。不必为三条文字各画一个框；同一个目标框可以带三个属性。连接关系可以参考框外上下文，不要为了包含连接而无限扩大目标框。
5. 如果看到普通弧、孤立亮点或其他像目标但你判断并非涡旋的结构，可用“画易混淆区域”画橙框，再标同样三项。不为凑数量而硬画；没有可疑区域就不画。
6. 无目标图同样检查全图。确认无涡旋时可直接保存零个目标框；橙色易混淆框不会被当作目标。看不准整张图是否有涡旋时，用“暂时跳过”，可加备注，不强迫二选一。
7. 勾选“我已检查全图，并按当前知识说明与规则确认…”，点“保存并下一张”。修改框后需重新确认该区域的属性。随时可“暂时跳过”或稍后回来继续。
8. 标好后点“导出已确认数据”，再点“下载标注包”。包含原图、JSON、原图连续坐标CSV、形态标签、无目标图记录以及知识版本。保存本身已落在本机，不导出也不会丢失；导出是一个固定快照。

开发样本46张保留独立标识，不会因为在这个页面补了属性就成为训练数据。原321张标注、1200步结果和4800取消记录不被改写。测试操作使用独立目录，正式人工标注不会混入程序生成的选项。

这三项是对图像可见证据的记录维度，不是判定涡旋必须全部满足的物理定律。单张图不标真实旋转、速度、电流方向或涡度。

程序完成后保持实验暂停。你休息、理解并确认知识、标注完后，再告诉我“标好了”，我们再继续实验；程序不会因为保存或导出而自动训练。
'''
(R/'使用说明.md').write_text(guide,encoding='utf-8')
(R/'review/work_status.json').write_text(json.dumps({'state':'annotation_program_final_QA_training_paused_by_user','waiting_for':'human knowledge review and evidence annotations','old4800_restart':False,'new_training_started':False,'new_generations':0,'automatic_training_trigger':False,'automatic_followup':'PAUSED','annotation_url':'http://127.0.0.1:7953/','knowledge_version':'draft_v1'},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'guide_ready':True,'launcher_ready':True,'knowledge_preview_ready':True,'training':'paused'}))