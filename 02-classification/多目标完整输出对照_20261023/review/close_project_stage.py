from pathlib import Path
import json,hashlib,shutil,datetime,collections
root=Path(__file__).resolve().parent.parent;ui=root/'review/human_annotation_workspace'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
old=read(root/'reproduction_manifest.json');assert all(sha(root/e['path'])==e['sha256'] for e in old['files']);shutil.copyfile(root/'reproduction_manifest.json',root/'review/reproduction_manifest_before_UI.json')
for e in read(root/'binding.json')['files']:assert sha(root/e['path'])==e['sha256'],e['path']
process=read(ui/'review/server_process.json');assert process['state']=='running' and process['host']=='127.0.0.1' and process['port']==7946
ann=read(ui/'data/annotations.json')['records'];assert len(ann)==48 and all(a['status']=='unreviewed' and not a['human_confirmation'] for a in ann)
source=Path('C:/Users/DeepLearningGroup/Desktop/classification/classification/形态到极光定位桥梁_20261018/data/annotations.json');assert sha(source)==read(root/'review/data_readiness/readiness_summary.json')['source_annotations_sha256']
now=datetime.datetime.now(datetime.timezone.utc).isoformat();launch={'state':'local_human_annotation_server_running','managed_session':91401,'url':'http://127.0.0.1:7946/','pid':process['pid'],'workspace':str(ui),'state_file':str(ui/'data/annotations.json'),'source_binding_sha256':sha(ui/'source_binding.json'),'completed_annotations_at_UI_verification':0,'no_model_predictions_prefilled':True,'only_human_can_complete':True,'verified_browser_navigation_first_second_first':True,'actual_browser_visual_observation':'Page clearly shows D-drive independent copy,0/48complete,48unreviewed,440x440original image,empty geometry and unchecked human confirmations. Next/previous worked. No annotation or definition acceptance clicked.','time':now};dump(root/'review/annotation_launch.json',launch)
interpretation='''# 本轮机制诊断与接续条件

主规则保持strict IoU>0.5。本轮为TP25/FP14/FN20、F1=59.52%；原均匀SFT为TP27/FP13/FN18、63.53%。新增1个匹配，同时失去3个匹配。多目标11个GT仅检出1个（recall9.09%，F1=12.50%），之前为2个。

新模型39张图均输出1框。N20080304G034400把两个既有目标区域合进一个横向框，两个单独GT都未过IoU门槛，这是明确的多目标合并失败。其他病例还有亮斑偏置、局部框错位，不能仅靠放宽IoU称为解决。

离线诊断在实际39张自主预测之后进行，没有优化、没有重新生成或选权重。在相同GT答案前缀下，新旧模型“继续”正确token平均NLL从2.12996变为4.86156（越低越好），停止token从0.11997变为0.12503。每模型仅6个自然继续事件、39个停止事件，样本很少；它不等同自主生成准确率。训练边界损失虽下降，留出日期的边界预测反而恶化，说明本轮配方未学到可迁移的完整输出能力；尚不能断言唯一根因或所有更好的损失都无效。

只比较了一个lambda0.25、60步配方，未自动追lambda/步数/种子。没有证据支持把新版本替换旧模型；原专用检测器seed26的74.42%仍是当前实用参考。两种模型预算和结构不同，这不是等算力架构优越性结论。

训练前拒绝的框区域移植不能计作“增强训练无效”：它根本没有训练。360个候选输入仅用于CPU元数据检查，实际读4图发现矩形亮度接缝后全支路拒绝。所有代码与图留存。

后续48图工作台： http://127.0.0.1:7946/ 。原24train/12dev/12test分区不改，所有图片初始unknown。人需要独立找全目标并确认无目标/不确定，不能根据模型框直接确认。该候选池本身来自历史train4380，并不等于新外部事件。新的独立事件泛化仍须另外的数据与专家定义支持。

本轮训练、生成、离线诊断、本地数值检查及6实际彩色病例复核已完成；无独立P2或出版级PDF字体声明。整个项目的数据/论文验收尚未完成，不能由程序虚构人工标签来填平。当前没有自动追加训练。
'''
(root/'review/机制结论与接续说明.md').write_text(interpretation,encoding='utf-8')
for filename in ['试验报告.md','项目阶段汇总.md']:
 path=root/filename;shutil.copyfile(path,root/('review/'+filename.replace('.md','_before_UI.md')));text=path.read_text(encoding='utf-8');text+='\n\n## 本轮机制判断与下一步入口\n\n本轮继续token的留出NLL从2.12996变为4.86156（越低越好），仅6个自然继续事件，不等于实际召回。辅助项没有改善泛化；不能据此断言唯一根因。新模型仍39图均一框，且出现把两个目标合成大框的失败。\n\n[D盘独立人工标注工作台](http://127.0.0.1:7946/)已实际打开核对，48张均未审核，原24/12/12分区保留，不显示模型预测。标注保存至本目录review/human_annotation_workspace/data/annotations.json；源图片、旧标注与模型只读。新的人工审核属于后续数据工作，不自动计入本轮训练，也不冒充专家/外部真值。\n\n详细机制说明见review/机制结论与接续说明.md。全部本轮本地模型审计已结束，整个研究项目仍缺新的完整标注与独立事件验证。\n';path.write_text(text,encoding='utf-8')
accept=read(root/'review/local_acceptance.json');accept.update(report_sha256=sha(root/'试验报告.md'),project_summary_sha256=sha(root/'项目阶段汇总.md'),human_annotation_ui=launch,remaining_project_work='human complete spatial annotations and independent-event validation; no automatic further training');dump(root/'review/local_acceptance.json',accept);dump(root/'review/work_status.json',accept)
m=read(root/'review/milestones.json');m['events'].append({'event':'negative_result_and_actual_UI_ready_user_notified','time':now,'f1':25*2/84,'fn':20,'candidate_human_complete':0,'url':launch['url']});dump(root/'review/milestones.json',m)
dump(root/'review/final_extension_binding.json',{'extension_source_sha256':sha(Path(__file__)),'ui_source_binding_sha256':sha(ui/'source_binding.json'),'mechanism_note_sha256':sha(root/'review/机制结论与接续说明.md'),'report_sha256':sha(root/'试验报告.md'),'training_binding_unchanged':sha(root/'binding.json'),'time':now})
files=[];mutable=[]
for folder in ['code','data','review','results','logs']:
 for f in sorted((root/folder).rglob('*')):
  if not f.is_file() or '__pycache__' in f.parts or '.writing' in f.name or f.suffix=='.pyc':continue
  rel=f.relative_to(root).as_posix()
  if rel.startswith('review/human_annotation_workspace/review/') or rel=='review/human_annotation_workspace/data/annotations.json' or rel.startswith('logs/annotation_server_'):
   mutable.append({'path':rel,'scope':'live human annotation/server state, excluded from immutable experiment hashes','sha256_at_verification_only':sha(f)});continue
  files.append({'path':rel,'bytes':f.stat().st_size,'sha256':sha(f)})
for f in [root/'binding.json',root/'protocol.json',root/'launch.json',root/'实验说明.md',root/'试验报告.md',root/'项目阶段汇总.md']:files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
old.update(files=files,mutable_human_workflow_files=mutable,final_closed_utc=now,new_tree_bytes=sum(f.stat().st_size for f in root.rglob('*') if f.is_file()),annotation_server_running_not_GPU=True);dump(root/'reproduction_manifest.json',old)
for e in files:assert sha(root/e['path'])==e['sha256'],e['path']
print(json.dumps({'immutable_manifest_verified':len(files),'mutable_human_workflow_exclusions':len(mutable),'training_bound_files':208,'model_training_finished':True,'annotation_server_session':91401,'annotation_server_pid':process['pid'],'actual_human_annotations_completed':0,'entire_project_complete':False,'manifest_sha256':sha(root/'reproduction_manifest.json')},ensure_ascii=True))
