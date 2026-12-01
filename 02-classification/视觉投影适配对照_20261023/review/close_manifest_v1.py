from pathlib import Path
import json,hashlib,datetime,shutil
root=Path(__file__).resolve().parent.parent

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
old=read(root/'reproduction_manifest.json');mismatch=[e['path'] for e in old['files'] if sha(root/e['path'])!=e['sha256']];assert mismatch==['logs/finalize_stdout.log'],mismatch
shutil.copyfile(root/'reproduction_manifest.json',root/'review/reproduction_manifest_before_log_close.json')
report=root/'试验报告.md';shutil.copyfile(report,root/'review/report_after_visual_before_interpretation.md')
text=report.read_text(encoding='utf-8')
text+='''
## 实质能力判断

本轮主F1仅从63.53%升到64.29%（+0.76个百分点）。TP仍27、FN仍18，计分FP从13降至12。逐目标是新增1个匹配、同时失去另1个匹配；不能把新增成功例单独拿出来当净改善。

多目标子集仍只匹配11个提供目标中的2个，漏9个，recall18.18%没有提升。原大模型在38张图输出1框、1张图输出2框；本轮39张图全部输出1框。N20080304G034400的第二个偏移框消失，减少了一个计分FP，但其右侧真实提供目标仍未被检出。因此本轮没有解决多目标完整检出，不足以宣称明显能力提升。

补充IoU>0.3下本轮F1为78.57%，IoU>0.7下为26.19%；这只能描述粗细定位差异，不能替代主规则64.29%或宣布达到70%目标。当前同一seed26的旧专用448检测器仍为74.42%，比本轮大模型更好。三seed均值74.81%单独保留，不混作同条件单seed结果。

两个有界改进试验均已结束。没有证据支持继续只靠加权或这两处投影LoRA就能修复漏检；现阶段应保留较好的专用模型与全部负结果，后续若研究多目标集合输出及更充分的真实/合成监督，需要另行形成可检验的有界方案。本轮没有启动第三次训练，也没有生成训练集大图库。
'''
report.write_text(text,encoding='utf-8')
now=datetime.datetime.now(datetime.timezone.utc).isoformat();accept=read(root/'review/local_acceptance.json');accept['report_sha256']=sha(report);accept['practical_assessment']='only one fewer unmatched prediction; same27TP/18FN; multi-target recall unchanged2of11; no substantial capability improvement';accept['predicted_boxes_count_this_trial']={'1':39};accept['finished_utc']=now
dump(root/'review/local_acceptance.json',accept);dump(root/'review/work_status.json',accept)
milestone=read(root/'review/milestones.json');milestone['events'].append({'event':'final_results_and_limitations_communicated_no_third_trial','time':now,'visual_f1':27*2/84,'fp':12,'fn':18,'multi_target_tp':2,'multi_target_gt':11});dump(root/'review/milestones.json',milestone)
fix={'reason':'Finalizer printed stdout after its in-process manifest snapshot. Rehash after stdout closed; no numeric result or frozen training source changed. Interpretation added from existing checked counts and actual six views.','old_manifest_mismatch':mismatch,'prior_manifest_preserved':'review/reproduction_manifest_before_log_close.json','extension_source_sha256':sha(Path(__file__)),'report_sha256':sha(report),'time':now};dump(root/'review/final_export_closure.json',fix)
for e in read(root/'binding.json')['files']:assert sha(root/e['path'])==e['sha256'],e['path']
files=[]
for folder in ['code','data','review','results','logs']:
 for f in sorted((root/folder).rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts and '.writing' not in f.name and f.suffix!='.pyc':files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
for f in [root/'binding.json',root/'protocol.json',root/'launch.json',root/'实验说明.md',report]:files.append({'path':f.relative_to(root).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)})
old['files']=files;old['final_export_closure']=fix;old['final_closed_utc']=now;old['final_acceptance_sha256']=sha(root/'review/local_acceptance.json');old['new_tree_bytes']=sum(f.stat().st_size for f in root.rglob('*') if f.is_file());dump(root/'reproduction_manifest.json',old)
for e in read(root/'reproduction_manifest.json')['files']:assert sha(root/e['path'])==e['sha256'],e['path']
print(json.dumps({'final_manifest_entries_all_match':len(files),'bound196_files_unchanged':True,'visual_actual_views':6,'strict_F1':accept['decision']['visual']['f1'],'report_sha256':sha(report),'manifest_sha256':sha(root/'reproduction_manifest.json'),'no_automatic_training_left':True},ensure_ascii=True))
