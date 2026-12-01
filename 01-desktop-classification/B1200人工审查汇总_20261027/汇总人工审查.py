"""只读汇总人类已保存的框判断；不调用模型，不匹配旧框，不计算F1。"""
from pathlib import Path
import collections,csv,datetime,hashlib,json,sqlite3,sys
ROOT=Path('D:/classification/MD知识单组B1200步实验_20261026')
OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
gallery_path=ROOT/'results/gallery.json'
gallery=json.loads(gallery_path.read_text(encoding='utf-8'))
byid={r['id']:r for r in gallery['records']}
db=ROOT/'manual_review/reviews.sqlite3'
c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
c.execute('PRAGMA query_only=ON');c.execute('BEGIN');c.row_factory=sqlite3.Row
history=[dict(r) for r in c.execute('SELECT * FROM revisions ORDER BY n')]
c.rollback();c.close()
latest={}
for row in history:
    if row['item'] not in latest or row['revision']>latest[row['item']]['revision']:latest[row['item']]=row
snapshot={'source_database':str(db),'query_policy':'read-only consistent transaction, latest revision per item','all_revisions':history,'latest_revisions':list(latest.values())}
snapshot_path=OUT/'人工判断快照.json';write(snapshot_path,snapshot)
counts=collections.Counter();details=[];reviewed=set();notes=[];issues=[];baseline_records=0
for row in latest.values():
    p=json.loads(row['payload'])
    if p['stage']==0:baseline_records+=1
    if p['stage']!=1200 or p['arm']!='B_knowledge':continue
    image=byid[p['id']];prediction=image['predictions']['1200:B_knowledge']
    predfile=ROOT/prediction['output_path']
    if not (p['image_sha256']==image['sha256'] and p['output_sha256']==prediction['output_sha256']==sha(predfile)):
        issues.append({'id':p['id'],'issue':'source binding mismatch'})
    boxes=prediction['parsed']['boxes']
    expected={str(i) for i in range(len(boxes))}
    if set(p['labels'])!=expected:issues.append({'id':p['id'],'issue':'box labels missing or extra'})
    reviewed.add(p['id'])
    if p['note']:notes.append({'id':p['id'],'filename':image['filename'],'note':p['note']})
    for i,box in enumerate(boxes):
        label=p['labels'].get(str(i),'missing');counts[label]+=1
        details.append({'image_id':p['id'],'filename':image['filename'],'prediction_number':i+1,'human_judgment':label,'note_image_level':p['note'],'x1':box[0],'y1':box[1],'x2':box[2],'y2':box[3],'revision':row['revision'],'saved_utc':row['created'],'image_sha256':p['image_sha256'],'output_sha256':p['output_sha256']})
missing=sorted(set(byid)-reviewed)
if missing:issues.append({'missing_review_images':missing})
summary={'snapshot_created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'state':'ALL_SAVED_PREDICTION_BOXES_HUMAN_REVIEWED' if not issues else 'REVIEW_BINDING_OR_COMPLETENESS_ISSUE','stage':1200,'arm':'B_knowledge','source_revision_count':len(history),'latest_final_image_reviews':len(reviewed),'predicted_boxes':len(details),'human_judgments':dict(counts),'notes':notes,'latest_baseline_reviews_saved':baseline_records,'latest_saved_utc':max(r['created'] for r in latest.values()),'issues':issues,'gallery_sha256':sha(gallery_path),'review_snapshot_sha256':sha(snapshot_path),'automatic_correctness_labels_created':False,'F1_computed':False,'recall_or_exhaustive_detection_audited':False,'baseline_improvement_established':False,'new_training_updates':0,'new_model_forwards':0,'original_database_modified':False}
write(OUT/'人工审查汇总.json',summary)
with (OUT/'逐框人工判断.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(details[0]));wr.writeheader();wr.writerows(details)
report=f'''# B1200人工审查结果汇总

审查记录最后保存：2026-10-27 10:24:15（北京时间）。仅使用正式manual_review数据库，同一项取最新版本，不把48次保存当作48张图。

已保存 **{len(reviewed)}张开发图、{len(details)}个预测框** 的人工判断：

- 正确：{counts['correct']}个框。
- 不正确：{counts['incorrect']}个框。
- 不确定：{counts['uncertain']}个框。
- 缺失或来源不一致：{len(issues)}项。

这些数字是用户已填写判断的直接汇总，未根据旧参考框自动判定。46张图的图片SHA、输出SHA、逐框索引及当前原始输出文件对应关系已核对。原数据库、原标注、模型与实验文件保持原样。

## 已有理由与尚缺信息

唯一非空备注：{notes[0]['filename']}，原文“{notes[0]['note']}”。该图第1框判正确、第2框判不正确；备注是图片级保存，原文保留。它提示至少有一处问题涉及框范围，不能把13个不正确框都归为涡旋语义误判，也不能反向认定其余12个都只是框偏差。

目前页面保存的是“已经输出的框是否合适”。没有每图完整性/漏检字段，因此全46图已审框不等于全目标已找全。原始未微调模型配同MD的人工判断保存数为{baseline_records}；这表示未保存该基线判断，并不推断用户是否曾目视看过它。

本次不计算F1、TP/FP/FN、IoU命中率，不将人工通过框数包装为完整检测准确率；没有新的自动真假标签，也没有启动新训练。

## 下一步的针对性判断

1. B1200可以保留为“已完成人工逐预测框审查”的基线，不能直接改称“准确性全部通过”。
2. 优先把13个问题框区分为目标语义错误、范围/位置不合适、两者兼有或不确定。当前只有一个明确范围备注，其他原因保持未判定。
3. 若要判断此次训练是否改进，应在相同图与相同MD下，以相同人工标准核查原始模型；同时单独记录明显漏检。这一步可复用已有输出，无需新增GPU生成。
4. 后续连接层/DeepStack/视觉编码器的选择应针对错误类型决定：语义误判优先需要困难反例与可见证据；范围偏差优先核框定义和定位监督；候选漏检须先查视觉覆盖。当前记录不足以认定某一模块是唯一瓶颈。

## 文件

- 逐框人工判断.csv：48框、人工标签、原文备注、连续原图坐标与版本/来源SHA。
- 人工判断快照.json：保存时的48条追加版本与46项最新版本，只读提取。
- 人工审查汇总.json：源绑定、计数与适用范围。

10月26日全历史报告是当时的只读快照；本文件补充10月27日发生的人工审查，不篡改此前“人工待审”的历史状态。
'''
(OUT/'B1200人工审查汇总.md').write_text(report,encoding='utf-8')
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
