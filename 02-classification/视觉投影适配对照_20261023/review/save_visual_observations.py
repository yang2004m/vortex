from pathlib import Path
import json,hashlib,datetime,csv,collections
root=Path(__file__).resolve().parent.parent
observations=[
('0cb4e8652391e324','N20080111G052920：青框仍落在右下方亮斑，与橙框接近；左侧两处绿框均未被检出。新旧大模型都是TP0/FP1/FN2，专用检测器为TP2。四列均以440像素原图显示，绿GT、青新模型、橙原模型和紫专用模型及底部计数清晰可读。'),
('7948bf096055770d','N20080128G164750：青框仍沿下方细长亮弧向下延伸，框的高度明显大于下方绿GT；上方绿GT完全没有青框。新旧大模型均为TP0/FP1/FN2，专用模型仅匹配上方目标TP1/FN1。原图尺度一致，两个绿框和各模型颜色、编号、计数均可读。'),
('921e9af604d57f77','N20091125G050710：青框较橙框明显缩窄并偏向左侧交叉曲线，仍没有覆盖右侧小绿框，左下方绿框也未检出。新旧大模型和紫框均TP0/FP1/FN2，不能把位置变化说成检出成功。四列尺度一致，框和标题文字没有裁切。'),
('d0db3bbca1ca4a25','N20080304G034400：新模型仅留下左侧一个青框并匹配左GT；原模型原本还在右侧亮弧画了一个偏大偏左的橙框，该计分FP本轮消失。右侧绿GT仍未检出，因而新模型TP1/FP0/FN1，对比原TP1/FP1/FN1。专用模型两个紫框均匹配。此处改善来自少画一个未匹配框，不是恢复漏检。框、编号、底部计数与同尺度显示一致。'),
('db29edfc49954247','N20060303G040750：三个绿GT中，青框与橙框都只覆盖最左侧的亮结点；右侧两个目标仍没有新模型框。新旧大模型均TP1/FP0/FN2，专用模型检出左和中部TP2/FN1。三个GT以及全部输出框可分辨，底部计数正确，四列原图尺度一致。'),
('51271f1e2eabaebf','N20091126G065140：青框比橙框向左靠近绿GT，但仍偏右上、尺寸偏小，未达到固定IoU>0.5，故仍TP0/FP1/FN1。紫框更接近绿GT且为TP1。不能因视觉上更靠近就计作成功；同尺度、绿GT、三种模型框和计数均清晰。')]
items=[]
for ident,text in observations:
 path=root/('results/case_'+ident+'.png');items.append({'id':ident,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'actually_opened':True,'view':'color original1760x520, four440px columns','observation':text,'text_scale_boxes_conclusion_reviewed':True})
(root/'review/visual_observations.json').write_text(json.dumps({'scope':'six necessary preregistered color case views actually opened through image viewer; not a publication-quality gray/PDF font audit','viewer':'view_image original','cases':items,'independent_P2':False,'time':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False,indent=2),encoding='utf-8')
rows=json.loads((root/'results/scored_predictions.json').read_text(encoding='utf-8'))['records'];sets={a:{(r['id'],m['gt_index']) for r in rows if r['arm']==a for m in r['matches']} for a in ['uniform_sft60_reused','vision_merger_sft60']};old=sets['uniform_sft60_reused'];new=sets['vision_merger_sft60']
if old==new:
 with (root/'results/changed_targets.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerow(['category','id','filename','gt_index','fold'])
post=json.loads((root/'review/postprocess_binding.json').read_text(encoding='utf-8'))
for entry in post['files']:assert hashlib.sha256((root/entry['path']).read_bytes()).hexdigest()==entry['sha256']
print(json.dumps({'views_actually_reviewed':6,'newly_matched':len(new-old),'lost_matches':len(old-new),'prediction_counts':{a:dict(collections.Counter(len(r['predictions_original_xyxy']) for r in rows if r['arm']==a)) for a in ['uniform_sft60_reused','vision_merger_sft60']}},ensure_ascii=True))
