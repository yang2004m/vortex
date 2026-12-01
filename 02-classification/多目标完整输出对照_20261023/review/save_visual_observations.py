from pathlib import Path
import json,hashlib,datetime
root=Path(__file__).resolve().parent.parent
observations=[
('0cb4e8652391e324','N20080111G052920：新模型青框仍落在右下方亮斑，左侧两个绿GT没有检出；新旧大模型均TP0/FP1/FN2，专用模型TP2。四列原图均440像素，GT与模型颜色、编号及底部计数清晰可读，没有裁切。'),
('7948bf096055770d','N20080128G164750：青框沿下方细长亮弧向下延伸，覆盖范围显著高于下方GT，上方GT未画出；新旧大模型均TP0/FP1/FN2，专用模型匹配上方目标TP1。图中尺度一致，两个GT、框编号与计数均可读。'),
('921e9af604d57f77','N20091125G050710：青框比橙框窄且偏向交叉曲线，右侧小GT与左下方GT仍均未匹配；新旧及紫框均TP0/FP1/FN2。不能将收窄框当作成功检出。四列尺度、完整边框及文字均一致可读。'),
('d0db3bbca1ca4a25','N20080304G034400：原模型有两个橙框，左侧框匹配GT；新模型改成一个横向大青框，跨过左侧涡旋和右侧弧结点，把两个既有目标区域合进一个框，每个GT的IoU都未过0.5。因此从原TP1/FP1/FN1变为TP0/FP1/FN2。专用模型仍TP2。此病例说明单框合并可加重漏检，文字与实际框计数一致。'),
('db29edfc49954247','N20060303G040750：三个绿GT中，青框仍只圈住最左侧亮结点；右侧两处没有输出。新旧大模型均TP1/FP0/FN2，专用模型TP2/FN1。全部GT与框均可分辨，颜色图例和原尺度计数正确。'),
('51271f1e2eabaebf','N20091126G065140：青框比橙框更靠近GT但仍偏右上，未满足固定IoU>0.5，仍TP0/FP1/FN1；紫框与GT更贴近且为TP1。不能用视觉上靠近替代阈值匹配；所有列保持同尺度、框与计数清晰。')]
items=[]
for ident,text in observations:
 path=root/('results/case_'+ident+'.png');items.append({'id':ident,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'actually_opened':True,'view':'color original1760x520, four440pixel columns','observation':text,'text_scale_boxes_conclusion_reviewed':True})
(root/'review/visual_observations.json').write_text(json.dumps({'scope':'all six preregistered result cases actually opened; this is not a publication gray/PDF font audit','cases':items,'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'independent_P2':False},ensure_ascii=False,indent=2),encoding='utf-8')
for e in json.loads((root/'review/postprocess_binding.json').read_text(encoding='utf-8'))['files']:assert hashlib.sha256((root/e['path']).read_bytes()).hexdigest()==e['sha256']
print('six actual result views saved and finalization source SHA verified')
