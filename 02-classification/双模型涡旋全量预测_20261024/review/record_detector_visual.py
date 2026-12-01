from pathlib import Path
import json,hashlib,sys
r=Path(sys.argv[1]);ids=['I8f06abce71f04314161d','I574aa3de91d665e2cc77','I9bd5c2105865040ae5fc','Ic3d327b2ed9533a3b820'];notes=['单框青线位于画面中部弯卷亮带，文字在框上方可读，图像无额外裁切。','两个独立青框均显示P编号和分数，坐标详情两行与显示顺序一致，没有把两框合并。','标题明确0 boxes，画面没有伪造框；保留原图可见的右侧波形亮带供用户复核。','标题标fold2，青框位于中央亮弯卷，原图边缘和亮度完整保留；此处不重新决定其自然形态标签。'];out=[]
for i,n in zip(ids,notes):
 p=r/'renders/detector'/(i+'.jpg');out.append(dict(model='detector',id=i,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),actual_opened=True,observation=n))
(r/'review/visual_spotcheck.json').write_text(json.dumps(dict(state='partial_detector_opened_waiting_qwen',scope='4 detector output images actually opened; not all-image visual validation',records=out),ensure_ascii=False,indent=2),encoding='utf-8');print('Saved actual detector visual observations')
