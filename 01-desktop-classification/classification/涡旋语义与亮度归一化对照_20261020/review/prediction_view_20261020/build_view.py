"""Display signed, already-computed OOF predictions; no model inference or updates."""
from pathlib import Path
import base64
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
ARMS = ['B00_raw_replay448_reused', 'B01_semantic448', 'B10_lcn448', 'B11_lcn_semantic448']
LABELS = ['原对照', '增加涡旋语义监督', '仅局部亮度归一化', '亮度归一化＋语义监督']
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads(p.read_text('utf-8'))
def signature(p): return dict(path=str(p), sha256=sha_bytes(p.read_bytes()), bytes=p.stat().st_size)
def box(p): return [p[k] for k in ('x1','y1','x2','y2')]
def overlaps(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4); b=np.asarray(b,dtype=float).reshape(-1,4)
    v=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
    return v/np.maximum(np.maximum(0,a[:,2:]-a[:,:2]).prod(-1)[:,None]+np.maximum(0,b[:,2:]-b[:,:2]).prod(-1)[None,:]-v,1e-12)
def recompute(r):
    p=r['predictions_native']; g=r['ground_truth_boxes_native']; o=overlaps([box(x) for x in p],g)
    n,m=o.shape; pairs=[]
    if n and m:
        reward=np.zeros((n+m,n+m)); reward[:n,:m]=np.where(o>.5,min(n,m)+1+o,-1)
        ii,jj=linear_sum_assignment(reward,maximize=True)
        pairs=[(int(i),int(j)) for i,j in zip(ii,jj) if i<n and j<m and o[i,j]>.5]
    assert (len(pairs),n-len(pairs),m-len(pairs))==(r['tp'],r['fp'],r['fn'])
    assert set(pairs)=={(x['prediction_index'],x['gt_index']) for x in r['matches']}
    assert all(p['score']>=.3 for p in r['predictions_native'])
    return pairs

source=ROOT/'results/screen/oof_records.json'
acceptance=ROOT/'review/local_screen_acceptance.json'
a=load(acceptance)
for key in ('numeric_audit','training_binding'):
    assert sha_bytes(Path(a[key]['path']).read_bytes())==a[key]['sha256']
manifest=load(ROOT/'results'/('\u590d\u73b0\u6e05\u5355'+'.json'))
assert sha_bytes(Path(a['reproduction_manifest']['path']).read_bytes())==a['reproduction_manifest']['sha256']
source_entry=next(e for e in manifest['files'] if Path(e['path'])==source)
assert signature(source)['sha256']==source_entry['sha256']
rows=load(source)['records']; assert len(rows)==156
by_id={}; index=[]; metrics={}; image_signatures=[]
for r in rows:
    assert r['arm'] in ARMS and r['seed']==26 and r['input_size']==448
    recompute(r)
    assert all(math.isfinite(v) for p in r['predictions_native'] for v in p.values())
    assert r['id'] not in by_id or r['arm'] not in by_id[r['id']]
    by_id.setdefault(r['id'],{})[r['arm']]=r
for arm,label in zip(ARMS,LABELS):
    rr=[r for r in rows if r['arm']==arm]; assert len(rr)==39
    tp,fp,fn=[sum(r[k] for r in rr) for k in ('tp','fp','fn')]
    metrics[arm]=dict(label=label,tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn))
    expected=next(x for x in a['real_seed_metrics'] if x['arm']==arm)
    assert all(metrics[arm][k]==expected[k] for k in ('tp','fp','fn','f1'))
items=[]
for ident,rr in sorted(by_id.items(),key=lambda t:Path(t[1][ARMS[0]]['image_path']).name):
    assert set(rr)==set(ARMS)
    ref=rr[ARMS[0]]; path=Path(ref['image_path']); data=path.read_bytes()
    assert sha_bytes(data)==ref['image_sha256']
    with Image.open(io.BytesIO(data)) as im: assert im.size==(ref['width'],ref['height'])
    image_signatures.append(signature(path)); predictions={}
    for arm,r in rr.items():
        assert (r['image_path'],r['image_sha256'],r['ground_truth_boxes_native'],r['width'],r['height'],r['fold'])==(ref['image_path'],ref['image_sha256'],ref['ground_truth_boxes_native'],ref['width'],ref['height'],ref['fold'])
        predictions[arm]={k:r[k] for k in ('predictions_native','top10_candidates_before_threshold_and_nms_native','tp','fp','fn','matches','fn_gt_indices','fp_prediction_indices','final_sha256')}
        for i,p in enumerate(r['predictions_native']):
            index.append(dict(filename=path.name,id=ident,arm=arm,seed=26,fold=r['fold'],prediction_index=i,score=p['score'],**{k:p[k] for k in ('x1','y1','x2','y2')},matched=int(i not in r['fp_prediction_indices'])))
    items.append(dict(id=ident,filename=path.name,fold=ref['fold'],date=ref['group_id'],width=ref['width'],height=ref['height'],image='data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii'),gt=ref['ground_truth_boxes_native'],predictions=predictions))
assert len(items)==39 and sum(len(x['gt']) for x in items)==45
with (OUT/'predictions_native.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
payload=dict(arms=ARMS,metrics=metrics,items=items)
html=(OUT/'template.html').read_text('utf-8').replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(OUT/'index.html').write_text(html,'utf-8')

# A small chat preview, not a paper figure or a new prediction gallery of raster files.
font_path='C:/Windows/Fonts/msyh.ttc'
font=ImageFont.truetype(font_path,20); small=ImageFont.truetype(font_path,17)
W=550; H=660; preview=Image.new('RGB',(W*2,H*2+78),'#111827');d=ImageDraw.Draw(preview)
d.text((20,12),'最新缓存预测：原对照 vs 增加语义监督｜seed26｜阈值0.3',font=font,fill='white')
d.text((20,42),'蓝色虚线 G：已有标注；橙色实线 P：预测；数字为原始分数',font=small,fill='#d1d5db')
chosen=['N20071126G234900.jpg','N20070122G043950.jpg']
for row,name in enumerate(chosen):
    it=next(x for x in items if x['filename']==name)
    im=Image.open(io.BytesIO(base64.b64decode(it['image'].split(',',1)[1]))).convert('RGB').resize((520,520))
    for col,arm in enumerate(ARMS[:2]):
        x0=col*W+15;y0=78+row*H;r=it['predictions'][arm]
        d.text((x0,y0),f"{metrics[arm]['label']}  TP {r['tp']} / 未匹配 {r['fp']} / FN {r['fn']}",font=font,fill='white')
        d.text((x0,y0+31),name,font=small,fill='#d1d5db');yy=y0+64;preview.paste(im,(x0,yy))
        def draw_box(b,label,color,dashed=False):
            xx1,yy1,xx2,yy2=[v*s for v,s in zip(b,[520/it['width'],520/it['height'],520/it['width'],520/it['height']])]
            xx1+=x0;xx2+=x0;yy1+=yy;yy2+=yy
            if dashed:
                for start,stop,vertical in ((xx1,xx2,False),(yy1,yy2,True)):
                    t=start
                    while t<stop:
                        end=min(t+7,stop)
                        if vertical:
                            d.line([(xx1,t),(xx1,end)],fill=color,width=3);d.line([(xx2,t),(xx2,end)],fill=color,width=3)
                        else:
                            d.line([(t,yy1),(end,yy1)],fill=color,width=3);d.line([(t,yy2),(end,yy2)],fill=color,width=3)
                        t+=12
            else:d.rectangle((xx1,yy1,xx2,yy2),outline=color,width=3)
            txtw=d.textbbox((0,0),label,font=small)[2];ly=max(yy,yy1-23) if dashed else min(yy+496,yy2+3)
            lx=min(max(x0,xx1),x0+520-txtw-4);d.rectangle((lx,ly,lx+txtw+4,ly+23),fill='#111827');d.text((lx+2,ly),label,font=small,fill=color)
        for gi,b in enumerate(it['gt']):draw_box(b,'G'+str(gi+1),'#56b4e9',True)
        for pi,p in enumerate(r['predictions_native']):draw_box(box(p),f"P{pi+1} {p['score']:.3f}",'#e69f00')
        if not r['predictions_native']:d.text((x0+8,yy+489),'无达到0.3的输出框',font=small,fill='#e69f00')
        d.text((x0,y0+596),'原图完整显示；历史日期分组OOF预测',font=small,fill='#cbd5e1')
preview.save(OUT/'preview.png')
receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),purpose='User-requested view of existing OOF prediction outputs; post-closure presentation extension.',training_updates=0,new_model_inferences=0,source=signature(source),acceptance=signature(acceptance),original_images=image_signatures,metrics=metrics,records=156,images=39,GT=45,prediction_boxes=len(index),coordinate_system='Native original image xyxy; no image brightness transform in display.',matching='Strict IoU > 0.5, unchanged one-to-one maximum-cardinality IoU matching.',controls='GT, score display, fixed accepted predictions, separately opt-in top10 before threshold/NMS; no threshold slider.',scope='Historical internal OOF; scored unmatched boxes are not expert-confirmed natural false positives.',preview_selected_filenames=chosen,artifacts=[signature(OUT/p) for p in ('index.html','predictions_native.csv','preview.png','template.html')],builder=signature(Path(__file__)))
(OUT/'view_source_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(dict(status='PASS',images=39,records=156,boxes=len(index),metrics=metrics,html_bytes=(OUT/'index.html').stat().st_size),ensure_ascii=False))
