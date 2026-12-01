"""All scored-error images from existing OOF outputs. No inference or training."""
from pathlib import Path
from datetime import datetime, timezone
import base64, csv, hashlib, io, json, math
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent.parent
ARMS=['B00_raw_replay448_reused','B01_semantic448','B10_lcn448','B11_lcn_semantic448']
LABELS=['原对照','增加涡旋语义监督','仅局部亮度归一化','亮度归一化＋语义监督']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def entry(p):return dict(path=str(Path(p).resolve()),sha256=digest(p),bytes=Path(p).stat().st_size)
def read(p):return json.loads(Path(p).read_text('utf-8'))
def box(p):return [p[k] for k in ('x1','y1','x2','y2')]
def iou(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    aa=np.maximum(a[:,2:]-a[:,:2],0).prod(-1);bb=np.maximum(b[:,2:]-b[:,:2],0).prod(-1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)
def check_record(r):
    p=r['predictions_native'];g=r['ground_truth_boxes_native'];o=iou([box(q) for q in p],g);n,m=o.shape;pairs=[]
    if n and m:
        reward=np.zeros((n+m,n+m));reward[:n,:m]=np.where(o>.5,min(n,m)+1+o,-1)
        ii,jj=linear_sum_assignment(reward,maximize=True)
        pairs=[(int(i),int(j)) for i,j in zip(ii,jj) if i<n and j<m and o[i,j]>.5]
    assert (len(pairs),n-len(pairs),m-len(pairs))==(r['tp'],r['fp'],r['fn'])
    assert set(pairs)=={(v['prediction_index'],v['gt_index']) for v in r['matches']}
    assert [i for i in range(n) if i not in {v[0] for v in pairs}]==r['fp_prediction_indices']
    assert [i for i in range(m) if i not in {v[1] for v in pairs}]==r['fn_gt_indices']
    for q in p:
        assert q['score']>=.3 and all(math.isfinite(float(v)) for v in q.values())
        assert 0<=q['x1']<q['x2']<=r['width']+1e-3 and 0<=q['y1']<q['y2']<=r['height']+1e-3
    return o

source=ROOT/'results/screen/oof_records.json';acceptance=read(ROOT/'review/local_screen_acceptance.json')
assert digest(acceptance['reproduction_manifest']['path'])==acceptance['reproduction_manifest']['sha256']
inventory=read(acceptance['reproduction_manifest']['path'])
assert digest(source)==next(e['sha256'] for e in inventory['files'] if Path(e['path'])==source)
rows=read(source)['records'];assert len(rows)==156
by_id={};metrics={};image_sources=[];index=[];images={}
for r in rows:
    assert r['seed']==26 and r['input_size']==448 and r['arm'] in ARMS
    o=check_record(r);rr={k:r[k] for k in ('tp','fp','fn','predictions_native','matches','fn_gt_indices','fp_prediction_indices','final_sha256')}
    rr['bad']=bool(r['fp'] or r['fn']);rr['max_iou']=[float(v.max()) if len(v) else 0 for v in o]
    raw=r['top10_candidates_before_threshold_and_nms_native'];overlap=iou([box(q) for q in raw],r['ground_truth_boxes_native']);rr['miss_notes']=[];rr['compatible_raw']=[]
    for gi in r['fn_gt_indices']:
        compatible=[(i,q) for i,q in enumerate(raw) if overlap[i,gi]>.5]
        best=max(compatible,key=lambda x:x[1]['score']) if compatible else None
        note=dict(gt_index=gi,max_raw_iou=float(overlap[:,gi].max()) if len(raw) else 0,compatible_raw_score=best[1]['score'] if best else None)
        if best:rr['compatible_raw'].append(dict(prediction_index=best[0],gt_index=gi,**best[1]))
        rr['miss_notes'].append(note)
    rr['compatible_raw']=list({x['prediction_index']:x for x in rr['compatible_raw']}.values())
    by_id.setdefault(r['id'],{})[r['arm']]=rr
for arm,label in zip(ARMS,LABELS):
    rs=[r for r in rows if r['arm']==arm];tp,fp,fn=[sum(r[k] for r in rs) for k in ('tp','fp','fn')]
    metrics[arm]=dict(label=label,tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn),error_images=sum(bool(r['fp'] or r['fn']) for r in rs),fp_images=sum(r['fp']>0 for r in rs),fn_images=sum(r['fn']>0 for r in rs),both_images=sum(bool(r['fp'] and r['fn']) for r in rs))
    expected=next(v for v in acceptance['real_seed_metrics'] if v['arm']==arm)
    assert all(metrics[arm][k]==expected[k] for k in ('tp','fp','fn','f1'))
items=[]
for ident,arms in sorted(by_id.items(),key=lambda t:Path(next(r['image_path'] for r in rows if r['id']==t[0])).name):
    assert set(arms)==set(ARMS)
    ref=next(r for r in rows if r['id']==ident)
    path=Path(ref['image_path']);data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==ref['image_sha256']
    with Image.open(io.BytesIO(data)) as im:assert im.size==(ref['width'],ref['height'])
    image_sources.append(entry(path));images[ident]=data
    if not any(r['bad'] for r in arms.values()):continue
    it=dict(id=ident,filename=path.name,width=ref['width'],height=ref['height'],fold=ref['fold'],date=ref['group_id'],gt=ref['ground_truth_boxes_native'],image_sha256=ref['image_sha256'],arms=arms,image='data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii'))
    items.append(it)
    for arm,r in arms.items():
        if r['bad']:index.append(dict(filename=path.name,id=ident,arm=arm,label=metrics[arm]['label'],seed=26,fold=it['fold'],tp=r['tp'],fp=r['fp'],fn=r['fn'],unmatched_P=[i+1 for i in r['fp_prediction_indices']],missed_G=[i+1 for i in r['fn_gt_indices']],miss_notes=r['miss_notes']))
assert len(items)==29 and sum(x['arms'][ARMS[0]]['bad'] for x in items)==17
assert [metrics[a]['error_images'] for a in ARMS]==[17,18,24,20]
with (OUT/'all_error_images.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader()
    for r in index:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
payload=dict(arms=ARMS,metrics=metrics,items=items,union_images=len(items),source_records=156,baseline=ARMS[0])
html=(OUT/'template.html').read_text('utf-8').replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(OUT/'index.html').write_text(html,'utf-8')
plain={**payload,'items':[{k:v for k,v in x.items() if k!='image'} for x in items]}
(OUT/'case_index.json').write_text(json.dumps(plain,ensure_ascii=False,indent=2),'utf-8')

# Complete contact sheets of the currently best original control, with no case selection.
fontpath='C:/Windows/Fonts/msyh.ttc';F=lambda n:ImageFont.truetype(fontpath,n)
FONT=F(20);SMALL=F(17);TINY=F(16);TITLE=F(24)
CW,CH,SZ,HEAD=550,650,510,106
baseline=[x for x in items if x['arms'][ARMS[0]]['bad']]
pages=[]
for page in range(3):
    selected=baseline[page*6:(page+1)*6];canvas=Image.new('RGB',(2*CW,HEAD+3*CH),'#111827');d=ImageDraw.Draw(canvas)
    d.text((18,12),f'原对照：全部17张计分错误图｜第{page+1}/3页',font=TITLE,fill='white')
    d.text((18,49),'蓝色虚线G＝原标注；橙色实线P＝预测；FN＝未匹配标注',font=SMALL,fill='#d1d5db')
    d.text((18,76),'score≥0.3，strict IoU>0.5；未匹配框需要人工复核',font=SMALL,fill='#d1d5db')
    for j,x in enumerate(selected):
        r=x['arms'][ARMS[0]];xx=(j%2)*CW+18;yy=HEAD+(j//2)*CH;im=Image.open(io.BytesIO(images[x['id']])).convert('RGB').resize((SZ,SZ))
        d.text((xx,yy),f"{page*6+j+1:02d}. {x['filename']}",font=FONT,fill='white')
        d.text((xx,yy+29),f"TP {r['tp']}   未匹配框 {r['fp']}   漏检目标 {r['fn']}",font=SMALL,fill='#d1d5db');top=yy+56;canvas.paste(im,(xx,top))
        occupied=[]
        def rect(b,label,color,dashed,prefer_below):
            b=[v*s for v,s in zip(b,[SZ/x['width'],SZ/x['height'],SZ/x['width'],SZ/x['height']])];a,c,e,f=b[0]+xx,b[1]+top,b[2]+xx,b[3]+top
            if dashed:
                for st,en,vert in ((a,e,False),(c,f,True)):
                    q=st
                    while q<en:
                        qe=min(en,q+7)
                        if vert:d.line((a,q,a,qe),fill=color,width=3);d.line((e,q,e,qe),fill=color,width=3)
                        else:d.line((q,c,qe,c),fill=color,width=3);d.line((q,f,qe,f),fill=color,width=3)
                        q+=12
            else:d.rectangle((a,c,e,f),outline=color,width=3)
            tw=d.textbbox((0,0),label,font=SMALL)[2]+6;tx=min(max(a,xx+2),xx+SZ-tw-2)
            candidates=[f+3,c-25,c+3,f-25] if prefer_below else [c-25,f+3,c+3,f-25]
            ty=min(max(candidates[0],top+2),top+SZ-25)
            for candidate in candidates:
                candidate=min(max(candidate,top+2),top+SZ-25)
                if not any(tx+tw>oa and tx<oe and candidate+24>oc and candidate<of for oa,oc,oe,of in occupied):ty=candidate;break
            occupied.append((tx,ty,tx+tw,ty+24));d.rectangle((tx,ty,tx+tw,ty+24),fill='#111827');d.text((tx+3,ty),label,font=SMALL,fill=color)
        for gi,g in enumerate(x['gt']):rect(g,f"G{gi+1}"+(' FN' if gi in r['fn_gt_indices'] else ''),'#56b4e9',True,False)
        for pi,p in enumerate(r['predictions_native']):rect(box(p),f"P{pi+1} {p['score']:.3f}",'#e69f00',False,True)
        if not r['predictions_native']:d.text((xx+7,top+SZ-28),'无达到0.3的输出框',font=SMALL,fill='#e69f00')
        y=top+SZ+6
        for pi in r['fp_prediction_indices']:
            d.text((xx,y),f"P{pi+1}未匹配；与已有标注最高IoU {r['max_iou'][pi]:.3f}",font=TINY,fill='#e69f00');y+=22
        if not r['fp_prediction_indices']:d.text((xx,y),'漏检诊断与阈值前候选见交互页面',font=TINY,fill='#cbd5e1')
    if len(selected)<6:
        d.text((CW+22,HEAD+2*CH+100),'17张已全部展示，无省略。',font=TITLE,fill='white')
        d.text((CW+22,HEAD+2*CH+145),'12张含漏检，9张含未匹配框，4张重叠。',font=SMALL,fill='#d1d5db')
    name=f'baseline_all_errors_page{page+1}.png';canvas.save(OUT/name);pages.append(name)
    ImageOps.grayscale(canvas).save(OUT/name.replace('.png','_grayscale.png'))
receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),source=entry(source),source_verified_against_signed_inventory=True,read_records=156,original_image_checks=image_sources,metrics=metrics,union_error_images=29,error_arm_image_rows=len(index),baseline_contact_sheet_images=[x['filename'] for x in baseline],baseline_pages=pages,coordinate_system='Complete original image; native xyxy boxes, no photometric transformation.',matching='Unchanged one-to-one strict IoU>.5, score>=.3; scored unmatched is not expert-adjudicated natural error.',new_training_updates=0,new_inferences=0,all_baseline_errors_displayed=True,case_selection='All fp>0 or fn>0; filename sorting, no appearance-based selection.',presentation_only=True,artifacts=[entry(OUT/n) for n in ['build_errors.py','template.html','index.html','case_index.json','all_error_images.csv']+pages+[n.replace('.png','_grayscale.png') for n in pages]])
(OUT/'source_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(dict(status='PASS',union=29,arm_case_rows=len(index),baseline_images=17,metrics=metrics,pages=pages),ensure_ascii=False))
