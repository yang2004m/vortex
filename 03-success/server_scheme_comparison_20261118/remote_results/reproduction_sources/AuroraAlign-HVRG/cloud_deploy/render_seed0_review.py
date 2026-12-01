"""Render saved, held-out seed0 predictions; never perform or fabricate model calls."""
import argparse,csv,hashlib,html,json,math
from collections import Counter
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

@lru_cache(maxsize=16)
def font(size=16):
    for path in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/arial.ttf']:
        if Path(path).exists():return ImageFont.truetype(path,size)
    return ImageFont.load_default()

def dashed(draw,box,color,width=2):
    x0,y0,x1,y1=map(round,box)
    for x in range(x0,x1,12):
        draw.line((x,y0,min(x+6,x1),y0),fill=color,width=width)
        draw.line((x,y1,min(x+6,x1),y1),fill=color,width=width)
    for y in range(y0,y1,12):
        draw.line((x0,y,x0,min(y+6,y1)),fill=color,width=width)
        draw.line((x1,y,x1,min(y+6,y1)),fill=color,width=width)

def annotate(image,row,color):
    im=image.copy();d=ImageDraw.Draw(im);passed=row['predicted_positive'].lower()=='true'
    boxes=json.loads(row['selected_boxes']);scores=json.loads(row['selected_scores'])
    if len(boxes)!=len(scores) or not 1<=len(boxes)<=5:raise ValueError('Invalid ranked boxes')
    for rank in reversed(range(len(boxes))):
        b=boxes[rank]
        if len(b)!=4 or not all(math.isfinite(v) for v in b):raise ValueError('Invalid coordinates')
        if not(0<=b[0]<b[2]<=im.width and 0<=b[1]<b[3]<=im.height):raise ValueError('Box outside source image')
        c=color if passed else '#bcbcbc'
        if rank==0 and passed:d.rectangle(b,outline=c,width=4)
        else:dashed(d,b,c,width=2 if rank==0 else 1)
        text=f'{rank+1}: {scores[rank]:.4f}';x,y=round(b[0]),max(0,round(b[1])-19)
        d.rectangle(d.textbbox((x,y),text,font=font(13)),fill='#111111')
        d.text((x,y),text,font=font(13),fill=c)
    return im

def panel(im,title,subtitle,cell=480):
    tile=Image.new('RGB',(cell,cell+64),'#171b23');d=ImageDraw.Draw(tile)
    d.text((10,5),title,font=font(19),fill='white');d.text((10,33),subtitle,font=font(14),fill='#c1c9d2')
    view=im.copy();view.thumbnail((cell,cell))
    tile.paste(view,((cell-view.width)//2,64+(cell-view.height)//2));return tile

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=ROOT/'runs/cloud_seed0_review_20261115')
    ap.add_argument('--out',type=Path,default=ROOT/'runs/seed0_box_review_20261115');args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    for folder in ['comparisons','H0','H7','gate_learned','contact_sheets']:(out/folder).mkdir(exist_ok=True)
    manifest=read_csv(ROOT/'data/manifests/region_manifest.csv');man={r['image_id']:r for r in manifest}
    if len(man)!=354 or len(man)!=len(manifest):raise ValueError('Expected 354 unique source images')
    raw=read_csv(args.run/'results/phase6/reranking_per_image.csv')
    predictions={m:{r['image_id']:r for r in raw if r['setting']=='B' and r['method']==m} for m in ['H0','H7']}
    predictions['gate_learned']={r['image_id']:r for r in read_csv(args.run/'results/phase7/gated_per_image.csv') if r['gate']=='learned'}
    params=json.loads((args.run/'results/phase6/selected_parameters.json').read_text(encoding='utf-8'))
    thresholds={(r['method'],int(r['fold'])):r['threshold'] for r in params if r['setting']=='B'}
    thresholds.update({('gate_learned',int(r['fold'])):float(r['threshold']) for r in read_csv(args.run/'results/phase7/gated_selected.csv') if r['gate']=='learned'})
    for method,rows in predictions.items():
        if set(rows)!=set(man):raise ValueError(f'Incomplete or duplicate predictions: {method}')
    records=[];cards=[];thumbs=[];counts=Counter();colors={'H0':'#ff7067','H7':'#36d9ff','gate_learned':'#e785ff'}
    names={'H0':'H0 基线','H7':'H7 层次描述','gate_learned':'学习型可靠性门控'}
    for number,iid in enumerate(sorted(man),1):
        m=man[iid];source=Path(m['original_image'])
        actual_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_sha!=m['image_sha256']:raise ValueError('Source image changed: '+str(source))
        with Image.open(source) as f:image=f.convert('RGB')
        reference=image.copy();gt=json.loads(m['box_xyxy']) if m['label']=='1' else []
        if gt:
            ImageDraw.Draw(reference).rectangle(gt,outline='#ffdf45',width=3)
        tiles=[panel(reference,'原图 / 人工参考框（黄色）' if gt else '原图 / 无人工目标框',f'{image.width} × {image.height} | outer test fold {m["outer_fold"]}')]
        image_rows={};safe=f'{number:03d}_{iid}'
        for method in predictions:
            r=predictions[method][iid];fold=int(r['fold']);score=float(r['top1_score']);threshold=float(thresholds[method,fold])
            if fold!=int(m['outer_fold']) or int(r['seed'])!=0:raise ValueError('Prediction not from held-out outer fold')
            detected=r['predicted_positive'].lower()=='true'
            if detected!=(score>=threshold):raise ValueError('Saved decision/threshold mismatch')
            vis=annotate(image,r,colors[method]);vis.save(out/method/(safe+'.png'))
            status='检出' if detected else '未检出（灰虚线仅为候选）'
            tiles.append(panel(vis,names[method]+' | '+status,f'score {score:.6f} / threshold {threshold:.6f}'))
            counts[method+':detected']+=int(detected)
            record=dict(image_id=iid,source_image=str(source),source_sha256=actual_sha,method=method,fold=fold,seed=0,
                split='outer_test',prediction_source='saved_cloud_seed0_inference',fresh_model_call=False,
                top1_score=score,threshold=threshold,predicted_positive=detected,score_is_probability=False,
                selected_boxes=r['selected_boxes'],selected_scores=r['selected_scores'],
                human_reference_box=json.dumps(gt),visualization=str((out/method/(safe+'.png')).resolve()))
            records.append(record);image_rows[method]=record
        combined=Image.new('RGB',(960,1166),'#10141c');draw=ImageDraw.Draw(combined)
        draw.text((12,6),f'{number:03d} | {iid} | seed0 held-out fold {m["outer_fold"]}',font=font(20),fill='white')
        draw.text((12,36),'实线 = 已检出 Top1；虚线 = 排名候选。分数不是概率。人工框不参与预测。',font=font(16),fill='#d0d8df')
        for k,tile in enumerate(tiles):combined.paste(tile,((k%2)*480,78+(k//2)*544))
        relative='comparisons/'+safe+'.jpg';combined.save(out/relative,quality=92)
        thumb=annotate(image,predictions['H7'][iid],colors['H7']);thumb.thumbnail((220,220))
        thumbs.append((safe,thumb,image_rows['H7']['predicted_positive']))
        cards.append(dict(id=iid,number=number,fold=int(m['outer_fold']),h0=image_rows['H0']['predicted_positive'],
            h7=image_rows['H7']['predicted_positive'],gate=image_rows['gate_learned']['predicted_positive'],src=relative))
    for start in range(0,len(thumbs),24):
        sheet=Image.new('RGB',(1000,6*278+52),'#171b23');d=ImageDraw.Draw(sheet)
        d.text((12,8),'H7 候选框预览：亮蓝=检出，灰虚线=未检出。编号对应网页。',font=font(19),fill='white')
        for j,(name,im,detected) in enumerate(thumbs[start:start+24]):
            x=(j%4)*250;y=(j//4)*278+52;sheet.paste(im,(x+(250-im.width)//2,y))
            d.text((x+8,y+222),name[:30],font=font(11),fill='white')
            d.text((x+8,y+244),'DETECTED' if detected else 'NO DETECTION',font=font(13),fill='#36d9ff' if detected else '#bbbbbb')
        sheet.save(out/'contact_sheets'/f'H7_{start+1:03d}_{min(start+24,len(thumbs)):03d}.jpg',quality=90)
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(images=len(cards),prediction_records=len(records),counts=dict(counts),
        source_run=str(args.run.resolve()),fresh_model_calls=0,protocol='saved_seed0_outer_test_visualization',all_source_sha256_verified=True),ensure_ascii=False,indent=2),encoding='utf-8')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HVRG seed0 预测框审查</title>
<style>body{background:#10141c;color:#e6edf5;font:16px system-ui;margin:24px}header{position:sticky;top:0;background:#10141cf5;padding:12px;z-index:2}input,select{font:inherit;padding:8px;margin:6px}#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(450px,1fr));gap:22px}article{background:#1a2230;padding:10px}img{width:100%;height:auto}a{color:#76d8ff}p{line-height:1.65}small{color:#bdc9d8}</style>
<header><h1>HVRG seed0：354 张折外预测框</h1><p>每张图对应未在该图上训练的外层折模型。复用已完成的真实云端预测，本次只渲染可视化。<br>
黄色仅为人工参考框；左下为 H7，右上为 H0，右下为学习型门控。亮色实线为检出时 Top1，虚线为其余 Top5；未检出时灰色虚线仅供查看候选。分数不是概率。</p>
<input id="q" placeholder="搜索编号或文件名"><select id="filter"><option value="all">全部图片</option><option value="h7">H7 检出</option><option value="none">H7 未检出</option><option value="changed">H0/H7 检出判断不同</option></select><span id="count"></span>
<p><a href="predictions.csv">框坐标 CSV</a> · <a href="README_中文.md">说明</a> · 点击图片查看完整对比图</p></header><div id="grid"></div>
<script>const data=__DATA__;const grid=document.querySelector('#grid');function render(){const q=document.querySelector('#q').value.toLowerCase(),f=document.querySelector('#filter').value;let rows=data.filter(r=>(r.id.toLowerCase().includes(q)||String(r.number).padStart(3,'0').includes(q))&&(f==='all'||f==='h7'&&r.h7||f==='none'&&!r.h7||f==='changed'&&r.h0!==r.h7));document.querySelector('#count').textContent=rows.length+' / 354';grid.innerHTML=rows.map(r=>`<article><strong>${String(r.number).padStart(3,'0')} · ${r.id}</strong><p><small>fold ${r.fold} | H0 ${r.h0?'检出':'未检出'} | H7 ${r.h7?'检出':'未检出'} | 门控 ${r.gate?'检出':'未检出'}</small></p><a href="${r.src}" target="_blank"><img loading="lazy" src="${r.src}"></a></article>`).join('')}document.querySelector('#q').oninput=render;document.querySelector('#filter').onchange=render;render()</script></html>'''
    (out/'index.html').write_text(body.replace('__DATA__',json.dumps(cards,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    (out/'README_中文.md').write_text('''# seed0 预测框审查

打开 index.html 查看354张图片的四格对比。原图不覆盖，源文件SHA256逐张核对；黄色框仅展示正样本原人工框，负样本的自动候选不冒充人工真值。

本次是对已完成云端推理的可视化导出，没有重新调用模型或训练。采用setting B、seed0的折外测试预测：H0基线、H7层次描述融合、learned可靠性门控。每图对应其外层测试折检查点；lambda及图像级拒检阈值来自该折内层验证，未为展示重新调整。

前三者分别输出于H0/、H7/、gate_learned/；comparisons/为四格对比，contact_sheets/为H7全量缩略图集。PNG保持原图大小，坐标CSV使用原图像素。灰虚线表示图像未通过检测阈值但仍展示Top5候选，不能当作已检出的目标；阈值是图像级判定，并非每个候选单独的检测阈值。亮色实线是通过图像级阈值时的Top1，其他候选用虚线。模型分数不是概率。

此目录仅覆盖实验清单354张，不覆盖data目录其余15409张。图像本身属于已有五折研究，不能称为全新外部测试集；所有自动描述未经过专家验证，不能据此确认物理涡旋。图片框来自模型候选定位，不是人工框重新着色。
''',encoding='utf-8')
    print(json.dumps(dict(output=str(out.resolve()),images=len(cards),records=len(records),counts=dict(counts)),ensure_ascii=False))

if __name__=='__main__':main()
