"""Render existing xyxy ground-truth annotations as a data visualization.

No inference, training, contrast adjustment, or annotation correction is done.
Original JPEG bytes are embedded unchanged in the interactive SVG gallery.
"""
import base64
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from PIL import Image

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[1]
PROJECT = EXPERIMENT.parent
BOXES = PROJECT / 'data/Aurora/box.txt'
IMAGE_DIR = PROJECT / 'data/Aurora/loc_test'
INPUTS = EXPERIMENT / 'results/evaluation/input_manifest.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    target = OUT / 'gallery_manifest.json'
    assert not target.exists(), 'Do not overwrite an existing gallery'
    expected = {Path(row['path']).name:row for row in json.loads(INPUTS.read_text(encoding='utf-8'))
                if row['group']=='localization'}
    records=[]
    for line in BOXES.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        fields=line.split(); coordinates=list(map(float,fields[1:])); assert len(coordinates)%4==0
        boxes=[coordinates[i:i+4] for i in range(0,len(coordinates),4)]
        name=fields[0]; assert name in expected and boxes==expected[name]['boxes']
        path=IMAGE_DIR/name
        assert sha(path)==expected[name]['sha256']
        with Image.open(path) as image: w,h=image.size
        assert (w,h)==(440,440)
        assert all(0<=x1<x2<=w and 0<=y1<y2<=h for x1,y1,x2,y2 in boxes)
        records.append(dict(index=len(records)+1,filename=name,path=str(path),sha256=sha(path),
                            width=w,height=h,boxes=boxes))
    assert len(records)==len(expected)==39 and sum(len(r['boxes']) for r in records)==45
    (OUT/'images').mkdir(exist_ok=True)
    with (OUT/'box_coordinates.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['image_index','filename','box_index','x1','y1','x2','y2','width','height'])
        for row in records:
            for i,box in enumerate(row['boxes'],1):writer.writerow([row['index'],row['filename'],i,*box,row['width'],row['height']])
    cards=[]
    for row in records:
        w,h=row['width'],row['height']; header=36
        # Native440x440 image occupies exactly440x440 output pixels below header.
        fig=plt.figure(figsize=(math.nextafter(w/300,math.inf),math.nextafter((h+header)/300,math.inf)),dpi=300,facecolor='#111111')
        ax=fig.add_axes([0,0,1,h/(h+header)])
        with Image.open(row['path']) as image: ax.imshow(image.convert('RGB'),extent=(0,w,h,0),interpolation='none')
        ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off')
        fig.text(.5,1-header/(h+header)/2,
                 f"{row['index']:02d}  {row['filename']}  |  {len(row['boxes'])} GT",
                 color='white',ha='center',va='center',fontsize=3.5)
        marks=[]
        for i,(x1,y1,x2,y2) in enumerate(row['boxes'],1):
            patch=Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='#66ff44',linewidth=.42,
                            path_effects=[pe.Stroke(linewidth=1.05,foreground='black'),pe.Normal()])
            ax.add_patch(patch)
            ax.text(x1,max(13,y1-4),f'GT{i}',color='#66ff44',fontsize=3.1,va='bottom',
                    path_effects=[pe.Stroke(linewidth=1.3,foreground='black'),pe.Normal()])
            label_y=max(14,y1-5)
            marks.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" class="outline"/>'
                         f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" class="box"/>'
                         f'<text x="{x1}" y="{label_y}">GT{i}</text>')
        stem=Path(row['filename']).stem
        png=OUT/'images'/(stem+'_GT.png');svg=OUT/'images'/(stem+'_GT.svg')
        fig.savefig(png,dpi=300,facecolor=fig.get_facecolor())
        fig.savefig(svg,facecolor=fig.get_facecolor());plt.close(fig)
        with Image.open(png) as image:assert image.size==(440,476)
        row['annotated_png']=str(png);row['annotated_png_sha256']=sha(png)
        row['annotated_svg']=str(svg);row['annotated_svg_sha256']=sha(svg)
        data=base64.b64encode(Path(row['path']).read_bytes()).decode('ascii')
        coords='; '.join(f'GT{i}: '+', '.join(f'{v:.2f}' for v in b) for i,b in enumerate(row['boxes'],1))
        name=html.escape(row['filename'])
        cards.append(f'<article data-name="{name.lower()}"><h2>{row["index"]:02d} · {name}</h2>'
          f'<div class="picture"><svg viewBox="0 0 440 440" role="img" aria-label="{name} existing ground truth">'
          f'<image href="data:image/jpeg;base64,{data}" width="440" height="440"/>'
          f'<g class="marks">{"".join(marks)}</g></svg></div>'
          f'<p>{len(row["boxes"])} existing GT box(es) · <a href="images/{stem}_GT.png" target="_blank">PNG</a>'
          f' · <a href="images/{stem}_GT.svg" target="_blank">SVG</a></p><details><summary>XYXY coordinates</summary>{html.escape(coords)}</details></article>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>已有真值框 · 39图45框</title><style>
*{box-sizing:border-box}body{margin:0;background:#12151a;color:#e9edf1;font-family:system-ui,"Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:5;padding:16px 24px;background:#171c24f5;border-bottom:1px solid #384151}h1{font-size:22px;margin:0 0 8px}header p{margin:6px 0;color:#bbc6d2;font-size:14px}.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap}input[type=search]{padding:8px 12px;border:1px solid #536274;background:#10141b;color:white;border-radius:6px;width:260px}.controls button{padding:8px 12px;cursor:pointer}main{padding:20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:18px}article{padding:12px;background:#1c222c;border-radius:8px;min-width:0}h2{font-size:14px;margin:0 0 10px}.picture{cursor:zoom-in;background:black}.picture svg{width:100%;display:block}.outline{fill:none;stroke:#000;stroke-width:4;vector-effect:non-scaling-stroke}.box{fill:none;stroke:#66ff44;stroke-width:1.8;vector-effect:non-scaling-stroke}.marks text{font:13px system-ui;fill:#66ff44;stroke:#000;stroke-width:3px;paint-order:stroke fill;stroke-linejoin:round}article p,details{font-size:12px;color:#bac7d6;overflow-wrap:anywhere}a{color:#8cc5ff}.hideboxes .marks{visibility:hidden}dialog{padding:16px;background:#12151a;color:white;border:1px solid #66758a;max-width:96vw;width:840px;max-height:96vh}dialog::backdrop{background:#000c}dialog .picture{cursor:default;max-width:740px;margin:auto}dialog button{float:right;padding:8px}dialog h2{margin-right:70px}
</style><header><h1>已有真值框 · 39张图 / 45个框</h1><p>绿色框直接来自 box.txt，GT1/GT2…为图内编号。仅显示已有标注，无模型预测，无新增或修正标注。点击图片可放大。</p><div class="controls"><label><input id="show" type="checkbox" checked>显示已有框</label><input id="search" type="search" placeholder="按文件名搜索"><button id="multi">仅看多框图</button><button id="all">显示全部</button><span id="count">39张图</span></div></header><main>'''+''.join(cards)+'''</main><dialog id="zoom"><button onclick="document.querySelector('dialog').close()">关闭</button><div id="large"></div></dialog><script>
const cards=[...document.querySelectorAll('article')];let onlyMulti=false;
function filter(){let n=0;const q=document.querySelector('#search').value.toLowerCase();for(const c of cards){let ok=c.dataset.name.includes(q)&&(!onlyMulti||c.querySelectorAll('.box').length>1);c.hidden=!ok;if(ok)n++}document.querySelector('#count').textContent=n+'张图'}
document.querySelector('#search').oninput=filter;document.querySelector('#multi').onclick=()=>{onlyMulti=true;filter()};document.querySelector('#all').onclick=()=>{onlyMulti=false;document.querySelector('#search').value='';filter()};
document.querySelector('#show').onchange=e=>document.body.classList.toggle('hideboxes',!e.target.checked);
for(const c of cards)c.querySelector('.picture').onclick=()=>{document.querySelector('#large').innerHTML=c.innerHTML;document.querySelector('#zoom').showModal()};
</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    sheets=[]
    for start in range(0,len(records),9):
        subset=records[start:start+9]; rows=(len(subset)+2)//3
        fig,axes=plt.subplots(rows,3,figsize=(12,rows*4.4),dpi=150,squeeze=False,facecolor='#111111')
        for ax,row in zip(axes.flat,subset):
            with Image.open(row['annotated_png']) as image:ax.imshow(image)
            ax.axis('off')
        for ax in list(axes.flat)[len(subset):]:ax.axis('off')
        fig.subplots_adjust(left=.005,right=.995,bottom=.005,top=.995,wspace=.025,hspace=.025)
        path=OUT/f'contact_{len(sheets)+1:02d}.png';fig.savefig(path,dpi=150,facecolor='#111111');plt.close(fig)
        sheets.append(dict(path=str(path),sha256=sha(path),image_indices=[r['index'] for r in subset]))
    result=dict(status='rendered_pending_visual_review',created_at_utc=datetime.now(timezone.utc).isoformat(),
        image_count=39,box_count=45,source_box_file=dict(path=str(BOXES),sha256=sha(BOXES)),
        accepted_input_manifest=dict(path=str(INPUTS),sha256=sha(INPUTS)),script_sha256=sha(__file__),
        coordinates='Native440x440 continuous xyxy, same numbers as box.txt; no rescaling or clipping.',
        pixels='Standalone gallery embeds original JPEG bytes unchanged; PNG/SVG are deterministic scientific annotation visualizations, no inference or intensity adjustment.',
        records=records,contact_sheets=sheets,index_html=dict(path=str(OUT/'index.html'),sha256=sha(OUT/'index.html')))
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],images=39,boxes=45,contact_sheets=len(sheets),html=str(OUT/'index.html')),ensure_ascii=False))


if __name__=='__main__': main()
