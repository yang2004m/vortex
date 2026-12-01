"""CPU readout of all saved dense candidates. Does not import training code."""
from pathlib import Path
import datetime, hashlib, json, csv
import numpy as np

RUN = Path(__file__).resolve().parents[1]
SRC = RUN / 'real_small_validation_20261102_144533'
OUT = SRC / ('all_candidates_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
OUT.mkdir(exist_ok=False)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

manifest = read(SRC/'selection_manifest.json')['records']
pred = {a:{r['id']:r for r in read(SRC/f'predictions_{a}.json')} for a in ['qwen','mobilenet']}
sources = [SRC/'selection_manifest.json'] + [SRC/f'predictions_{a}.json' for a in pred]
data, flat = [], []
top_checks = 0
for r in manifest:
    original = SRC/r['input_copy']
    assert sha(original) == r['sha256']
    sources.append(original)
    item = {'id':r['id'],'index':r['preview_index'],'filename':r['filename'],'image':'../'+r['input_copy'], 'known_boxes':r['known_boxes'],'human_decision':r['human_decision'],'models':{}}
    for arm in pred:
        path = SRC/'images'/f"{r['id']}_{arm}_raw.npz"
        sources.append(path)
        with np.load(path,allow_pickle=False) as z:
            logits=z['objectness_logits'].astype(np.float64)
            raw=z['raw_boxes'].astype(np.float64)
        assert logits.shape==(14,14) and raw.shape==(4,14,14)
        assert np.isfinite(logits).all() and np.isfinite(raw).all()
        y,x=np.indices(logits.shape)
        scores=1/(1+np.exp(-np.clip(logits,-700,700)))
        cx=(x+.5+.5*np.tanh(raw[0]))/14
        cy=(y+.5+.5*np.tanh(raw[1]))/14
        wh=1/(1+np.exp(-np.clip(raw[2:],-700,700)))
        boxes=np.clip(np.stack([cx-wh[0]/2,cy-wh[1]/2,cx+wh[0]/2,cy+wh[1]/2],axis=-1),0,1)*440
        candidates=[]
        for idx in np.argsort(-scores.ravel(),kind='stable'):
            gy,gx=divmod(int(idx),14)
            candidates.append({'rank':len(candidates)+1,'grid':[gx,gy],'score':float(scores[gy,gx]),'xyxy':boxes[gy,gx].tolist()})
        saved=pred[arm][r['id']]
        assert abs(candidates[0]['score']-saved['candidate']['score'])<1e-6
        assert np.allclose(candidates[0]['xyxy'],saved['candidate']['xyxy'],atol=1e-4,rtol=0)
        assert len(candidates)==196
        top_checks+=1
        item['models'][arm]={'threshold':saved['threshold'],'candidates':candidates,'response':scores.tolist(),'original_output_present':saved['output_present']}
        for c in candidates:
            flat.append([r['preview_index'],r['id'],r['filename'],arm,c['rank'],*c['grid'],c['score'],*c['xyxy'],int(c['score']>=saved['threshold'])])
    data.append(item)
before={str(p.relative_to(RUN)):sha(p) for p in sources}
(OUT/'candidates.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
with (OUT/'所有原始候选框.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['image_index','image_id','filename','model','rank','grid_x','grid_y','score','x1','y1','x2','y2','above_original_score_threshold']);w.writerows(flat)

PAGE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>两个模型的全部候选框与定位响应</title>
<style>
*{box-sizing:border-box}body{background:#111820;color:#edf1f5;font:16px system-ui;max-width:1450px;margin:auto;padding:20px}p{line-height:1.7}a{color:#a5d9ff}button,select,input{background:#283d50;color:#fff;border:1px solid #7892aa;border-radius:5px;padding:7px;margin:3px}button{cursor:pointer}article{background:#1b2936;border-radius:10px;padding:14px;margin:25px 0;scroll-margin-top:170px}h2{font-size:20px}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.pane{min-width:0}canvas{width:100%;height:auto;background:#000}label{display:inline-block}.toolbar{position:sticky;top:0;background:#111820f5;z-index:5;border-bottom:1px solid #64788b;padding:8px}.status{font-size:14px;min-height:50px;line-height:1.7}.notice{border-left:4px solid #e2bb5b;padding:10px 15px;background:#26303a}.scroll{max-height:285px;overflow:auto}table{width:100%;font-size:12px;border-collapse:collapse}td,th{padding:6px;border-bottom:1px solid #40556a;text-align:left}tbody tr{cursor:pointer}tbody tr.active{background:#675817}.key{color:#ffe04b}input[type=number]{width:70px}details{margin-top:9px}#loading{padding:30px} @media(max-width:900px){.panels{grid-template-columns:1fr}.toolbar{position:static}}
</style>
<h1>两个模型的全部候选框与定位响应</h1>
<p>这30张真实图，每个模型每图保存了14×14＝196个原始网格候选，共11,760个。现在均可查看。默认显示每图最高分框，<b>不按原阈值隐藏</b>；可切换前5名、全部196个，或逐个点选。</p>
<div class="notice">青色＝已有人工框；黄色＝当前选择的候选；橙色＝其余显示候选。原始网格候选不是196个有效检测：原程序只从中取最高分框，且部分网格缺少直接框回归监督。低排名框可能没有可靠边界意义。</div>
<p>响应图显示的是<b>定位头的目标分数</b>，不是Qwen注意力、推理过程或语义解释。统一0—1色标，不逐图放大低分；分数也不是经过真实数据校准的正确概率。</p>
<div class="toolbar">
<label>显示候选 <select id="top"><option value="1">前1名（全部图片）</option><option value="5">前5名</option><option value="10">前10名</option><option value="20">前20名</option><option value="50">前50名</option><option value="196">全部196个</option></select></label>
<label>显示方式 <select id="mode"><option value="boxes">预测框</option><option value="heat">定位响应＋选中框</option><option value="both">定位响应＋所选数量的框</option></select></label>
<label><input id="human" type="checkbox" checked>显示已有人工框</label>
<label>图片 <select id="subset"><option value="all">全部30张</option><option value="positive">已有人工框的20张</option><option value="negative">旧记录无目标的10张</option></select></label>
<label>跳到 <select id="jump"></select></label>
<div><span id="counts">加载中…</span> · <a href="所有原始候选框.csv">下载全部坐标和分数</a> · <a href="candidates.json">原始候选读出</a></div>
</div>
<div id="loading">正在读取保存的候选框…</div><main id="cards"></main>
<script>
let rows=[], views=[];const $=id=>document.getElementById(id);
function stroke(ctx,b,color,width=2,dash=[]){ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);ctx.restore()}
function human(ctx,r){if($('human').checked)r.known_boxes.forEach(b=>stroke(ctx,b,'#00e5ff',2))}
function heat(ctx,values){for(let y=0;y<14;y++)for(let x=0;x<14;x++){let v=values[y][x];ctx.fillStyle=`rgba(255,50,0,${.78*v})`;ctx.fillRect(x*440/14,y*440/14,440/14+.5,440/14+.5)}}
function redraw(v){if(!v.img.complete||!v.img.naturalWidth)return;let r=v.row,c=v.original.getContext('2d');c.drawImage(v.img,0,0,440,440);human(c,r);
 for(const arm of ['qwen','mobilenet']){let m=r.models[arm],p=v.arms[arm],ctx=p.canvas.getContext('2d'),rank=p.rank,k=+$('top').value,mode=$('mode').value;ctx.drawImage(v.img,0,0,440,440);if(mode!=='boxes')heat(ctx,m.response);if(mode!=='heat'){ctx.save();ctx.globalAlpha=k>50?.14:.55;for(const b of m.candidates.slice(0,k))if(b.rank!==rank)stroke(ctx,b.xyxy,'#ff8f32',1);ctx.restore()}human(ctx,r);const b=m.candidates[rank-1];stroke(ctx,b.xyxy,'#ffe04b',3,b.score<m.threshold?[8,5]:[]);let str=`选中第${rank}名 · 分数 ${b.score.toFixed(6)} · 原阈值 ${m.threshold.toFixed(2)} · ${b.score<m.threshold?'低于原阈值':'达到原阈值'}`;p.status.textContent=str+`；坐标 [${b.xyxy.map(n=>n.toFixed(1)).join(', ')}]。`;p.input.value=rank;for(const tr of p.body.children)tr.classList.toggle('active',+tr.dataset.rank===rank)}
}
function setrank(v,arm,rank){v.arms[arm].rank=Math.max(1,Math.min(196,Math.round(rank)||1));redraw(v)}
function pane(v,arm,title){let box=document.createElement('div');box.className='pane';box.innerHTML=`<h3>${title}</h3><canvas width="440" height="440"></canvas><div class="status"></div><div><button class="prev">上一名</button><label>第<input type="number" min="1" max="196" value="1">名</label><button class="next">下一名</button></div><details><summary>展开全部196个候选（点击一行看单框）</summary><div class="scroll"><table><thead><tr><th>排名</th><th>分数</th><th>网格</th><th>xyxy</th></tr></thead><tbody></tbody></table></div></details>`;
 let p={canvas:box.querySelector('canvas'),status:box.querySelector('.status'),input:box.querySelector('input'),body:box.querySelector('tbody'),rank:1};v.arms[arm]=p;
 p.body.innerHTML=v.row.models[arm].candidates.map(b=>`<tr data-rank="${b.rank}"><td>${b.rank}</td><td>${b.score.toFixed(6)}</td><td>${b.grid.join(',')}</td><td>${b.xyxy.map(n=>n.toFixed(1)).join(', ')}</td></tr>`).join('');
 p.body.onclick=e=>{let tr=e.target.closest('tr');if(tr)setrank(v,arm,+tr.dataset.rank)};p.input.onchange=()=>setrank(v,arm,+p.input.value);box.querySelector('.prev').onclick=()=>setrank(v,arm,p.rank-1);box.querySelector('.next').onclick=()=>setrank(v,arm,p.rank+1);
 p.canvas.onclick=e=>{let rect=p.canvas.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width*14,y=(e.clientY-rect.top)/rect.height*14;let gx=Math.min(13,Math.max(0,Math.floor(x))),gy=Math.min(13,Math.max(0,Math.floor(y)));let b=v.row.models[arm].candidates.find(b=>b.grid[0]===gx&&b.grid[1]===gy);setrank(v,arm,b.rank)};
 return box;
}
function update(){let n=0;for(const v of views){const s=$('subset').value;let show=s==='all'||(s==='positive'&&v.row.known_boxes.length>0)||(s==='negative'&&!v.row.known_boxes.length);v.article.hidden=!show;if(show){n++;redraw(v)}}$('counts').textContent=`显示 ${n}/30 张；全部60组原始输出已读入。没有新增推理、训练或改变原评估。`}
fetch('candidates.json').then(r=>{if(!r.ok)throw Error(r.status);return r.json()}).then(data=>{rows=data;for(const r of rows){let article=document.createElement('article');article.id='image-'+r.index;article.innerHTML=`<h2>${String(r.index).padStart(2,'0')} · ${r.filename}</h2><p>已有人工框 ${r.known_boxes.length} 个；可能漏标。点击模型图片中的位置，可选择该网格对应的候选框。</p><div class="panels"><div class="pane"><h3>原图＋已有人工框</h3><canvas width="440" height="440"></canvas><p>左右比较时保留相同原图尺寸，不裁剪目标。</p></div></div>`;let v={row:r,article,original:article.querySelector('canvas'),arms:{},img:new Image()};let grid=article.querySelector('.panels');grid.append(pane(v,'qwen','Qwen视觉编码器＋定位头'));grid.append(pane(v,'mobilenet','MobileNet＋定位头'));$('cards').append(article);views.push(v);v.img.onload=()=>redraw(v);v.img.src=r.image;let opt=document.createElement('option');opt.value=r.index;opt.textContent=String(r.index).padStart(2,'0')+' '+r.filename;$('jump').append(opt)}$('loading').remove();update()}).catch(e=>{$('loading').textContent='读取失败：'+e.message});
for(const key of ['top','mode','human','subset'])$(key).onchange=update;$('jump').onchange=()=>{let el=$('image-'+$('jump').value);if(el.hidden){$('subset').value='all';update()}el.scrollIntoView({behavior:'smooth'})};
</script></html>'''
(OUT/'全部候选框对照.html').write_text(PAGE,encoding='utf-8')
assert before=={str(p.relative_to(RUN)):sha(p) for p in sources}
receipt={'output':str(OUT),'images':30,'candidates_per_image_per_model':196,'total_candidates':len(flat),'top1_saved_prediction_checks_passed':top_checks,'source_sha256':before,'new_encoder_forward':0,'new_head_forward':0,'new_optimization':0,'thresholds_and_original_results_changed':False,'scope':'all raw dense grid candidates; not all are valid detections; no semantic correctness assigned','script_sha256':sha(Path(__file__)),'outputs_sha256':{str(p.relative_to(OUT)):sha(p) for p in OUT.iterdir() if p.is_file()}}
(OUT/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(RUN/'review/latest_all_candidates.json').write_text(json.dumps({'output':str(OUT),'page':str(OUT/'全部候选框对照.html')},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:receipt[k] for k in ['output','images','total_candidates','top1_saved_prediction_checks_passed','new_optimization']},ensure_ascii=False))
