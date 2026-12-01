"""Display saved highest-score candidates, including below-threshold ones; CPU only."""
from pathlib import Path
import json, hashlib, html, datetime
from PIL import Image, ImageDraw, ImageFont

RUN = Path(__file__).resolve().parents[1]
SOURCE = RUN / 'real_small_validation_20261102_144533'
OUT = SOURCE / ('low_score_view_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
OUT.mkdir(exist_ok=False)
(OUT / 'images').mkdir()
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 14)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dashed(draw, box, color):
    x1,y1,x2,y2 = [round(v) for v in box]
    for x in range(x1, x2, 13):
        draw.line((x,y1,min(x+7,x2),y1), fill=color, width=3)
        draw.line((x,y2,min(x+7,x2),y2), fill=color, width=3)
    for y in range(y1, y2, 13):
        draw.line((x1,y,x1,min(y+7,y2)), fill=color, width=3)
        draw.line((x2,y,x2,min(y+7,y2)), fill=color, width=3)

manifest = read(SOURCE / 'selection_manifest.json')['records']
pred = {a: {r['id']:r for r in read(SOURCE / f'predictions_{a}.json')} for a in ['qwen','mobilenet']}
source_paths = [SOURCE/'selection_manifest.json', SOURCE/'predictions_qwen.json', SOURCE/'predictions_mobilenet.json']
before = {str(p.relative_to(RUN)):sha(p) for p in source_paths}
cards, records, previews = [], [], []
counts = {a:0 for a in pred}
for r in manifest:
    path = SOURCE/r['input_copy']
    assert sha(path) == r['sha256']
    image = Image.open(path).convert('RGB')
    assert image.size == (440,440)
    known = image.copy()
    d = ImageDraw.Draw(known)
    for box in r['known_boxes']:
        d.rectangle(box, outline='#00e5ff', width=3)
    base_name = f"{r['preview_index']:02d}_{r['id']}"
    original_name = f'images/{base_name}_human.png'
    known.save(OUT/original_name)
    panels = [(known, '原图＋已有人工框')]
    figures = [f'<figure><a href="{original_name}" target="_blank"><img loading="lazy" src="{original_name}" width="440" height="440"></a><figcaption>原图＋已有人工框（青色）</figcaption></figure>']
    row = {'id':r['id'],'index':r['preview_index'],'filename':r['filename'],'known_boxes':r['known_boxes'],'models':{}}
    any_low = False
    for arm, title in [('qwen','Qwen'),('mobilenet','MobileNet')]:
        p = pred[arm][r['id']]
        assert p['image_sha256'] == r['sha256'] and p['known_boxes'] == r['known_boxes']
        c = p['candidate']; low = c['score'] < p['threshold']
        assert low == (not p['output_present'])
        counts[arm] += int(low); any_low |= low
        display = known.copy(); draw = ImageDraw.Draw(display)
        if low:
            dashed(draw,c['xyxy'],'#ffe04b')
        else:
            draw.rectangle(c['xyxy'],outline='#ff8f32',width=3)
        name = f'images/{base_name}_{arm}.png'
        display.save(OUT/name)
        label = f"{title} 分数 {c['score']:.4f} / 阈值 {p['threshold']:.2f}"
        status = '低于阈值：原评估未输出；此处显示候选' if low else '达到阈值：原评估已输出'
        figures.append(f'<figure><a href="{name}" target="_blank"><img loading="lazy" src="{name}" width="440" height="440"></a><figcaption><b>{label}</b><br>{status}</figcaption></figure>')
        panels.append((display,label + (' 低分' if low else ' 已输出')))
        row['models'][arm] = {'candidate':c,'original_threshold':p['threshold'],'below_threshold':low,'display':name}
    row['any_low'] = any_low
    records.append(row)
    cards.append(f'<article data-low="{int(any_low)}" data-positive="{int(bool(r["known_boxes"]))}"><h2>{r["preview_index"]:02d} · {html.escape(r["filename"])}</h2><p>已有人工框 {len(r["known_boxes"])} 个；可能存在漏标。点击图片可看原尺寸。</p><div class="panels">'+''.join(figures)+'</div></article>')
    if any_low and len(previews)<3:
        previews.append((r,panels))

sheet = Image.new('RGB',(1320,80+len(previews)*490),(17,24,32))
draw = ImageDraw.Draw(sheet)
draw.text((12,8),'低分候选框预览：青色＝已有人工框；黄色虚线＝被阈值过滤的最高分候选',font=font,fill='white')
draw.text((12,37),'仅重新绘制已保存的预测；没有降低正式阈值、没有重新推理或训练。',font=small,fill='white')
for j,(r,panels) in enumerate(previews):
    for k,(im,label) in enumerate(panels):
        x=k*440; y=80+j*490
        sheet.paste(im,(x,y)); draw.text((x+5,y+444),f"{r['preview_index']:02d} {label}",font=small,fill='white')
sheet.save(OUT/'低分框预览.png')
css = 'body{background:#111820;color:#edf1f5;font:17px system-ui;max-width:1420px;margin:auto;padding:22px}p{line-height:1.65}article{background:#1c2834;padding:16px;margin:24px 0;border-radius:10px}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto}figcaption{line-height:1.6;padding:9px 0}button,a{color:#a5d9ff}button{background:#293e50;border:1px solid #7192ab;padding:10px;margin:5px;cursor:pointer}.toolbar{position:sticky;top:0;background:#111820;padding:10px;z-index:1}h2{font-size:19px}@media(max-width:850px){.panels{grid-template-columns:1fr}}'
js = "function filter(mode){let n=0;document.querySelectorAll('article').forEach(a=>{let ok=mode==='all'||(mode==='low'&&a.dataset.low==='1')||(mode==='positive'&&a.dataset.low==='1'&&a.dataset.positive==='1');a.hidden=!ok;if(ok)n++});document.getElementById('count').textContent='显示 '+n+' 张';}filter('low');"
page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实30张：低分候选框</title><style>'+css+'</style><h1>真实30张：低分候选框</h1><p><b>黄色虚线</b>：低于原阈值的最高分候选，原评估未输出。<b>橙色实线</b>：原评估已输出。<b>青色</b>：已有人工框。</p><p>每个模型每张图仅展示一个最高分候选，不是所有网格候选。分数未经真实数据概率校准，不能直接理解为正确概率。原阈值：Qwen 0.35、MobileNet 0.20。</p><p>Qwen低分候选 '+str(counts['qwen'])+'/30；MobileNet低分候选 '+str(counts['mobilenet'])+'/30。仅使用已经保存的结果重新绘图，没有新增前向或优化，没有改变原评估、阈值或F1。</p><div class="toolbar"><button onclick="filter(\'low\')">有低分框的图片</button><button onclick="filter(\'positive\')">只看有人工框的低分图片</button><button onclick="filter(\'all\')">全部30张</button><span id="count"></span></div>'+''.join(cards)+'<script>'+js+'</script></html>'
(OUT/'低分候选框.html').write_text(page,encoding='utf-8')
(OUT/'candidates.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
assert before == {str(p.relative_to(RUN)):sha(p) for p in source_paths}
receipt = {'output':str(OUT),'source_sha256':before,'images':len(records),'below_threshold_counts':counts,'new_forward':0,'new_optimization':0,'original_thresholds_changed':False,'scope':'saved top candidate per image per model; below-threshold candidates are diagnostic only','script_sha256':sha(Path(__file__)),'outputs_sha256':{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}}
(OUT/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
(RUN/'review/latest_low_score_view.json').write_text(json.dumps({'output':str(OUT),'page':str(OUT/'低分候选框.html')},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'output':str(OUT),'counts':counts,'new_forward':0,'new_optimization':0},ensure_ascii=False))
