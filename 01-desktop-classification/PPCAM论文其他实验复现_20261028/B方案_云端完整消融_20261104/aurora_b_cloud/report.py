import argparse,csv,json,html,os
from pathlib import Path
from common import ROOT,read,write,utc

def build(run):
    run=Path(run);out=run/'review';out.mkdir(exist_ok=True);jobs=read(run/'plan.json');methods=[];summary=[]
    for job in jobs:
        folder=run/job['job'];complete=folder/'completion_receipt.json';tr=folder/'training_receipt.json'
        exitfile=run/'process_exits'/(job['job']+'.json')
        fixture=complete.exists() and read(complete).get('fixture_only',False)
        succeeded=complete.exists() and read(complete)['status']=='PASS'
        status='FIXTURE_PASS' if fixture and succeeded else 'PASS' if succeeded and exitfile.exists() and read(exitfile)['exit_code']==0 else 'FAILED' if (folder/'failure.json').exists() or exitfile.exists() and read(exitfile)['exit_code']!=0 else 'PENDING'
        record=dict(job=job['job'],config=job['id'],seed=job['seed'],category=job['category'],title=job['title'],status=status,fixture_only=fixture)
        if tr.exists():
            train=read(tr);record.update(updates=train['counts'].get('optimizer_updates',0),seconds=train['seconds'],
                synthetic_head_images=train['counts'].get('synthetic_head_images',0),real_head_images=train['counts'].get('real_head_images',0))
        if (folder/'initialization.json').exists():record['trainable_parameters']=read(folder/'initialization.json')['trainable_parameters']
        if (folder/'history.json').exists():
            hs=read(folder/'history.json');last=hs[-1]
            record.update(final_phase=last['phase'],final_epoch=last['epoch'],validation_domain='synthetic' if last['phase']=='source' else 'real',classification_accuracy=last['validation']['classification_accuracy'])
            sy=last['synthetic_diagnostic'] or (last['validation'] if last['phase']=='source' else None)
            if sy:record.update(synthetic_positive_mean_iou=sy['synthetic_positive_mean_iou'],synthetic_positive_recall_iou05=sy['synthetic_positive_recall_iou05'])
        summary.append(record)
        for stage in ['final','source']:
            p=folder/stage/'predictions.json'
            if not p.exists():continue
            items=read(p)
            for r in items:
                r['image']=os.path.relpath(ROOT/r['image'],out).replace('\\','/')
                r['heat']=os.path.relpath(folder/stage/r['heat'],out).replace('\\','/')
            methods.append(dict(id=job['job']+'_'+stage,title=job['title']+f' / seed{job["seed"]} / '+stage,
                config=job['id'],seed=job['seed'],stage=stage,records=items))
    write(out/'summary.json',summary)
    curves=[]
    for job in jobs:
        f=run/job['job']/'history.json'
        if f.exists():
            for h in read(f):curves.append(dict(job=job['job'],phase=h['phase'],epoch=h['epoch'],training_loss=h['training_loss'],
                learning_rate=h['learning_rate'],classification_accuracy=h['validation']['classification_accuracy'],
                validation_domain='synthetic' if h['phase']=='source' else 'real',
                synthetic_positive_mean_iou=(h['synthetic_diagnostic'] or (h['validation'] if h['phase']=='source' else {})).get('synthetic_positive_mean_iou')))
    write(out/'curves.json',curves)
    if curves:
        with (out/'curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    fields=sorted(set().union(*(r.keys() for r in summary)))
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
    (out/'data.js').write_text('window.DATA='+json.dumps(dict(methods=methods,summary=summary),ensure_ascii=False)+';',encoding='utf-8')
    (out/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>B方案云端消融结果</title>
<style>body{font:15px/1.7 system-ui;margin:22px;background:#f4f6fa;color:#213548}header,section{background:white;padding:18px;border-radius:10px;margin:15px 0}label{display:inline-block;margin:6px 12px}select,button{padding:7px}#gallery{overflow:auto}.case{display:flex;gap:12px;margin:16px 0;align-items:start}.card{width:330px;flex-shrink:0;background:white;padding:12px;border-radius:8px}canvas,img{width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:6px 12px;border:1px solid #d5dce5}small{color:#666}</style>
<header><h1>B方案完整消融：运行记录与定位对比</h1><p>主热图为绝对objectness中心候选分数；不等于完整目标分割。每图至多一框，允许空输出。真实定位F1/IoU未计算。合成定位指标与真实分类指标分列。</p><p>source为本次合成阶段结束；final为本配置规定的最终阶段。框头未受坐标监督等诊断配置请按配置说明解释。</p><a href="summary.csv">下载配置结果CSV</a> · <a href="summary.json">原始汇总</a><div id="status"></div></header>
<section><h2>选择对照</h2><div id="methods"></div>图片范围：<select id="domain"><option value="target">原100张展示图（含来源重叠）</option><option value="real">保留77张真实图（无完整定位标注）</option></select> 显示：<select id="view"><option value="box">原图与预测框</option><option value="heat">热图与预测框</option></select> <button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></section><div id="gallery"></div>
<script src="data.js"></script><script>
let current=0;const methods=DATA.methods;const chosen=new Set(methods.filter(m=>m.seed===26&&m.stage==='final'&&['B11','B00','B10','B01'].includes(m.config)).map(m=>m.id));
document.getElementById('status').textContent='完整完成 '+DATA.summary.filter(x=>x.status==='PASS').length+' / '+DATA.summary.length+' 配置运行；未完成项不会伪装为结果。';
methods.forEach(m=>{let l=document.createElement('label'),i=document.createElement('input');i.type='checkbox';i.checked=chosen.has(m.id);i.onchange=()=>{i.checked?chosen.add(m.id):chosen.delete(m.id);render()};l.append(i,document.createTextNode(m.title));document.getElementById('methods').append(l)});
function card(title,rec,original=false){let d=document.createElement('div');d.className='card';let h=document.createElement('b');h.textContent=title;d.append(h);let cv=document.createElement('canvas');cv.width=cv.height=440;d.append(cv);let im=new Image();im.onload=()=>{let c=cv.getContext('2d');c.drawImage(im,0,0,440,440);if(!original){c.strokeStyle='#ffb000';c.lineWidth=3;rec.predictions.forEach(b=>{let [x,y,x2,y2]=b.xyxy;c.strokeRect(x,y,x2-x,y2-y)})}};im.src=original||document.getElementById('view').value==='box'?rec.image:rec.heat;let p=document.createElement('small');p.textContent=original?'原图':rec.predictions.length?'score='+rec.predictions[0].score.toFixed(4)+' / '+rec.predictions[0].xyxy.map(x=>x.toFixed(1)).join(','):'空输出';d.append(p);return d}
function render(){let g=document.getElementById('gallery');g.innerHTML='';let ms=methods.filter(m=>chosen.has(m.id));if(!ms.length)return;let rows=ms[0].records.filter(r=>r.domain===document.getElementById('domain').value);current=Math.max(0,Math.min(current,Math.ceil(rows.length/5)-1));document.getElementById('page').textContent=' '+(current+1)+' / '+Math.ceil(rows.length/5)+' ';rows.slice(current*5,current*5+5).forEach(r=>{let title=document.createElement('h3');title.textContent=r.id+(r.frame_name_training_overlap?' · 训练同帧名其他版本':'');g.append(title);let row=document.createElement('div');row.className='case';row.append(card('原图',r,true));ms.forEach(m=>{let rr=m.records.find(x=>x.key===r.key);if(rr)row.append(card(m.title,rr))});g.append(row)})}
document.getElementById('prev').onclick=()=>{current--;render()};document.getElementById('next').onclick=()=>{current++;render()};['domain','view'].forEach(id=>document.getElementById(id).onchange=()=>{current=0;render()});render();
</script>''',encoding='utf-8')
    print('REPORT',out/'index.html',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);build(p.parse_args().run)
