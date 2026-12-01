from pathlib import Path
import argparse,csv,html,json,statistics
from .common import read,write,utc

def build(run):
    run=Path(run);suite=read(run/'suite.json');export=read(run/'exports/completion_receipt.json');assert export['status']=='PASS'
    flat=[]
    for r in export['summary']:
        stats=r['statistics'];cl=stats['classification'];loc=stats.get('synthetic_localization',{})
        flat.append(dict(job=r['job'],method=r['method'],seed=r['seed'],stage=r['stage'],dataset=r['dataset'],images=cl['images'],
                         classification_macro_f1=cl['macro_f1'],classification_accuracy=cl['accuracy'],synthetic_localization_f1=loc.get('f1'),
                         synthetic_mean_iou=loc.get('positive_mean_iou'),synthetic_negative_box_rate=loc.get('negative_box_rate')))
    with (run/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    groups=[]
    for method in dict.fromkeys(x['method'] for x in flat):
        for dataset in ['synthetic_test','real_test']:
            rr=[r for r in flat if r['method']==method and r['dataset']==dataset and r['stage']=='final'];row=dict(method=method,dataset=dataset,n=len(rr))
            for key in ['classification_macro_f1','synthetic_localization_f1','synthetic_mean_iou','synthetic_negative_box_rate']:
                vals=[r[key] for r in rr if r[key] is not None];row[key]=dict(mean=statistics.mean(vals),sd=statistics.stdev(vals) if len(vals)>1 else None) if vals else None
            groups.append(row)
    write(run/'seed_summary.json',groups)
    data=[]
    for job in suite['jobs']:
        path=run/'exports'/job['id']/'final/target/predictions.json';rows=read(path)
        data.append(dict(id=job['id'],title=job['config']['title'],rows=rows))
    def pct(v):return '—' if v is None else f'{100*v:.2f}'
    table=''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in [r['job'],r['stage'],r['dataset'],r['images'],pct(r['classification_macro_f1']),pct(r['synthetic_localization_f1'])])+'</tr>' for r in flat)
    payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>多模态定位实验对照</title><style>
body{font:16px system-ui,Arial;margin:24px;color:#223;background:#f5f7fa}h1{font-size:26px}.note{background:#fff3d9;padding:16px;line-height:1.6}table{border-collapse:collapse;background:white}td,th{border-bottom:1px solid #ddd;padding:8px 13px;text-align:left}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}article{background:white;padding:14px;border:1px solid #ddd}img{width:100%;max-width:440px}select,button{padding:8px;margin:8px}p{line-height:1.5}</style>
<h1>Qwen形态文本＋PSAM：固定最终权重对照</h1><p class="note">定位F1仅计算完整合成测试框；真实图只报告已有图像标签的分类指标。100张目标图用于定位输出审查，未提供本次冻结真值时不计算定位F1，也不自动采纳模型框。旧合成仅为指定局部回折/平滑桥接，不能称已验证螺旋识别。当前所有方法均展示，不挑最好种子。</p>
<h2>数值结果（百分数）</h2><table><thead><tr><th>模型</th><th>阶段</th><th>数据</th><th>已知类别数</th><th>分类macro-F1</th><th>合成定位F1</th></tr></thead><tbody>__TABLE__</tbody></table>
<h2>同图定位审查</h2><button id="prev">上一张</button><select id="image"></select><button id="next">下一张</button><select id="view"><option value="objectness_heat">Objectness＋预测框</option><option value="P_heat">辅助P＋预测框</option><option value="image_rel">原图</option></select><main id="grid"></main>
<script>const models=__DATA__;let index=0;const choice=document.getElementById('image'),grid=document.getElementById('grid');const keys=models[0]?.rows.map(x=>x.key)||[];choice.innerHTML=keys.map((x,i)=>`<option value="${i}">${i+1}: ${x}</option>`).join('');function show(){choice.value=index;grid.replaceChildren();for(const m of models){const r=m.rows.find(x=>x.key===keys[index]);if(!r)continue;const a=document.createElement('article'),h=document.createElement('h3'),im=document.createElement('img'),p=document.createElement('p');h.textContent=m.id+' · '+m.title;im.src=r[document.getElementById('view').value];p.textContent=`分类 ${r.classification_prediction} · P(正类)=${r.classification_probability.toFixed(4)} · 框：${r.predictions.length?r.predictions[0].xyxy.map(x=>x.toFixed(1)).join(', '):'空'} · objectness=${r.predictions.length?r.predictions[0].score.toFixed(4):'无有效框'}`;a.append(h,im,p);grid.append(a)}}choice.onchange=()=>{index=Number(choice.value);show()};document.getElementById('prev').onclick=()=>{index=Math.max(0,index-1);show()};document.getElementById('next').onclick=()=>{index=Math.min(keys.length-1,index+1);show()};document.getElementById('view').onchange=show;show();</script></html>'''
    (run/'index.html').write_text(page.replace('__TABLE__',table).replace('__DATA__',payload),encoding='utf-8')
    write(run/'report_receipt.json',dict(status='PASS',utc=utc(),jobs=len(suite['jobs']),target_images=len(data[0]['rows']) if data else 0,metrics='metrics.csv',seed_summary='seed_summary.json',html='index.html',optimizer_updates=0))
    return run/'index.html'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();print(build(a.run))
