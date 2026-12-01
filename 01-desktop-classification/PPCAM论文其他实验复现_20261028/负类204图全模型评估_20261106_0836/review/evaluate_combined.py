"""Verify downloaded inference artifacts, then evaluate100 positives+204 negatives."""
from pathlib import Path
import argparse,collections,csv,hashlib,html,json,math,shutil,statistics,tarfile
from datetime import datetime,timezone
from sklearn.metrics import classification_report,confusion_matrix,f1_score
import numpy as np
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
POS=PROJECT/'Qwen视觉解冻加速_20261105/review/100张人工确认框_F1评估_20261106_082553_355922'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def csvwrite(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ratio(a,b):return a/b if b else 0.
def extract(archive,dest):
    dest.mkdir(exist_ok=False)
    with tarfile.open(archive,'r:*') as t:
        names=set()
        for m in t:
            assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts and m.name not in names
            names.add(m.name);p=dest/m.name;assert p.resolve().is_relative_to(dest.resolve());p.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as source,p.open('xb') as out:shutil.copyfileobj(source,out)
def iou(a,b):
    if a is None or b is None:return 0.
    a=np.array(a);b=np.array(b);inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter
    return float(inter/union) if union>0 else 0.

def evaluate(model,items,split):
    truth=[r['label'] for r in items];pred=[int(r['classification_logit']>=0) for r in items]
    cr=classification_report(truth,pred,labels=[0,1],output_dict=True,zero_division=0)
    tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel().tolist()
    lt=sum(r['localization_tp'] for r in items);lf=sum(r['localization_fp'] for r in items);ln=sum(r['localization_fn'] for r in items)
    positive=[r for r in items if r['label']==1];negative=[r for r in items if r['label']==0]
    boxcount=sum(r['prediction_box'] is not None for r in items)
    assert lt+ln==len(positive) and lt+lf==boxcount
    cls_f1=ratio(2*tp,2*tp+fp+fn);loc_f1=ratio(2*lt,2*lt+lf+ln)
    assert abs(cls_f1-cr['1']['f1-score'])<1e-12
    assert abs(loc_f1-ratio(2*lt,len(positive)+boxcount))<1e-12
    result=dict(scope=split,configuration=model['id'],job=model['job'],seed=model['seed'],classifier_trained=model['classifier_trained'],
        images=len(items),positive_support=len(positive),negative_support=len(negative),
        classification_macro_f1=cr['macro avg']['f1-score'],classification_positive_f1=cls_f1,
        classification_negative_f1=cr['0']['f1-score'],classification_weighted_f1=cr['weighted avg']['f1-score'],
        classification_micro_f1=float(f1_score(truth,pred,labels=[0,1],average='micro',zero_division=0)),
        classification_accuracy=ratio(tp+tn,len(items)),classification_precision=cr['1']['precision'],classification_recall=cr['1']['recall'],
        classification_tn=tn,classification_fp=fp,classification_fn=fn,classification_tp=tp,
        classification_negative_false_positive_rate=ratio(fp,len(negative)),classification_specificity=ratio(tn,len(negative)),
        localization_f1_iou50=loc_f1,localization_precision_iou50=ratio(lt,lt+lf),localization_recall_iou50=ratio(lt,lt+ln),
        localization_tp=lt,localization_fp=lf,localization_fn=ln,
        negative_false_boxes=sum(r['prediction_box'] is not None for r in negative),negative_false_box_rate=ratio(sum(r['prediction_box'] is not None for r in negative),len(negative)),
        positive_empty_boxes=sum(r['prediction_box'] is None for r in positive),
        mean_iou_positives_empty_zero=statistics.mean(r['iou'] for r in positive))
    clsrows=[dict(scope=split,configuration=model['id'],job=model['job'],seed=model['seed'],classifier_trained=model['classifier_trained'],label=int(k),**cr[k]) for k in ('0','1')]
    return result,clsrows

def main(a):
    archive=ROOT/'downloaded/negative_delivery.tar';assert sha(archive)==a.sha
    extract(archive,ROOT/'downloaded/delivery')
    dl=ROOT/'downloaded/delivery'
    assert read(dl/'worker_exit.json')['exit_code']==read(dl/'process_exit.json')['exit_code']==0
    ar=read(dl/'archive_receipt.json');assert sha(dl/'negative_results.tar.gz')==ar['sha256']
    extract(dl/'negative_results.tar.gz',ROOT/'verified_remote')
    remote=ROOT/'verified_remote';receipt=read(remote/'completion_receipt.json');assert receipt['status']=='PASS'
    assert receipt['models']==105 and receipt['negative_prediction_rows']==21420 and receipt['new_optimizer_updates']==0
    assert receipt['new_encoder_forwards']==2184
    for key in ('head','shared_frozen_encoder','own_encoder'):assert receipt['counts'][key+'_images_started']==receipt['counts'][key+'_images_completed']
    assert receipt['counts']['head_images_completed']==23100
    for name,digest in receipt['files_sha256'].items():assert sha(remote/name)==digest,name
    assert sha(ROOT/'negative_manifest.json')==sha(remote/'negative_manifest.json')==receipt['negative_manifest_sha256']
    assert sha(ROOT/'frozen_evaluation_policy.json')==receipt['policy_sha256']
    assert sha(ROOT/'negative_infer.py')==receipt['code_sha256']
    positive_receipt=read(POS/'completion_receipt.json');assert positive_receipt['status']=='PASS'
    for name,digest in positive_receipt['files_sha256'].items():assert sha(POS/name)==digest,name
    out=ROOT/'review';out.mkdir(exist_ok=False);(out/'annotation_snapshot').mkdir();(out/'data/images').mkdir(parents=True)
    for p in (POS/'annotation_snapshot').glob('*.json'):shutil.copyfile(p,out/'annotation_snapshot'/p.name)
    posdata=read(POS/'saved_final_predictions.json');neg=read(ROOT/'negative_manifest.json');negmap={r['key']:r for r in neg}
    images={r['key']:r for r in posdata['images']};ann={r['image_key']:r for p in (out/'annotation_snapshot').glob('*.json') for r in [read(p)]}
    assert len(ann)==len(images)==100 and len(negmap)==204
    assert not {r['image_sha256'] for r in neg}.intersection(r['image_sha256'] for r in images.values())
    for r in neg:
        assert sha(ROOT/r['image'])==r['image_sha256'];shutil.copyfile(ROOT/r['image'],out/'data/images'/Path(r['image']).name)
    allrows=[];subrows=[];perclass=[];perimage=[];gallery=[];models={}
    for m in posdata['models_data']:
        job=m['job'];models[job]=m
        nr=read(remote/'results'/job/'predictions.json');ir=read(remote/'results'/job/'inference_receipt.json')
        assert ir['status']=='PASS' and ir['parity']['status']=='PASS' and ir['classifier_trained']==m['classifier_trained']
        assert len(nr)==204 and {r['key'] for r in nr}==set(negmap)
        items=[]
        for r in m['records']:
            key=r['key'];g=ann[key];pb=r['predictions'];assert len(pb)<=1
            box=pb[0]['xyxy'] if pb else None;ov=iou(g['box'],box);hit=int(box is not None and ov>=.5)
            items.append(dict(key=key,filename=g['filename'],label=1,classification_logit=r['classification_logit'],
                ground_truth_box=g['box'],prediction_box=box,objectness_score=pb[0]['score'] if pb else None,
                iou=ov,localization_tp=hit,localization_fp=int(box is not None)-hit,localization_fn=1-hit,
                known_train_validation_frame_overlap=bool(images[key].get('frame_name_training_overlap'))))
        for r in nr:
            meta=negmap[r['key']];assert r['image_sha256']==meta['image_sha256'];pb=r['predictions'];assert len(pb)<=1
            overlap=any(x['split'] in ('train','validation') for x in meta['frame_identifier_matches_existing_real_data'])
            items.append(dict(key=r['key'],filename=meta['filename'],label=0,classification_logit=r['classification_logit'],
                ground_truth_box=None,prediction_box=pb[0]['xyxy'] if pb else None,objectness_score=pb[0]['score'] if pb else None,
                iou=0.,localization_tp=0,localization_fp=int(bool(pb)),localization_fn=0,
                known_train_validation_frame_overlap=overlap))
        assert len(items)==304
        row,cl=evaluate(m,items,'all304');allrows.append(row);perclass.extend(cl)
        subset=[r for r in items if not r['known_train_validation_frame_overlap']]
        sr,cl=evaluate(m,subset,'exclude_known_train_validation_frame_overlap');subrows.append(sr);perclass.extend(cl)
        for r in items:
            d=dict(configuration=m['id'],job=job,seed=m['seed'],classifier_trained=m['classifier_trained'],**r)
            for field in ('ground_truth_box','prediction_box'):d[field]=json.dumps(d[field])
            perimage.append(d)
        gallery.append(dict(job=job,configuration=m['id'],seed=m['seed'],records=[dict(key=r['key'],classification_logit=r['classification_logit'],predictions=r['predictions']) for r in nr]))
    assert len(allrows)==105 and len(perimage)==31920
    csvwrite(out/'全部105模型_304图指标.csv',allrows);csvwrite(out/'排除已知训练验证帧重叠_105模型.csv',subrows)
    csvwrite(out/'分类逐类指标.csv',perclass);csvwrite(out/'全部31920条逐图评估.csv',perimage)
    save(out/'all_model_metrics.json',allrows);save(out/'overlap_filtered_metrics.json',subrows)
    metrics=['classification_macro_f1','classification_positive_f1','classification_negative_f1','classification_accuracy',
             'classification_negative_false_positive_rate','localization_f1_iou50','negative_false_box_rate','mean_iou_positives_empty_zero']
    def summarize(rows):
        grouped=collections.defaultdict(list)
        for r in rows:grouped[r['configuration']].append(r)
        result=[]
        for key,g in grouped.items():
            assert sorted(r['seed'] for r in g)==[26,27,28]
            r=dict(configuration=key,models=3,classifier_trained=g[0]['classifier_trained'])
            for field in metrics:r[field+'_mean']=statistics.mean(x[field] for x in g);r[field+'_sample_sd']=statistics.stdev(x[field] for x in g)
            result.append(r)
        return sorted(result,key=lambda r:-r['localization_f1_iou50_mean'])
    summary=summarize(allrows);subsummary=summarize(subrows)
    csvwrite(out/'35配置_三种子汇总.csv',summary);csvwrite(out/'35配置_排除已知帧重叠汇总.csv',subsummary)
    save(out/'configuration_summary.json',summary);save(out/'overlap_filtered_configuration_summary.json',subsummary)
    provenance=read(ROOT/'preparation_receipt.json');oldprov=read(POS/'annotation_provenance.json')
    scope=dict(positive_images=100,negative_images=204,all_models=105,all_records=31920,
               overlap_filtered_positive=subrows[0]['positive_support'],overlap_filtered_negative=subrows[0]['negative_support'],
               negative_provenance=provenance,positive_annotation_provenance=oldprov,
               localization='Single primary target; fixed first-valid threshold0.3, IoU>=0.5; no classification gating; every negative box is FP',
               classification='Fixed raw logit>=0, macro labels[0,1] primary with both classes present; per-class/weighted/micro also supplied',
               source_inference_new_updates=0,source_inference_encoder_images=2184,source_inference_head_images=23100,
               source_inference_parity_head_images=1680,new_positive_target_inference=0,
               positive_annotation_bias='98/100 are unedited model-selected boxes; candidate-assisted, not independent blind labels',
               filtered_scope_note='Excludes all recorded positive frame_name_training_overlap and negative frame IDs matching real train/validation; does not establish independent events/dates')
    save(out/'evaluation_scope.json',scope)
    limits=[
        '全部304张含100张人工确认正例和204张用户确认负例。分类主指标改为同时包含0/1两类的宏F1，不能与先前仅正例的正类F1直接比较。',
        '定位仍用原单框解码：objectness阈值0.3、IoU≥0.5，不用图像分类结果挡掉框。正例错位计FP+FN，正例空框计FN，负例每个框计FP。',
        f"负类中67张对应训练帧、8张对应验证帧；附表排除已知重叠后为{subrows[0]['positive_support']}张正例+{subrows[0]['negative_support']}张负例。帧名排查并不等于事件/日期独立性验证。",
        '正例框98张保留了所选模型候选坐标，存在候选来源相关性；定位数值用于本批人工确认目标的一致性评估，不能视作独立盲测成绩。',
        'CLASS0三模型的分类头未训练，分类指标仅作诊断，不纳入训练过分类头的比较结论。',
        '所有模型固定final权重与阈值；本次不训练、不调阈值。旧B11与新U0执行方式不同，其差异不能全部归因于解冻。']
    md=['# 100正例＋204负例：105模型分类与定位F1','',f'统计时间：{datetime.now().astimezone().isoformat()}。35种配置各3种子。','',
        '## 主结果（三种子均值±样本标准差，%）','','|配置|分类宏F1|定位F1@0.5|分类负例误报率|负例出框率|','|---|---:|---:|---:|---:|']
    def fmt(r,k):return f"{r[k+'_mean']*100:.2f} ± {r[k+'_sample_sd']*100:.2f}"
    for r in summary:md.append(f"|{r['configuration']}{'（分类头未训练）' if not r['classifier_trained'] else ''}|{fmt(r,'classification_macro_f1')}|{fmt(r,'localization_f1_iou50')}|{fmt(r,'classification_negative_false_positive_rate')}|{fmt(r,'negative_false_box_rate')}|")
    md+=['','## 口径与限制','']+['- '+x for x in limits]
    md+=['','## 推理与校验','','- 105个模型均与各自原先保存的前16张输出做复核，全部通过预先固定容差。',
         '- 新增编码器逐图前向2184；任务头逐图前向23100，其中1680为旧输出复核、21420为负类推理；开始/完成计数相同。新增优化0。',
         '- 全部来源权重SHA推理前后相同；网络权重未更新；worker和外层进程退出码均为0。',
         '- 原始负类objectness/P/逐格框保存在verified_remote/results/各模型/raw_maps.npz；未丢弃空输出。',
         '- 既有100正例推理、人工标注与先前报告全部保留。此次结果另建目录。']
    (out/'评估报告.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>304图 · 全模型F1</title><style>body{font:16px system-ui;color:#17283b;max-width:1400px;margin:30px auto;padding:0 20px}h1{font-size:27px}.note{background:#fff5d9;padding:15px;line-height:1.7;border-left:4px solid #d29a00}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eef3f8;position:sticky;top:0;cursor:pointer}tr:hover{background:#f4f8fc}a{color:#2462a0}</style>',
          '<h1>100张正例＋204张负例 · 全部105模型</h1><p>35种配置 × 3种子；固定final、固定阈值；定位 IoU≥0.5。</p><div class="note">'+'<br>'.join(html.escape(x) for x in limits)+'</div>',
          '<p><a href="全部105模型_304图指标.csv">105模型完整CSV</a> · <a href="35配置_三种子汇总.csv">35配置CSV</a> · <a href="排除已知训练验证帧重叠_105模型.csv">排除已知帧重叠</a> · <a href="全部31920条逐图评估.csv">31920条逐图记录</a> · <a href="negative_gallery.html">查看204张负类预测</a></p>',
          '<h2>三种子均值 ± 标准差（%）</h2><table><thead><tr><th>配置</th><th>分类宏F1</th><th>定位F1@0.5</th><th>分类负类误报率</th><th>负类出框率</th><th>分类头</th></tr></thead><tbody>']
    for r in summary:
        cells=[r['configuration']]+[fmt(r,k) for k in ('classification_macro_f1','localization_f1_iou50','classification_negative_false_positive_rate','negative_false_box_rate')]+['已训练' if r['classifier_trained'] else '未训练，仅诊断']
        page.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in cells)+'</tr>')
    page+=['</tbody></table><h2>所有105个模型（%）</h2><table><thead><tr>',''.join('<th>'+x+'</th>' for x in ('模型','分类宏F1','定位F1','分类TN/FP/FN/TP','定位TP/FP/FN','负类出框数','分类头')),'</tr></thead><tbody>']
    for r in sorted(allrows,key=lambda r:-r['localization_f1_iou50']):
        cells=[r['job'],f"{100*r['classification_macro_f1']:.2f}",f"{100*r['localization_f1_iou50']:.2f}",'/'.join(str(r['classification_'+k]) for k in ('tn','fp','fn','tp')),'/'.join(str(r['localization_'+k]) for k in ('tp','fp','fn')),str(r['negative_false_boxes']),'已训练' if r['classifier_trained'] else '未训练']
        page.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in cells)+'</tr>')
    page.append('</tbody></table><script>document.querySelectorAll("th").forEach(th=>th.onclick=()=>{const b=th.closest("table").tBodies[0],i=[...th.parentNode.children].indexOf(th);th.asc=!th.asc;[...b.rows].sort((a,c)=>{const x=a.cells[i].innerText,y=c.cells[i].innerText;return(th.asc?1:-1)*(!isNaN(parseFloat(x))&&!isNaN(parseFloat(y))?parseFloat(x)-parseFloat(y):x.localeCompare(y));}).forEach(r=>b.appendChild(r));});</script></html>')
    (out/'index.html').write_text(''.join(page),encoding='utf-8')
    gallery_data=dict(images=[dict(key=r['key'],filename=r['filename'],image='data/images/'+Path(r['image']).name,overlap=any(x['split'] in ('train','validation') for x in r['frame_identifier_matches_existing_real_data'])) for r in neg],models=gallery)
    gallery_html='''<!doctype html><meta charset="utf-8"><title>204张负类预测审查</title><style>body{font:16px system-ui;margin:25px;background:#f2f5f9;color:#182638}header{position:sticky;top:0;background:white;padding:15px;z-index:2;border-radius:8px}select,button{padding:9px;margin:5px}#grid{display:grid;grid-template-columns:repeat(4,minmax(220px,1fr));gap:15px;margin-top:18px}.card{background:white;padding:10px;border-radius:8px}canvas{width:100%;height:auto}.red{color:#bd1822}.green{color:#17613c}</style><header><h2>204张用户确认负类 · 全105模型</h2><p>红框为模型原始输出；分类与定位独立，未用分类结果过滤框。此页不修改标注。</p><select id="model"></select><select id="filter"><option value="all">全部</option><option value="box">有误报框</option><option value="class">分类误报</option><option value="both">分类与框均误报</option></select><button id="prev">上一页</button><button id="next">下一页</button><span id="status"></span></header><div id="grid"></div><script>const D=__DATA__;let page=0;const M=document.getElementById('model'),F=document.getElementById('filter');D.models.forEach(m=>{let o=document.createElement('option');o.value=m.job;o.textContent=m.job;M.appendChild(o)});M.value='U6_seed26';function draw(){const m=D.models.find(x=>x.job===M.value),map=new Map(m.records.map(r=>[r.key,r]));let rows=D.images.filter(im=>{let r=map.get(im.key),b=r.predictions.length>0,c=r.classification_logit>=0;return F.value==='all'||F.value==='box'&&b||F.value==='class'&&c||F.value==='both'&&b&&c});let pages=Math.max(1,Math.ceil(rows.length/24));page=Math.min(page,pages-1);document.getElementById('status').textContent=`匹配${rows.length}/204张，第${page+1}/${pages}页`;let grid=document.getElementById('grid');grid.replaceChildren();rows.slice(page*24,page*24+24).forEach(im=>{let r=map.get(im.key),card=document.createElement('div');card.className='card';let c=document.createElement('canvas');c.width=c.height=440;let name=document.createElement('p');name.textContent=im.filename;let text=document.createElement('p'),p=1/(1+Math.exp(-r.classification_logit));text.className=r.classification_logit>=0?'red':'green';text.textContent=`分类：${r.classification_logit>=0?'误报为正类':'正确负类'}；P(正)=${p.toFixed(4)}；${r.predictions.length?'有框（误报）':'空框'}`;let note=document.createElement('small');note.textContent=im.overlap?'存在已知训练/验证帧名重叠':'';card.append(c,name,text,note);grid.appendChild(card);let image=new Image();image.onload=()=>{let ctx=c.getContext('2d');ctx.drawImage(image,0,0,440,440);r.predictions.forEach(b=>{let a=b.xyxy;ctx.strokeStyle='#ff2525';ctx.lineWidth=3;ctx.strokeRect(a[0],a[1],a[2]-a[0],a[3]-a[1]);});};image.src=im.image;});}M.onchange=F.onchange=()=>{page=0;draw()};document.getElementById('prev').onclick=()=>{page=Math.max(0,page-1);draw()};document.getElementById('next').onclick=()=>{page++;draw()};draw();</script>'''
    (out/'negative_gallery.html').write_text(gallery_html.replace('__DATA__',json.dumps(gallery_data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf-8')
    shutil.copyfile(__file__,out/Path(__file__).name)
    outputs={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
    final=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),positive_images=100,negative_images=204,models=105,records=31920,
               new_optimizer_updates=0,negative_inference_encoder_forwards=2184,negative_inference_head_forwards=23100,
               both_process_exits_zero=True,all_model_parity_passed=True,original_results_and_labels_unchanged=True,
               delivery_archive_sha256=a.sha,files_sha256=outputs)
    save(out/'completion_receipt.json',final)
    print(json.dumps(dict(status='PASS',out=str(out),main=[r for r in summary if r['configuration'] in ('B11','U0','U3','U6')],
                         overlap_filtered=[r for r in subsummary if r['configuration'] in ('B11','U0','U3','U6')]),ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha',required=True);main(p.parse_args())
