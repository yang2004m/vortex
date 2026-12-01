"""CPU-only review of immutable saved predictions. Never imports torch or loads weights."""
from pathlib import Path
import csv, copy, hashlib, itertools, json, math, shutil, statistics, datetime
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent
OLD=PROJECT/'B方案_云端完整消融_20261104/review/32配置同图推理对比_20261105'
INPUT=ROOT/'downloaded_results/verified'
AUDIT=ROOT/'downloaded_results/audit_verified'
OUT=ROOT/'review/100图冻结解冻对照_20261106_0600'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,a):Path(p).write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def prob(x):return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
def median(a):return statistics.median(a) if a else None
def box(r):return r['predictions'][0]['xyxy'] if r['predictions'] else None
def geom(b):return [(b[0]+b[2])/2,(b[1]+b[3])/2,b[2]-b[0],b[3]-b[1],(b[2]-b[0])*(b[3]-b[1])]

def main():
    assert not OUT.exists(),'Existing review retained. Use a new independent output for a revised delivery.'
    audit=read(AUDIT/'audit.json');assert audit['status']=='PASS' and audit['core_updates']==63180 and len(audit['jobs'])==9
    for n,h in audit['files'].items():assert sha(AUDIT/n)==h
    seal=read(INPUT/'export_receipt.json')
    for n,h in seal['sha256'].items():assert sha(INPUT/n)==h
    old=read(OLD/'review_data.json');assert sha(OLD/'review_data.json')==read(OLD/'scope_receipt.json')['review_data_sha256']
    source=read(INPUT/'predictions.json');assert len(source)==18
    plan={x['job']:x for x in read(AUDIT/'run/plan.json')}
    images=copy.deepcopy(old['images']);assert len(images)==100
    # Re-resolve from the user-named directory, then verify the exact saved content hashes.
    dataset=PROJECT.parent/'1';paths=sorted([p for p in dataset.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff')])
    assert len(paths)==100
    local={str(p.relative_to(dataset)):p for p in paths}
    for im in images:
        p=local[im['filename']];assert sha(p)==im['image_sha256']
        assert Image.open(p).size==(440,440);im['original_path']=str(p.resolve())
    keys={im['key']:im for im in images}
    OUT.mkdir(parents=True);(OUT/'compact_outputs').mkdir();(OUT/'state').mkdir()
    models=copy.deepcopy(old['models_data'])
    oldgrids=np.load(OLD/'compact_outputs/compact_heatmaps.npz',allow_pickle=False)['objectness_uint8']
    grids=[];patterns=[];allnew=np.load(INPUT/'heatmaps.npz',allow_pickle=False)
    yy,xx=np.mgrid[:14,:14];valid=((xx-6.5)**2+(yy-6.5)**2<6.9**2)
    for mi,m in enumerate(models):
        m.update(has_pattern=False,phase='final',origin='历史96次',classifier_trained=bool(m['classifier_trained']))
        if m['id']=='B11':m['title']='旧B组 · 冻结Qwen（历史参照）'
        for ri,r in enumerate(m['records']):
            assert r['key'] in keys and len(r['predictions'])<=1
        ordered={r['key']:r for r in m['records']};g=[]
        for ri,im in enumerate(images):
            r=ordered[im['key']];oi,oj=r['heat_grid_index'];g.append(oldgrids[oi,oj]);r['heat_grid_index']=[mi,ri]
        m['records']=[ordered[im['key']] for im in images]
        grids.append(np.array(g));patterns.append(np.zeros((100,14,14),dtype=np.uint8))
    for si,m0 in enumerate(source):
        rows=[r for r in m0['records'] if r['domain']=='target'];assert len(rows)==100
        for r in rows:assert r['image_sha256']==keys[r['key']]['image_sha256']
        if m0['phase']!='final':continue
        m=copy.deepcopy(m0);mi=len(models);cfg=copy.deepcopy(plan[m['job']]['task'])
        cfg.update(vision_mode=m['id'],vision_lr=plan[m['job']]['vision_lr'],merger_lr=plan[m['job']]['merger_lr'])
        m.update(config=cfg,classifier_trained=True,category='core9',has_pattern=True,origin='本次核心9次',title={'U0':'冻结Qwen视觉编码器','U3':'解冻末4层＋主merger','U6':'解冻全部有效视觉路径'}[m['id']])
        ordered={r['key']:(i,r) for i,r in enumerate(m0['records'])};g=[];pg=[];records=[]
        for ri,im in enumerate(images):
            oi,r=ordered[im['key']];r=copy.deepcopy(r);assert r['image_sha256']==im['image_sha256'];assert len(r['predictions'])<=1
            for pr in r['predictions']:
                b=pr['xyxy'];assert len(b)==4 and all(math.isfinite(v) for v in b) and 0<=b[0]<b[2]<=440 and 0<=b[1]<b[3]<=440
                assert pr['score']>=.3 and valid.flat[pr['grid_index']]
            # Apply the identical circular valid-token mask used by the official saved heat overlays.
            g.append(allnew['objectness'][si,oi]*valid);pg.append(allnew['P'][si,oi]*valid)
            r['heat_grid_index']=[mi,ri];records.append(r)
        m['records']=records;models.append(m);grids.append(g);patterns.append(pg)
    assert len(models)==105 and len({m['job'] for m in models})==105
    data=dict(images=images,models_data=models,dataset_path=str(dataset.resolve()),configurations=35,models=105,seeds=[26,27,28],image_rows=100,prediction_rows=10500,
              phase='fixed final; no best-weight selection',scope_note='Same 100 originals matched by SHA256. All 9 core runs shown. Existing 96 historical models retained.',new_model_forwards=0,new_optimizer_updates=0)
    save(OUT/'review_data.json',data)
    np.savez_compressed(OUT/'compact_outputs/compact_heatmaps.npz',objectness_uint8=np.array(grids,dtype=np.uint8),P_uint8=np.array(patterns,dtype=np.uint8))
    save(OUT/'scope_receipt.json',dict(status='PASS',images=100,models=105,new_models=9,historical_models=96,predictions=10500,review_data_sha256=sha(OUT/'review_data.json'),new_inference_forwards=0,new_optimizer_updates=0,
        input_archive_sha256=sha(ROOT/'downloaded_results/results_compact.tar.gz'),audit_archive_sha256=sha(ROOT/'downloaded_results/audit_bundle.tar.gz'),heatmap_display='uint8 absolute 0..1; circular valid token mask; bilinear; turbo; .55 original + .45 color',
        old_P_not_downloaded=True,model_results_are_not_human_annotations=True,source_seals_unchanged=True,core_formal_updates=63180,new_formal_updates=56160,
        raw_full_precision_remote='/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105/run/<job>/final/raw; reused U0_seed26 at /root/autodl-tmp/qwen_unfreeze_20261105/run/U0_seed26/final/raw'))
    # Reuse the already-tested human review store with a separate blank state directory.
    server=(OLD/'review_server.py').read_text(encoding='utf-8')
    server=server.replace('def heat(self,job,key):','def heat(self,job,key,kind="objectness"):')
    server=server.replace("self.heat_array=np.load(self.root/'compact_outputs/compact_heatmaps.npz',allow_pickle=False)['objectness_uint8']", "self.heat_array=np.load(self.root/'compact_outputs/compact_heatmaps.npz',allow_pickle=False)")
    server=server.replace('grid=self.heat_array[mi,ri]', 'grid=self.heat_array["P_uint8" if kind=="P" else "objectness_uint8"][mi,ri]')
    needle="                if path.startswith('/heat/'):"
    server=server.replace(needle,"                if path.startswith('/pattern/'):\n                    parts=path.split('/');assert len(parts)==4;job,key=parts[2:];assert store.models[job].get('has_pattern');return self.send(store.heat(job,key,'P'),kind='image/jpeg')\n"+needle)
    assert server!=(OLD/'review_server.py').read_text(encoding='utf-8')
    (OUT/'review_server.py').write_text(server,encoding='utf-8')
    launcher=(OLD/'launch_review.py').read_text(encoding='utf-8').replace('range(8075,8095)','range(8076,8100)').replace('models=96','models=105')
    (OUT/'launch_review.py').write_text(launcher,encoding='utf-8')
    html=(OLD/'index.html').read_text(encoding='utf-8')
    html=html.replace('100张真实极光 · 32配置同图审核','100张真实极光 · 冻结与解冻对照')
    html=html.replace('真实极光同图对比与最终框审核','冻结与解冻 · 100张真实图同图对照')
    html=html.replace('classification\\1 · 100张原图 · 32种配置 × 3个种子 = 96个模型 · 复用9,600条已保存预测','classification\\1 · 100张原图 · 本次9模型＋历史96模型 · 默认同种子：旧B11 / U0 / U3 / U6')
    html=html.replace('</header>\n<nav>', '</header><div style="padding:8px 22px;background:#edf5fa">9/9已完成 · 05:21结束 · <a href="report.html" target="_blank">查看统计与分析</a> · 分类概率与定位分独立；空框保留。历史B11仅作参照，主要冻结/解冻对照为U0/U3/U6。</div>\n<nav>',1)
    # Serve the static report through the existing handler's explicit allow-list.
    server=(OUT/'review_server.py').read_text(encoding='utf-8').replace("                if path in ('/','/index.html'):","                if path=='/report.html':return self.file(store.root/'report.html')\n                if path in ('/','/index.html'):")
    (OUT/'review_server.py').write_text(server,encoding='utf-8')
    html=html.replace('<option value="heat">Objectness热图＋预测框</option>','<option value="heat">Objectness热图＋预测框</option><option value="pattern">P结构热图＋预测框（本次9模型）</option>')
    html=html.replace('全部32配置','全部35配置').replace('核心6配置','主要4配置')
    html=html.replace('每张卡片显示该模型自己的分类与定位结果。','默认显示旧B11和本次U0/U3/U6；可切换种子或显示全部历史配置。每张卡片显示该模型自己的分类与定位结果。')
    html=html.replace("mode==='heat'?'/heat/'+m.job+'/'+key:'/image/'+key", "mode==='heat'?'/heat/'+m.job+'/'+key:(mode==='pattern'&&m.has_pattern?'/pattern/'+m.job+'/'+key:'/image/'+key)")
    html=html.replace('bbox(ctx,row.predictions[0]?.xyxy)}catch(e)', "bbox(ctx,row.predictions[0]?.xyxy);if(mode==='pattern'&&!m.has_pattern){ctx.fillStyle='#fff';ctx.fillRect(0,0,440,25);ctx.fillStyle='#333';ctx.font='14px sans-serif';ctx.fillText('旧结果P未下载：这里显示原图＋框',8,18)}}catch(e)")
    html=html.replace("which==='core'&&m.category==='core'", "which==='core'&&['B11','U0','U3','U6'].includes(m.id)")
    html=html.replace('input.checked=true;input.onchange',"input.checked=['B11','U0','U3','U6'].includes(m.id);input.onchange")
    html=html.replace('selected=new Set(unique.map(m=>m.id))',"selected=new Set(['B11','U0','U3','U6'])")
    # Late image loads must not paint a different image into the current card or zoom canvas.
    html=html.replace("ctx.drawImage(im,0,0,440,440);bbox(ctx,row.predictions[0]?.xyxy)","if(key!==current.key)return;ctx.drawImage(im,0,0,440,440);bbox(ctx,row.predictions[0]?.xyxy)")
    (OUT/'index.html').write_text(html,encoding='utf-8')
    (OUT/'打开对照页面.ps1').write_text("& 'D:/CodexEnvs/classification/python.exe' -B -X utf8 (Join-Path $PSScriptRoot 'launch_review.py')\n",encoding='utf-8-sig')
    # All predictions are exported, including empty outputs. No ground-truth localization metric is computed.
    with (OUT/'全部10500条预测.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['filename','image_sha256','job','origin','classifier_trained','predicted_class','p_vortex','classification_logit','box_present','objectness_score','x1','y1','x2','y2'])
        for m in models:
            for r in m['records']:
                pr=r['predictions'];logit=r['classification_logit'];w.writerow([keys[r['key']]['filename'],keys[r['key']]['image_sha256'],m['job'],m['origin'],m['classifier_trained'],int(logit>=0) if m['classifier_trained'] else '',prob(logit) if m['classifier_trained'] else '',logit,bool(pr),pr[0]['score'] if pr else '',*(pr[0]['xyxy'] if pr else ['']*4)])
    save(OUT/'合成阶段与最终阶段原始预测.json',source)
    select=[m for m in models if m['id'] in ['B11','U0','U3','U6']]
    perjob=[];lookup={m['job']:{r['key']:r for r in m['records']} for m in select}
    for m in select:
        rows=m['records'];gg=[geom(box(r)) for r in rows if box(r)];sc=[r['predictions'][0]['score'] for r in rows if box(r)]
        perjob.append(dict(job=m['job'],id=m['id'],seed=m['seed'],images=100,predicted_vortex=sum(r['classification_logit']>=0 for r in rows),predicted_nonvortex=sum(r['classification_logit']<0 for r in rows),boxes=len(gg),empty_boxes=100-len(gg),median_objectness=median(sc),median_box_area_fraction=median([g[4]/440**2 for g in gg]),median_width_pixels=median([g[2] for g in gg]),median_height_pixels=median([g[3] for g in gg]),class_negative_but_box=sum(r['classification_logit']<0 and bool(box(r)) for r in rows),class_positive_but_empty=sum(r['classification_logit']>=0 and not box(r) for r in rows)))
    consistency=[]
    for mode in ['B11','U0','U3','U6']:
        rows=[lookup[f'{mode}_seed{s}'] for s in (26,27,28)];unanimous=pres=0;spreads=[];cvs=[]
        for key in keys:
            rr=[x[key] for x in rows];unanimous+=len({r['classification_logit']>=0 for r in rr})==1;pres+=len({bool(box(r)) for r in rr})==1
            if all(box(r) for r in rr):
                gs=[geom(box(r)) for r in rr];spreads.append(max(math.hypot(a[0]-b[0],a[1]-b[1]) for a,b in itertools.combinations(gs,2)));areas=[g[4] for g in gs];cvs.append(statistics.pstdev(areas)/statistics.mean(areas))
        consistency.append(dict(id=mode,class_unanimous=unanimous,box_presence_unanimous=pres,all_three_box_images=len(spreads),median_max_center_separation_pixels=median(spreads),median_area_cv=median(cvs)))
    pairs=[];changes=[]
    for s in (26,27,28):
        for mode in ['B11','U3','U6']:
            a=lookup[f'U0_seed{s}'];b=lookup[f'{mode}_seed{s}'];dist=[];ratios=[];flips=empties=0
            for key in keys:
                x,y=a[key],b[key];flip=(x['classification_logit']>=0)!=(y['classification_logit']>=0);flips+=flip;empties+=bool(box(x))!=bool(box(y));dx=ar=None
                if box(x) and box(y):
                    gx,gy=geom(box(x)),geom(box(y));dx=math.hypot(gx[0]-gy[0],gx[1]-gy[1]);ar=gy[4]/gx[4];dist.append(dx);ratios.append(ar)
                changes.append(dict(filename=keys[key]['filename'],image_key=key,reference=f'U0_seed{s}',comparison=f'{mode}_seed{s}',class_changed=flip,box_presence_changed=bool(box(x))!=bool(box(y)),center_distance_pixels=dx,area_ratio=ar))
            pairs.append(dict(reference=f'U0_seed{s}',comparison=f'{mode}_seed{s}',class_changes=flips,box_presence_changes=empties,both_boxes=len(dist),median_center_distance_pixels=median(dist),median_area_ratio=median(ratios)))
    stat=dict(per_job=perjob,seed_consistency=consistency,paired_changes=pairs,per_image_changes=changes,localization_accuracy_computed=False,note='Descriptive prediction changes only. No target localization truth is assumed; consistency is not accuracy.')
    save(OUT/'定位与分类描述统计.json',stat)
    from html import escape as esc
    fmt=lambda v:'—' if v is None else f'{v:.3f}'
    report=['# 冻结与解冻：100张真实照片逐图对照','', '9/9正式PASS。8个新worker与调度器退出0；复用U0_seed26原worker退出0。核心63,180次正式更新，其中新增56,160次。新队列从11月5日23:00到11月6日05:21，约6小时21分。旧暂停U1的1,906次不计入本9次。','',
      '比较对象是classification/1内100张440×440原图，逐图SHA完全匹配。展示本次9模型，并保留历史32配置×3种子共96模型可切换。默认同种子旧B11/U0/U3/U6。所有输出来自固定final权重；已保存的预测和热图直接复用，新增模型前向0、优化0。','',
      '## 如何看图','', '运行“打开对照页面.ps1”。可切换图片、种子、原图＋框、Objectness热图、P结构热图。分类P(涡旋)=sigmoid(classification_logit)，≥0.5为涡旋；它与定位objectness分数独立。框使用原图连续xyxy、固定0.3阈值、first-valid单框，保留空框。旧96模型此包只含Objectness图，切换P时旧模型明确显示“P未下载”；本次9模型有Objectness和P两种图。固定绝对0..1色标，没有逐图拉伸。','',
      '左侧是原图与人工审核草稿，右侧是模型各自输出。新审核目录初始为空；只在用户明确保存后写入新目录，不读取或覆盖旧人工选择，不自动将模型框写成真值。','',
      '## 每个模型在100张图上的输出（不是准确率）','', '|模型|判涡旋|判非涡旋|有框|空框|框面积中位数/全图|定位分中位数|','|---|---:|---:|---:|---:|---:|---:|']
    table=[]
    for r in perjob:
        vals=[r['job'],r['predicted_vortex'],r['predicted_nonvortex'],r['boxes'],r['empty_boxes'],fmt(r['median_box_area_fraction']),fmt(r['median_objectness'])];report.append('|'+ '|'.join(map(str,vals))+'|');table.append(vals)
    report+=['','## 三种子是否稳定（稳定不代表框正确）','','|配置|分类三种子一致/100|有无框一致/100|三者均有框的图数|最大中心差的中位数/像素|面积变异系数中位数|','|---|---:|---:|---:|---:|---:|']
    for r in consistency:report.append('|'+ '|'.join(map(str,[r['id'],r['class_unanimous'],r['box_presence_unanimous'],r['all_three_box_images'],fmt(r['median_max_center_separation_pixels']),fmt(r['median_area_cv'])]))+'|')
    report+=['','## 同种子相对U0的变化','','|参照|比较|分类改变/100|有无框改变/100|同时有框数|中心位移中位数/像素|面积比中位数|','|---|---|---:|---:|---:|---:|---:|']
    for r in pairs:report.append('|'+ '|'.join(map(str,[r['reference'],r['comparison'],r['class_changes'],r['box_presence_changes'],r['both_boxes'],fmt(r['median_center_distance_pixels']),fmt(r['median_area_ratio'])]))+'|')
    report+=['','## 解释边界','','1. 当前100张图没有已核实完整定位真值，因此不报告真实定位F1/IoU，也不把“预测涡旋比例”“有框比例”称为准确率。中心/面积变化说明模型行为改变，不能证明改进；图像级分类分与objectness均未校准。',
      '2. 核心冻结/解冻比较看U0/U3/U6及全部三个种子。历史B11是参考，使用历史缓存/精度和训练执行；不能把它与新解冻模型的差异全部归因于解冻。U0_seed26是已完成旧执行结果复用，其余8次使用经过BF16特征/损失/梯度容差验收的加速执行，不声称位级相同。',
      f"3. 100张中有{sum(bool(r.get('frame_name_training_overlap')) for r in images)}张记录了训练帧名重叠，不能将本页当独立泛化测试。标记仅反映原清单关系。真实训练仍只用图像级标签，合成框与曲线掩膜用于预训练及合成回放；未使用真实框训练。",
      '4. 若某种子分类、空框或尺寸表现异常，应保留并与其余种子对照，不能只挑最好看的种子。更大/更亮/更高分不自动等于更正确。人工审核应依目标结构和范围进行。',
      '5. 网页热图是压缩uint8展示；完整float热图、框候选张量及权重保留远程原run。全部JSON预测框保持原始浮点数；CSV保留空输出。数据、代码、配置和结果SHA见技术收据。','',
      '## 原始结果与文件','','- 全部10500条预测.csv：历史96＋本次9，原始分类logit和原图框。','- 合成阶段与最终阶段原始预测.json：本次9次两个阶段的177图原始记录。','- 定位与分类描述统计.json：包含逐图变化。','- downloaded_results/audit_verified/audit.json：退出、正式计数、源封存验证和权重SHA。','- 远程原始新结果：/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105/run/<job>/{source,final}/raw。','- 复用U0_seed26：/root/autodl-tmp/qwen_unfreeze_20261105/run/U0_seed26。']
    (OUT/'对照分析报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    # A compact HTML companion generated without changing any metrics.
    htmlreport=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>冻结与解冻对照分析</title><style>body{font:16px/1.7 Arial,"Microsoft YaHei";max-width:1250px;margin:35px auto;padding:15px;color:#243847}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #dae1e6;padding:7px}th{background:#edf5fa}h1{font-size:26px}h2{font-size:21px;margin-top:30px}a{color:#176b91}p{margin:12px 0}</style><a href="/">← 打开100张逐图对照</a>'];in_table=False
    for line in report:
        if line.startswith('|'):
            if line.startswith('|---'):continue
            first=not in_table
            if first:htmlreport.append('<table>');in_table=True
            tag='th' if first else 'td';htmlreport.append('<tr>'+''.join(f'<{tag}>{esc(v)}</{tag}>' for v in line.strip('|').split('|'))+'</tr>')
        else:
            if in_table:htmlreport.append('</table>');in_table=False
            if line.startswith('# '):htmlreport.append('<h1>'+esc(line[2:])+'</h1>')
            elif line.startswith('## '):htmlreport.append('<h2>'+esc(line[3:])+'</h2>')
            elif line:htmlreport.append('<p>'+esc(line)+'</p>')
    if in_table:htmlreport.append('</table>')
    htmlreport.append('</html>');(OUT/'report.html').write_text(''.join(htmlreport),encoding='utf-8')
    print(json.dumps(dict(status='BUILT',root=str(OUT),models=105,images=100,new_forwards=0,new_updates=0,per_job=perjob,seed_consistency=consistency),ensure_ascii=False))

if __name__=='__main__':main()
