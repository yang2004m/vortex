from pathlib import Path
import collections,csv,html,json,os,shutil
ROOT=Path(__file__).resolve().parent;DATA=ROOT/'remote_results';NEW=DATA/'new_probes';HIST=DATA/'historical/predict_boxes_all_schemes';ASSETS=ROOT/'report_assets';ASSETS.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def csvrows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))
def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
def f(x):return f'{float(x):.4f}'
def asset(path):
    p=str(path)
    if '/new_probes/' in p:local=NEW/p.split('/new_probes/',1)[1]
    elif '/aurora_audit_20261118/' in p:local=ROOT.parent/'qwen8b_audit_similarity_20261118'/p.split('/aurora_audit_20261118/',1)[1]
    else:local=Path(path)
    assert local.is_file(),local
    return os.path.relpath(local,ROOT).replace('\\','/')
summary=csvrows(HIST/'results/summary.csv');frozen=read(HIST/'results/frozen_baseline.json');summary.append(dict(scheme='Frozen-Qwen3VL-2B',**frozen))
conditions={'AuroraAlign':'双适配器 A6；原权重重新推理','AuroraAlign-CDG':'候选差分 R2/T4；本次有数值/排序漂移','AuroraAlign-CSDM':'公共子空间＋谱 D2；补齐15个折/种子权重后复核','AuroraAlign-MSP':'选择性双适配器 A7','AuroraAlign-ECPR':'交付条件为 D8；本轮未重跑完整成对教师图排序','AuroraAlign-HVRG':'H7：281图重算，73图引用原云端预测','AuroraAlign-SP':'使用原工程交付的 P2_dual 替代权重','GeoAurora-VL':'几何与语义线性融合 E2','GeoAurora-VL-v2':'E3_dual_hard；复用5折模型','Frozen-Qwen3VL-2B':'冻结图像—科学文本原型相似度'}
historical=[]
for s in sorted(summary,key=lambda s:-float(s['recall@5_iou0.5'])):
    historical.append([s['scheme'],f(s['recall@1_iou0.5']),f(s['recall@5_iou0.5']),f(s['mean_best_iou@5']),html.escape(conditions[s['scheme']])])
old=csvrows(ROOT.parent/'predict_boxes_all_schemes/results/summary.csv');oldmap={r['scheme']:r for r in old};drift=[]
for s in summary:
    if s['scheme'] in oldmap:
        a=oldmap[s['scheme']]
        for k in ['recall@1_iou0.3','recall@5_iou0.5','mean_best_iou@5']:
            if abs(float(s[k])-float(a[k]))>.001:drift.append([s['scheme'],k,f(a[k]),f(s[k])])
evidence={};et=[]
for p in sorted((DATA/'historical').glob('AuroraEvidence*')):
    rows=read(p/'server_reevaluation/summary.json');groups=collections.defaultdict(list)
    for r in rows:
        if r['split']=='test':groups[r['variant']].append(r)
    values=[]
    for variant,rs in groups.items():values.append(dict(variant=variant,seeds=len(rs),**{k:sum(r[k] for r in rs)/len(rs) for k in ['best5_iou','recall5_05','top1_iou']}))
    evidence[p.name]=sorted(values,key=lambda r:-r['best5_iou']);full=next(v for v in values if v['variant']=='full');epoch=120 if 'L120' in p.name else 300 if 'L300' in p.name else 40
    et.append([p.name,100 if p.name.endswith('-100') else 300,epoch,full['seeds'],f(full['best5_iou']),f(full['recall5_05']),f(full['top1_iou'])])
teacher=read(NEW/'probe2_teacher_summary.json');embed=read(NEW/'probe2_embedding.json');contour=read(NEW/'probe3_training.json');act=read(NEW/'probe1_embedding.json');actcap=read(NEW/'probe1_instruct.json');search=read(NEW/'probe4_results.json');readout=read(NEW/'probe5_readouts.json');selected=read(NEW/'probe5_summary.json');protocol=read(NEW/'protocol.json')
actrows=[]
for l in range(3):
    rs=[r['layers'][l] for r in act['records']];actrows.append([str(rs[0]['instruct_layer'])+'/'+str(rs[0]['embedding_layer'])]+[f(sum(r[k] for r in rs)/len(rs)) for k in ['text_effect','visual_effect','joint_effect','target_minus_outer_visual_effect']])
tr=[]
for view,m in teacher['metrics'].items():tr.append([view,f(m['reference_preference_fraction']),f(m['uncertain_fraction']),f(1-m['order_disagreement_fraction']),f(m['both_orders_reference_fraction']),f(embed['metrics'][view]['reference_preference_fraction'])])
ct=[[r['variant'],f(r['test']['pseudo_mask_iou']),f(r['test']['predicted_foreground_fraction']),f(r['test']['flip_equivariance_iou'])] for r in contour['results']]
st=[[name,f(r['best5_iou']),f(r['recall5_05']),f(r['top1_iou']),f(r['mean_extra_views'])] for name,r in search['test_summary'].items()]
rt=[[r['variant'],r['readout_dimensions'],f(r['val_balanced_accuracy']),f(r['test_balanced_accuracy']),f(r['test_auc'])] for r in readout['results']]
images=csvrows(ROOT.parent/'predict_boxes_all_schemes/data/images_A.csv');preds={}
for p in sorted((HIST/'preds').glob('*_A.csv')):
    for r in csvrows(p):
        preds.setdefault(r['image_id'],{}).setdefault(r['scheme'],[]).append({'box':[float(r[k]) for k in ['x0','y0','x1','y1']],'score':float(r['score']),'rank':int(r['rank'])})
imagecases=[]
for r in images:
    src=Path(r['path']);assert src.is_file();dest=ASSETS/(r['image_id']+src.suffix);shutil.copyfile(src,dest)
    imagecases.append({'id':r['image_id'],'asset':'report_assets/'+dest.name,'gt':[[float(r[k]) for k in ['gt_x0','gt_y0','gt_x1','gt_y1']]] if r['has_gt']=='1' else [],'predictions':preds[r['image_id']]})
assert len(imagecases)==354 and all(len(c['predictions'])==10 for c in imagecases)
searchcases=[]
for c in search['records']:
    if c['split']=='test':searchcases.append({'id':c['id'],'asset':asset(c['asset']),'gt':c['gt'],'predictions':{name:[{'box':b,'score':v['best5_iou'],'rank':i+1} for i,b in enumerate(v['top_boxes'])] for name,v in c['conditions'].items()}})
activationcases=[]
for c in actcap['records']:activationcases.append(dict(c,clean=asset(c['clean']),blur=asset(c['blur'])))
relcases=[]
for c in teacher['cases']:relcases.append({'id':c['id'],'description':c['description'],'foil':c['foil'],'views':{k:asset(v) for k,v in c['views'].items()}})
intro='''<h1>极光实验方案：服务器复跑与五套新方案验证</h1><p class="sub">已有权重重新推理与评估 · 新方案执行首轮验证 · 所有数字来自本次远程运行</p>
<div class="note"><b>先看任务口径。</b>历史定位使用354张图，其中150张有人工框、204张按目录作负类；Evidence评估的是旧20图测试集上的JSON建议框一致性。新方案使用日期隔离的JSON区域与弱监督代理任务。三组结果各自比较，不能拼成同一张“涡旋准确率”排行榜。</div>
<div class="cards"><div><b>9＋1</b><span>历史定位交付配置＋冻结基线</span></div><div><b>6</b><span>Evidence工程的已保存权重复评</span></div><div><b>5</b><span>新方案可执行验证</span></div><div><b>1260</b><span>区域特征；另保存1060原图向量</span></div></div>
<p><a href="all_results.tar.gz">基础实验结果包</a> · <a href="feature_additions.tar.gz">新增图像特征包</a> · <a href="local_verification_final.json">最终逐文件校验</a> · <a href="feature_catalog.md">图像特征索引</a> · <a href="comparison_summary.json">统计JSON</a></p>
<h2>1. 历史定位方案</h2><p>同一候选池、同一旧外折与后处理。使用各工程已有权重重新推理，没有从头重训全部历史模型。HVRG的73图是旧导出引用，SP是替代权重，ECPR是其交付的D8条件，表中已明确标记。</p>'''
parts=[intro,table(['配置','R@1，IoU≥0.5','R@5，IoU≥0.5','Mean Best IoU@5','实际运行条件'],historical),'<p class="note">MSP本轮R@5为0.4667，D8为0.4600，约相差1张人工框图；这不足以建立稳定优劣。旧划分存在日期隔离问题，图级目录标签也未经本轮专家复核。</p>','<details><summary>本次服务器输出与旧导出的漂移</summary><p>下表如实列出差异，尚未完成漂移原因定位。不能用“程序退出正常”代替数值完全复现。</p>'+table(['方法','指标','旧导出','本次服务器'],drift)+'</details>','<h3>逐图比较预测框</h3><p>绿色虚线为人工框，橙色为当前方法预测；默认只画Top-1。选择同一张图，对照10个配置。</p><div class="controls"><select id="historyCase"></select><label><input id="top5" type="checkbox">显示Top-5</label></div><div id="historyGrid" class="grid"></div>',
'<h2>2. Evidence：数据规模和训练轮数</h2><p>L120/L300分别是120/300轮训练。以下复评已有检查点；各组完整模型的种子数不同，L120-300只有一个可用完整模型种子。测试是旧的20张图，真值为未独立复核的JSON建议框。</p>',table(['工程','训练图数','原训练轮数','可用full种子数','Best IoU@5','R@5≥0.5','Top1 IoU'],et),'<p>100图组训练到300轮后下降；300图组从40轮到120轮改善，120到300轮变化很小。不能据此认定专家确认的涡旋检测性能提升。</p><select id="evidenceProject"></select><div id="evidenceTable"></div>',
'<h2>3. 新方案：激活替换</h2><p>24个日期留测区域，测试Instruct与Embedding内的目标/等亮外侧替换和四条件接线。24次原值写回均保持文本一致。本轮扰动是区域中心模糊，未经过人工确认的“回卷方向编辑”；只作为接线与敏感性验证。</p>',table(['I层/E层','文字效应10−00','视觉效应01−00','联合效应11−00','目标恢复−外侧恢复'],actrows),'<p>没有观察到一致的参考相似度恢复。上述量是与JSON描述的余弦差，不是定位AP，也不是形态特异因果证据。</p><select id="activationCase"></select><div id="activationView"></div>',
'<h2>4. 新方案：关系核验与轮廓输入</h2><p>96个日期留测区域、5种输入、两种选项顺序，共960次Instruct前向。原句与方向词反转句尚未独立人工复核，因此下表是“参考偏好率”，不是关系准确率。强制选择按等长A/B/C下一Token读数；C表示不可辨。</p>',table(['输入','I参考偏好','I不可辨','换序一致率','两顺序都选参考','E参考偏好'],tr),'<select id="relationCase"></select><div id="relationView"></div>',
'<h2>5. 新方案：学习亮带轮廓</h2><p>893训练/160验证/207留测区域，按日期隔离；训练20轮轻量像素头。前景/背景来自多阈值一致弱掩膜，没有手描轮廓。下表IoU只表示拟合算法伪标签，无法证明暗弱内弯保留或实例边界正确。</p>',table(['训练信号','留测弱掩膜IoU','预测前景比例','翻转等变IoU'],ct),'<p>只用一致性约束退化为全背景；等变分数为1也不能当成轮廓成功。曲线修正、手描边界F1与内弯保留率仍需独立监督。</p>',
'<h2>6. 新方案：局部搜索与放大策略</h2><p>64张图（32训练/16验证/16留测），候选共享；先做冻结Embedding局部重编码、最多2次动作与轻量策略验证。本轮没有接入完整Instruct逐动作描述链路，也未声称不同上下文的Token预算完全匹配。</p>',table(['条件','留测Best IoU@5','R@5≥0.5','Top1 IoU','额外观察数'],st),'<p>学习策略与修框均未优于基线。Oracle使用真值选择动作，只作诊断上界，不能作为部署结果。</p><select id="searchCase"></select><div id="searchGrid" class="grid"></div>',
'<h2>7. 新方案：连续特征读出</h2><p>从Instruct五层视觉Token均值及提示末端提取特征，冻结两个Qwen，只训练线性读出。标签是JSON描述中回返/折返词是否出现，是弱代理任务。PCA和模型只拟合训练日期，正则与层位按验证集选择。</p>',table(['读出','读出维度','验证平衡准确率','留测平衡准确率','留测AUC'],rt),'<p class="note">验证选择的“mixed＋第27层”在留测上为0.6179，但验证分数0.5408低于mixed16的0.5536，也低于简单光度/几何读出的0.5909。本轮不足以通过稳定收益门槛，因此没有扩大到LoRA训练。</p>',
'<h2>8. 可复现边界与保存范围</h2><p>新方案是可执行首轮验证，尚不等于五套完整论文实验。缺少独立手描轮廓、复核的真假关系对和完整专家实例真值。单例诊断目录按激活、描述、轮廓三个家族归入上述验证，不重复计为独立算法。</p><p>完整结果包含本轮预测、日志、弱监督像素头检查点、全部保存的向量、行索引和复现源代码。原始Qwen下载权重与上传的旧输入缓存已有本地原件，不属于新生成结果。图像特征的新增导出会单独校验并列入最终特征目录。</p>']
payload={'historical':imagecases,'evidence':evidence,'activation':activationcases,'search':searchcases,'relations':relcases}
script='''const DATA=__PAYLOAD__;const $=x=>document.getElementById(x);const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function options(id,rows){$(id).innerHTML=rows.map((r,i)=>`<option value="${i}">${esc(r.id)}</option>`).join('')}
function grid(id,c){$(id).innerHTML=Object.entries(c.predictions).map(([name,rs],i)=>`<article><h4>${esc(name)}</h4><canvas id="${id}_${i}" width="320" height="320"></canvas><small>${rs[0]?'Top-1分数 '+Number(rs[0].score).toFixed(4):''}</small></article>`).join('');const im=new Image();im.onload=()=>{Object.entries(c.predictions).forEach(([name,rs],i)=>{const cv=$(`${id}_${i}`),ctx=cv.getContext('2d');ctx.fillStyle='#05070a';ctx.fillRect(0,0,320,320);ctx.drawImage(im,0,0,320,320);const draw=(b,color,dash)=>{ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash);ctx.strokeRect(b[0]/im.width*320,b[1]/im.height*320,(b[2]-b[0])/im.width*320,(b[3]-b[1])/im.height*320)};c.gt.forEach(b=>draw(b,'#55e3aa',[5,3]));rs.slice(0,$('top5').checked?5:1).forEach((r,k)=>draw(r.box,['#ffb447','#e587ca','#f5ea63','#6cdcff','#ca9bff'][k],[]))})};im.src=c.asset}
options('historyCase',DATA.historical);function hist(){grid('historyGrid',DATA.historical[Number($('historyCase').value)])}$('historyCase').onchange=hist;$('top5').onchange=()=>{hist();search()};hist();
$('evidenceProject').innerHTML=Object.keys(DATA.evidence).map(p=>`<option>${esc(p)}</option>`).join('');function evidence(){const rs=DATA.evidence[$('evidenceProject').value];$('evidenceTable').innerHTML='<table><tr><th>变体</th><th>种子数</th><th>Best IoU@5</th><th>R@5≥0.5</th></tr>'+rs.map(r=>`<tr><td>${esc(r.variant)}</td><td>${r.seeds}</td><td>${r.best5_iou.toFixed(4)}</td><td>${r.recall5_05.toFixed(4)}</td></tr>`).join('')+'</table>'}$('evidenceProject').onchange=evidence;evidence();
options('activationCase',DATA.activation);function activation(){const c=DATA.activation[Number($('activationCase').value)],l=c.layers[Object.keys(c.layers)[0]];$('activationView').innerHTML=`<div class="pair"><figure><img src="${esc(c.clean)}"><figcaption>干净输入</figcaption></figure><figure><img src="${esc(c.blur)}"><figcaption>区域中心模糊</figcaption></figure></div><p><b>JSON参考：</b>${esc(c.description)}</p><p><b>受扰描述：</b>${esc(c.caption_blur)}</p><p><b>目标位置恢复：</b>${esc(l.target_caption)}</p><p><b>外侧恢复：</b>${esc(l.outer_caption)}</p>`}$('activationCase').onchange=activation;activation();
options('relationCase',DATA.relations);function relation(){const c=DATA.relations[Number($('relationCase').value)];$('relationView').innerHTML=`<p><b>参考：</b>${esc(c.description)}<br><b>自动反转：</b>${esc(c.foil)}</p><div class="pair">${Object.entries(c.views).map(([k,v])=>`<figure><img src="${esc(v)}"><figcaption>${esc(k)}</figcaption></figure>`).join('')}</div>`}$('relationCase').onchange=relation;relation();
options('searchCase',DATA.search);function search(){grid('searchGrid',DATA.search[Number($('searchCase').value)])}$('searchCase').onchange=search;search();document.documentElement.setAttribute('data-report-ready','true');'''.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
style='''body{margin:0;background:#f3f5f8;color:#1c2d42;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1320px;margin:auto;padding:32px}h1{font-size:30px;line-height:1.35}h2{margin-top:44px;padding-top:18px;border-top:1px solid #cfd9e5}.sub,small{color:#597087}.note{background:#fff2d5;border-left:4px solid #dbac4b;padding:18px;border-radius:8px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin:24px 0}.cards>div{background:white;padding:20px;border-radius:12px}.cards b{display:block;font-size:30px}.cards span{font-size:14px}table{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:16px 0}td,th{padding:10px 12px;border-bottom:1px solid #dce4ed;text-align:left;vertical-align:top}th{background:#e7eef7}select{font:inherit;padding:8px;max-width:100%;margin:10px 0;border:1px solid #a5b6cb;border-radius:6px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.grid article{background:white;padding:12px;border-radius:12px}.grid canvas{width:100%;height:auto;display:block}.grid h4{margin:0 0 6px;font-size:15px}.pair{display:flex;gap:16px;flex-wrap:wrap}.pair figure{margin:8px 0;padding:12px;background:white;border-radius:8px}.pair img{width:180px;height:180px;object-fit:contain;background:#05070a}a{color:#175a9f}details{padding:12px;background:#e9eff7}summary{cursor:pointer}@media(max-width:850px){main{padding:14px}.grid{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr 1fr}table{font-size:12px}td,th{padding:7px}}'''
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>极光实验比较</title><style>'+style+'</style><main>'+''.join(parts)+'<script>'+script+'</script></main></html>'
(ROOT/'comparison_report.html').write_text(page,encoding='utf-8')
summary_json={'historical':summary,'historical_drift':drift,'evidence_full':et,'activation_effects':actrows,'relation_teacher':teacher['metrics'],'relation_embedding':embed['metrics'],'contour':contour,'search':search['test_summary'],'readout_selected':selected,'scope':'Saved-weight inference and exploratory executable validations, not all historical retraining or five complete paper studies.'}
(ROOT/'comparison_summary.json').write_text(json.dumps(summary_json,ensure_ascii=False,indent=2),encoding='utf-8')
print('Built comparison report; 354 historical cases × 10 configurations,',len(searchcases),'search test cases,',len(activationcases),'activation cases,',len(relcases),'relation cases.')
