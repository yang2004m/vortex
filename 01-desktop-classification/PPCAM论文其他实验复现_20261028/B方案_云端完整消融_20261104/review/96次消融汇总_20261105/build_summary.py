"""CPU-only aggregation of fixed final metrics; never loads torch or checkpoints."""
from pathlib import Path
import json,csv,statistics as st,hashlib,html,datetime,math
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'ablation_metrics_96_raw.json'
EXPECTED='386c391718478e22a8a6b9db0569be4bb5fd6be4968f899c9d00d275b09e9c3f'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(RAW)==EXPECTED
data=json.loads(RAW.read_text(encoding='utf-8'));records=data['records']
assert len(records)==96 and len({r['id'] for r in records})==32
assert sum(r['counts']['optimizer_updates'] for r in records)==673920
groups={}
for r in records:groups.setdefault(r['id'],[]).append(r)
def stat(values):
 if any(x is None for x in values):return None
 assert all(math.isfinite(x) for x in values)
 return dict(mean=st.mean(values),sd=st.stdev(values),values=values)
METRICS=['real_accuracy','real_bce','synthetic_miou','synthetic_recall05','synthetic_negative_box_rate','synthetic_class_accuracy','source_miou','adapt_miou_change','training_seconds','worker_seconds']
rows=[];individual=[]
for name,rr in groups.items():
 rr.sort(key=lambda x:x['seed']);assert [r['seed'] for r in rr]==[26,27,28]
 first=rr[0];config=first['config'];v=[]
 for r in rr:
  assert r['config']==config and r['final_synthetic_diagnostic']['images']==384
  sy=r['final_synthetic_diagnostic'];fv=r['final_validation'];real=r['classification_domain']=='real_validation'
  assert sy['synthetic_positive_images']==sy['synthetic_negative_images']==192
  if real:assert fv['images']==93
  source=r['source_end_validation']
  q=dict(id=name,seed=r['seed'],category=r['category'],title=r['title'],classification_domain=r['classification_domain'],
   real_accuracy=fv['classification_accuracy'] if real else None,real_bce=fv['classification_bce'] if real else None,
   synthetic_miou=sy['synthetic_positive_mean_iou'],synthetic_recall05=sy['synthetic_positive_recall_iou05'],
   synthetic_negative_box_rate=sy['synthetic_negative_box_rate'],synthetic_class_accuracy=sy['classification_accuracy'],
   source_miou=source['synthetic_positive_mean_iou'] if source else None,
   adapt_miou_change=sy['synthetic_positive_mean_iou']-source['synthetic_positive_mean_iou'] if source and r['final_phase']=='adapt' else None,
   training_seconds=r['training_seconds'],worker_seconds=r['worker_seconds'],
   trainable_parameters=r['trainable_parameters'],model_parameters=r['model_parameters'],updates=r['counts']['optimizer_updates'])
  individual.append(q);v.append(q)
 rows.append(dict(id=name,title=first['title'],category=first['category'],seeds=[26,27,28],
  trainable_parameters=first['trainable_parameters'],updates_per_seed=first['counts']['optimizer_updates'],
  source_epochs=config['source_epochs'],real_epochs=config['real_epochs'],stage=config['stage'],
  metrics={m:stat([a[m] for a in v]) for m in METRICS}))
lookup={r['id']:r for r in rows}
def mean(name,key):return lookup[name]['metrics'][key]['mean']
def fmt(value,pct=False):
 if value is None:return '—'
 scale=100 if pct else 1;digits=2 if pct else 4
 return f"{value['mean']*scale:.{digits}f} ± {value['sd']*scale:.{digits}f}"
def cell(r,k,pct=False):return fmt(r['metrics'][k],pct)
def writecsv(path,items):
 fields=list(items[0])
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(items)
writecsv(ROOT/'96次逐种子结果.csv',individual)
flat=[]
for r in rows:
 x={k:r[k] for k in ['id','title','category','trainable_parameters','updates_per_seed','source_epochs','real_epochs','stage']}
 for key in METRICS:
  v=r['metrics'][key];x[key+'_mean']=v['mean'] if v else None;x[key+'_sample_sd']=v['sd'] if v else None
 flat.append(x)
writecsv(ROOT/'32组均值与标准差.csv',flat)
(ROOT/'summary_by_config.json').write_bytes(json.dumps(rows,ensure_ascii=False,indent=2).encode('utf-8'))
comparisons=[]
for a,b in [('B11','B00'),('B11','MLP'),('B11','B10'),('B11','B01'),('B11','P0'),('B11','R0'),('B11','BOXLOSS0'),('B11','OBJLOSS0'),('B11','GIOU0'),('REG_CENTER','B11'),('REAL200','B11'),('SOURCE40','B11')]:
 rr={r['seed']:r for r in individual if r['id']==a};ss={r['seed']:r for r in individual if r['id']==b}
 comparisons.append(dict(a=a,b=b,metric='synthetic_miou',difference_a_minus_b=stat([rr[s]['synthetic_miou']-ss[s]['synthetic_miou'] for s in [26,27,28]])))
(ROOT/'paired_seed_differences.json').write_bytes(json.dumps(comparisons,indent=2).encode())
category_names={'core':'核心对照','mechanism':'模块与容量对照','transfer':'迁移阶段对照','geometry':'定位目标与损失','sensitivity':'参数敏感性','optimization':'学习率与轮数','diagnostic':'机制诊断'}
headers=['配置','改动','真实分类准确率（%）','合成正类平均IoU','合成正类召回@0.5（%）','合成负类出框率（%）']
def mdtable(selected):
 lines=['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]
 for r in selected:
  lines.append('| '+' | '.join([r['id'],r['title'],cell(r,'real_accuracy',True),cell(r,'synthetic_miou'),cell(r,'synthetic_recall05',True),cell(r,'synthetic_negative_box_rate',True)])+' |')
 return '\n'.join(lines)
text="""# 96次消融结果汇总

## 读取与口径

- 32种配置，每种初始化种子26/27/28，共96次正式PASS；总计673,920次优化更新。所有训练worker退出0，完成记录与训练计数一致。
- 本报告只做CPU事后汇总：新增训练0、头部前向0、视觉编码前向0；未重新选择或替换权重。
- 使用各配置规定的最终阶段权重，不能将结果解释为按验证成绩选择的最优轮次。
- 真实分类：固定真实验证集93图。合成定位：固定合成验证384图（192正、192负），阈值0.3，每图至多一个框，允许空输出。
- 所有“±”为三个初始化种子的样本标准差（ddof=1）。百分比列的标准差单位为百分点；平均IoU为0～1。三个种子共用同一划分，不是三个独立数据集，不报告统计显著性。
- 合成正类平均IoU将空输出按0计；召回@0.5是正类IoU达到0.5的比例，并非定位F1。负类出框率也不是完整检测F1。
- SOURCE_ONLY的最终分类评估来自合成验证384图，故真实分类栏为空；CLASS0的独立分类器未训练，故不报告其分类性能。
- 真实标注有漏标和框范围误差，本报告没有计算真实定位F1/IoU，也没有用这些不完整框判定预测真假。合成指标是机制诊断证据，不能直接替代真实极光定位质量。
- 当前合成母形态划分为3/1/1；大批变体不等于大量独立涡旋结构。

## 核心判断

1. 完整B相比直接头，真实分类准确率与合成负类出框控制更好，但合成定位均值提升有限。B00可训练参数51,206，B11为1,114,633，不能将两者差异全部归因于PSAM结构。
2. 同容量MLP的合成平均IoU为0.4843，完整B为0.4806；召回分别42.01%与42.71%。当前没有证明PSAM在定位上优于同容量MLP。完整B真实分类准确率更高（82.44%对79.57%），但分类BCE也更高（1.4443对0.9379），应分别解释。
3. 曲线掩膜独立收益较小：B10→B11平均IoU为0.4740→0.4806；直接头B00→B01基本不变。空间单分支、通道单分支和完整PSAM的定位均值也很接近，不能声称双分支均不可替代。
4. 去回放R0合成平均IoU最高（0.5647），但波动大（标准差0.0840）；三个种子召回48.44%、55.21%、93.23%。它是值得检查的现象，不能据此直接声称真实定位更好或立刻删除回放。
5. 框回归只监督中心格REG_CENTER的平均IoU为0.5106，三个种子均高于同种子的完整B，提示当前邻域回归监督值得改进。它属于已探索验证结果，尚需后续确认。
6. 合成objectness监督非常重要：OBJLOSS0平均IoU仅约0.00047，召回为0。关闭GIoU也明显下降（平均IoU0.4155、召回22.57%），支持保留这两项设计；结论限定在当前训练与解码协议。
7. BOXLOSS0平均IoU仍为0.4716，接近完整B0.4806，但召回32.12%低于42.71%。结合源码，其框卷积权重以0初始化并被冻结，未裁剪宽高固定为sigmoid(-1.4)≈0.1978（440图上约87像素）；中心由objectness选择的网格决定，边缘裁剪会改变可见框宽高。因此，它不是固定中心框，却是等尺寸框诊断，说明中心与尺寸贡献必须拆开。
8. PRETRAIN0真实分类准确率最高（84.95%），但合成平均IoU降至0.4508。该配置仍有合成回放，不是“完全不使用合成监督”；分类最好也不等于定位最好。
9. 延长训练未带来大幅定位收益：SOURCE40平均IoU0.4933，REAL200为0.4854，完整B为0.4806。REAL200每次更新数由7,020增至12,120，但真实分类准确率未提高；不能将当前问题简单归因于训练轮数不足。
10. 完整B的真实分类准确率高于直接头，但分类BCE更高（1.4443对0.5856）。错误置信度、校准与逐图表现尚未分析，不能只凭准确率宣称全部分类质量更好。

## 核心六组

"""+mdtable([lookup[x] for x in ['B00','B01','B10','B11','P0','R0']])+"\n\n## 全部32组\n\n"
for cat,name in category_names.items():
 text+='### '+name+'\n\n'+mdtable([r for r in rows if r['category']==cat])+'\n\n'
text+="""## 分类损失与训练成本

训练秒数为各worker训练收据中的耗时均值，包含训练中的验证，未包含其后的出图推理、最初Qwen特征编码、环境准备和整队列间隙。它不是部署端到端耗时。这里Qwen视觉编码器冻结，可训练参数只统计任务模块。

| 配置 | 真实分类BCE↓ | 可训练参数 | 每种子更新数 | 训练秒数均值 |
|---|---:|---:|---:|---:|
"""
for r in rows:
 text+=f"| {r['id']} | {cell(r,'real_bce')} | {r['trainable_parameters']:,} | {r['updates_per_seed']:,} | {r['metrics']['training_seconds']['mean']:.1f} |\n"
text+="\n## 合成阶段到最终阶段的变化\n\n下面是同一次运行的配对变化，仅解释合成定位如何变化，不代表真实定位改善。PRETRAIN0没有独立合成阶段，留空；SOURCE_ONLY无真实适配阶段，变化留空。\n\n| 配置 | 合成阶段结束平均IoU | 最终平均IoU | 最终−合成阶段（配对均值±标准差） |\n|---|---:|---:|---:|\n"
for r in rows:text+=f"| {r['id']} | {cell(r,'source_miou')} | {cell(r,'synthetic_miou')} | {cell(r,'adapt_miou_change')} |\n"
text+="""\n## 当前适合支持的论文结论

- 合成中心候选监督及几何损失在当前架构中有明确作用。
- 真实标签适配与结构预训练存在分类、定位及置信度之间的取舍。
- 中心格回归和回放策略是值得优先解释的设计点。
- 暂不能声称完整B最优、PSAM定位优于同容量MLP、每个注意力分支都有不可替代作用，或已经证明真实极光定位提升。
- BOXLOSS0结果并不等于框监督无用，须继续尺寸/中心基线、训练集拟合和受控变换测试。之前“共享特征仍训练”的描述不足以说明其回归输出：冻结零权重回归头的原始尺寸实际上不依赖共享特征，改变的是中心候选选择。

## 结果文件与复现

- 原始读取：ablation_metrics_96_raw.json（96条，保留最终/合成阶段指标、配置、计数与源文件SHA）。
- 全部种子：96次逐种子结果.csv。
- 全部配置均值/样本标准差：32组均值与标准差.csv、summary_by_config.json。
- 配对初始化差异：paired_seed_differences.json；不据三个种子做显著性断言。
- 本次只完成消融汇总，不代表其余坐标、拟合、受控测试或阈值诊断已完成。
"""
(ROOT/'96次消融结果汇总.md').write_bytes(text.encode('utf-8'))
def table_html(selected,extra=False):
 heads=headers if not extra else ['配置','真实分类BCE↓','可训练参数','每种子更新数','训练耗时均值（秒）']
 parts=['<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in heads)+'</tr></thead><tbody>']
 for r in selected:
  vals=[r['id'],r['title'],cell(r,'real_accuracy',True),cell(r,'synthetic_miou'),cell(r,'synthetic_recall05',True),cell(r,'synthetic_negative_box_rate',True)] if not extra else [r['id'],cell(r,'real_bce'),f"{r['trainable_parameters']:,}",f"{r['updates_per_seed']:,}",f"{r['metrics']['training_seconds']['mean']:.1f}"]
  parts.append('<tr class="'+('base' if r['id']=='B11' else '')+'">'+''.join('<td>'+html.escape(x)+'</td>' for x in vals)+'</tr>')
 return ''.join(parts)+'</tbody></table></div>'
intro=text.split('## 核心判断')[0].split('## 读取与口径')[1].strip()
findings=text.split('## 核心判断\n\n')[1].split('\n## 核心六组')[0]
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>96次消融结果汇总</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f4f6fa;color:#1f2937;margin:0}main{max-width:1450px;margin:auto;padding:24px}section,header{background:white;padding:22px;margin:18px 0;border-radius:12px}h1{margin-top:0}a{color:#145cc5}nav a{display:inline-block;margin:5px 15px 5px 0}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;font-size:14px;width:100%}th,td{padding:9px 12px;border:1px solid #dde3ed;text-align:left}th{background:#edf2f8}tr.base{background:#e8f2ff;font-weight:600}.note{border-left:5px solid #d88916;padding-left:15px}li{margin:8px 0}input{padding:10px;width:340px;max-width:90%;font:inherit}.pill{display:inline-block;background:#e6f5ec;color:#1d6a43;padding:4px 12px;border-radius:20px}
</style><main><header><h1>96次消融结果汇总</h1><span class="pill">32配置 × 3初始化种子 · 96/96 PASS</span><p>正式参数更新673,920次。本页汇总既有记录，新增训练与推理均为0。</p><p class="note">定位列全部来自合成验证图。没有将不完整真实框用于定位F1或IoU；合成分数不能代替你对真实定位图的审核。</p><p><a href="96次消融结果汇总.md">详细报告</a> · <a href="32组均值与标准差.csv">32组统计CSV</a> · <a href="96次逐种子结果.csv">96次逐种子CSV</a> · <a href="ablation_metrics_96_raw.json">原始读取JSON</a></p><nav>'''
for cat,name in category_names.items():page+=f'<a href="#{cat}">{html.escape(name)}</a>'
page+='</nav></header><section><h2>统计口径</h2><ul>'+''.join('<li>'+html.escape(x.removeprefix('- '))+'</li>' for x in intro.splitlines() if x.startswith('- '))+'</ul></section>'
page+='<section><h2>先看结论</h2><ol>'
for line in findings.splitlines():
 if line and line[0].isdigit():page+='<li>'+html.escape(line.split('. ',1)[1])+'</li>'
page+='</ol></section><section><h2>核心六组</h2>'+table_html([lookup[x] for x in ['B00','B01','B10','B11','P0','R0']])+'</section>'
page+='<section><label>筛选配置：<input id="filter" placeholder="输入配置ID或改动名称"></label><p>所有±均为三个初始化种子的样本标准差；百分比列的波动单位为百分点。</p></section>'
for cat,name in category_names.items():page+=f'<section id="{cat}" class="results"><h2>{html.escape(name)}</h2>'+table_html([r for r in rows if r['category']==cat])+'</section>'
page+='<section><h2>分类损失与训练成本</h2>'+table_html(rows,True)+'</section>'
page+='<section><h2>后续</h2><p>本页未按结果替换权重、挑选轮次或调整阈值。仍需完成坐标、训练集拟合、固定尺寸基线及受控变换诊断，才能解释定位机制。</p></section></main><script>document.getElementById("filter").addEventListener("input",e=>{let q=e.target.value.toLowerCase();document.querySelectorAll(".results tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))});</script></html>'
(ROOT/'index.html').write_bytes(page.encode('utf-8'))
manifest={p.name:sha(p) for p in [RAW,ROOT/'96次消融结果汇总.md',ROOT/'96次逐种子结果.csv',ROOT/'32组均值与标准差.csv',ROOT/'summary_by_config.json',ROOT/'paired_seed_differences.json',ROOT/'index.html',Path(__file__)]}
receipt=dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_run=data['run'],configs=32,initialization_seeds=[26,27,28],formal_training_jobs=96,formal_updates=673920,new_optimizer_updates=0,new_head_forwards=0,new_encoder_forwards=0,raw_remote_local_sha_match=True,real_localization_metrics_computed=False,metric_policy='Fixed final weights; mean and sample SD of3 initializations; no selection',files_sha256=manifest)
(ROOT/'summary_completion_receipt.json').write_bytes(json.dumps(receipt,ensure_ascii=False,indent=2).encode())
assert len(rows)==32 and len(individual)==96
assert all(len(r['metrics']['synthetic_miou']['values'])==3 for r in rows)
print(json.dumps(dict(status='PASS',configs=32,seed_rows=96,output=str(ROOT/'index.html'),new_optimizer_updates=0),ensure_ascii=True))

