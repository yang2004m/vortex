from pathlib import Path
import json,csv,statistics as st,hashlib,html,datetime,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent.parent
RAW=ROOT/'post96_diagnostics/technical_delivery_20261105_1628'
OUT=ROOT/'review/96次消融与诊断最终汇总_20261105'
OUT.mkdir(exist_ok=False)
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(rr,k):return [r[k] for r in rr if r.get(k) is not None]
def avg(rr,k):return st.mean(values(rr,k)) if values(rr,k) else None
def fmt(rr,k,percent=False):
    a=values(rr,k)
    if not a:return '—'
    factor=100 if percent else 1;mean=st.mean(a)*factor;sd=(st.stdev(a) if len(a)>1 else 0)*factor
    return f'{mean:.2f} ± {sd:.2f}%' if percent else f'{mean:.4f} ± {sd:.4f}'
def csvout(name,rr):
    keys=list(dict.fromkeys(k for r in rr for k,v in r.items() if not isinstance(v,(dict,list))))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rr)

fit=read(RAW/'synthetic_train_fit.json')['rows'];paired=read(RAW/'paired_shortcut_tests.json')['rows']
thresholds=read(RAW/'synthetic_threshold_sensitivity.json')['rows'];geom=read(RAW/'real_box_geometry.json')['rows']
dec=read(RAW/'decoder_route_audit.json')['rows'];baseline=read(RAW/'fixed_geometry_baselines.json')
coord=read(RAW/'coordinate_roundtrip.json');complete=read(RAW/'remaining_completion_receipt.json');audit=read(RAW/'external_final_audit.json')
status=read(RAW/'diagnostic_status.json');exitinfo=read(RAW/'remaining_worker_exit.json')
assert complete['status']=='PASS' and exitinfo['exit_code']==0 and all(x=='PASS' for x in status['tasks'].values())
assert complete['counts']==exitinfo['counts'] and complete['counts']['new_optimizer_updates']==0
assert complete['counts']['new_head_images_completed']==375552 and complete['counts']['new_encoder_images_completed']==192
assert len(fit)==372 and len(paired)==960 and len(thresholds)==4092 and len(dec)==186
prior=read(ROOT/'review/96次消融汇总_20261105/summary_by_config.json')
ids=[x['id'] for x in prior];titles={x['id']:x['title'] for x in prior}
def getfit(config,phase,split):return [r for r in fit if r['job'].startswith(config+'_seed') and r['phase']==phase and r['split']==split]
def getpair(config,t):return [r for r in paired if r['job'].startswith(config+'_seed') and r['transform']==t]

aggregated=[]
for config in ids:
    for phase in ['source','final']:
        for split in ['train','validation']:
            rr=getfit(config,phase,split)
            if not rr:continue
            assert len(rr)==3
            row=dict(config=config,title=titles[config],phase=phase,split=split,seeds=3)
            for k in ['synthetic_positive_mean_iou','synthetic_f1_iou05','synthetic_positive_recall_iou05','synthetic_negative_box_rate','classification_accuracy']:
                vv=values(rr,k);row[k+'_mean']=st.mean(vv) if vv else None;row[k+'_sd']=st.stdev(vv) if len(vv)>1 else None
            aggregated.append(row)
csvout('全部32配置_训练与验证拟合汇总.csv',aggregated);csvout('全部逐种子_训练与验证拟合.csv',fit)
csvout('全部逐种子_阈值敏感性.csv',thresholds)
pairagg=[]
transforms=read(RAW/'frozen_diagnostic_policy.json')['paired_transforms']
for config in ids:
    for t in transforms:
        rr=getpair(config,t);row=dict(config=config,transform=t,seeds=len(rr))
        for k in ['synthetic_positive_mean_iou','synthetic_positive_recall_iou05','synthetic_negative_box_rate','synthetic_f1_iou05']:
            vv=values(rr,k);row[k+'_mean']=st.mean(vv) if vv else None;row[k+'_sd']=st.stdev(vv) if len(vv)>1 else None
        delta=[z['iou_change'] for r in rr for z in r['positive_pair_changes'] if not z['empty_pair']]
        row['paired_iou_change_on_nonempty_pairs']=st.mean(delta) if delta else None
        row['pairs_with_either_output_empty']=sum(z['empty_pair'] for r in rr for z in r['positive_pair_changes']);pairagg.append(row)
csvout('全部32配置_成对扰动汇总.csv',pairagg)

MD=[];HT=[]
def heading(s,level=2):MD.append('#'*level+' '+s+'\n');HT.append(f'<h{level}>{html.escape(s)}</h{level}>')
def para(s,cls=''):MD.append(s+'\n');HT.append(f'<p class="{cls}">{html.escape(s)}</p>')
def table(headers,rows):
    MD.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n')
    HT.append('<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr'+(' class="b11"' if str(r[0]).startswith('B11') else '')+'>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>')

heading('96次消融与8项自动诊断：最终技术报告',1)
para('正式训练96/96 PASS；32种配置×3个初始化种子，合计673,920次正式优化更新。后续诊断8/8完成，诊断worker退出0，新增优化更新0。正式训练于北京时间2026-11-05 14:52:52完成，零优化诊断于16:10:52完成。')
para('主要发现：B11已经能准确拟合合成训练框；较低的合成验证定位分不能主要归因于“连训练框都学不会”。训练形态覆盖、跨形态框尺寸与结构迁移更值得优先检查。当前证据尚不能把PSAM独特的定位增益写成已证实的论文结论。','lead')

heading('1. 完成范围与真实计数')
names={'completion_integrity':'完成记录、配置、正式计数核验','coordinate_roundtrip':'坐标编码—解码闭环','box_geometry':'框中心、宽高、面积与空输出','ablation_seed_summary':'32配置三种子汇总','synthetic_train_fit':'已有权重的合成训练集拟合','fixed_geometry_baselines':'仅用合成训练框拟合固定几何基线','paired_shortcut_tests':'位置、尺度、亮度与背景成对测试','synthetic_threshold_sensitivity':'预先固定阈值敏感性'}
table(['自动任务','执行状态'],[(names[k],v) for k,v in status['tasks'].items()])
table(['计数/审计项目','结果'],[
    ('正式训练优化更新','673,920；未更改、未重跑'),('诊断新增优化更新','0'),('任务头逐图前向','375,552开始 / 375,552完成'),
    ('新扰动图视觉编码','192开始 / 192完成'),('检查的任务模型状态','186个：96个final + 90个source_final'),
    ('远程逐文件SHA复核',str(audit['all_receipted_files_verified'])+'个'),('原始checkpoint SHA复核',str(audit['checkpoints_sha_verified'])+'个'),
    ('诊断及训练进程','已退出；核验时GPU无计算进程'),('真实图定位F1/IoU','未计算；真实框不完整')])
para('所有“PASS”表示本项诊断按冻结规则执行完成、数值与来源完整，不表示模型定位准确性达标。三种子的标准差反映固定数据上的初始化差异，不是三个独立数据集，也不是显著性检验。')

heading('2. B11是否把合成训练框学会了？')
rr=[]
for phase in ['source','final']:
    for split in ['train','validation']:
        q=getfit('B11',phase,split);rr.append(('合成20轮后' if phase=='source' else '真实适配100轮后','训练集1536张' if split=='train' else '验证集384张',fmt(q,'synthetic_positive_mean_iou'),fmt(q,'synthetic_f1_iou05',True),fmt(q,'synthetic_positive_recall_iou05',True),fmt(q,'synthetic_negative_box_rate',True)))
table(['固定权重阶段','评估数据','正样本平均IoU','定位F1@0.5','正样本Recall@0.5','负样本出框率'],rr)
para('三个B11种子在两个阶段的合成训练集定位F1均为1.00。最终训练集正样本平均IoU约0.963，验证集约0.481。坐标回归链路能够拟合已见训练目标；延长训练未必能缩小这个差距。诊断没有新增任何训练更新。')
para('这里的平均IoU仅对正样本计算，空输出记0。定位F1以程序指定合成目标为参照：IoU≥0.5的匹配为TP，错误框为FP，未匹配目标为FN；错误定位可能同时产生FP与FN。它不是分类F1，也不代表物理极光真值的准确率。')

heading('3. 全部32配置的最终训练/验证拟合')
rows=[]
for config in ids:
    tr=getfit(config,'final','train');va=getfit(config,'final','validation')
    rows.append((config,titles[config],fmt(tr,'synthetic_positive_mean_iou'),fmt(va,'synthetic_positive_mean_iou'),fmt(tr,'synthetic_f1_iou05',True),fmt(va,'synthetic_f1_iou05',True)))
table(['配置','改动说明','训练IoU','验证IoU','训练定位F1','验证定位F1'],rows)
para('SOURCE_ONLY的final就是合成阶段末权重；PRETRAIN0没有独立source_final，但真实阶段仍有合成回放。各配置最终权重按原阶段结束规则保存，没有用此次诊断结果重选权重。')

heading('4. 坐标与单框解码有没有明显实现问题？')
table(['检查','结果'],[
    ('全部合成正样本连续框',f"{coord['positive_boxes']}个"),('manifest与归一化目标最大差异',f"{coord['manifest_target_error_pixels']['max']:.9f}像素"),
    ('实际编码—解码最大闭环误差',f"{coord['encode_decode_error_pixels']['max']:.3e}像素"),
    ('worker top1 与 first-valid候选的差异',f"{sum(x['top1_degenerate_or_invalid_fallback_count'] for x in dec)} / {sum(x['rows'] for x in dec):,}次候选解码")])
para('worker评估先取最高分候选再检查是否退化；原保存推理则按分数向下寻找首个有效框。本次186个状态、357,120个原始合成样本前向中，未出现需要回退到次高候选的情况。因此这两条路径在此次数据上的差异不能解释低验证定位分。这不等于对所有可能输入证明两段代码恒等。')
para('框使用440像素连续xyxy坐标与除以440的归一化规则；没有发现明显的坐标缩放或加减一错误。离散14×14掩膜经过栅格化/下采样，不能要求与连续框边界完全重合。')

heading('5. 固定几何基线：是不是只会输出中心框？')
table(['固定基线','合成验证正样本IoU','Recall@0.5','负样本出框率'],[(r['baseline'],f"{r['synthetic_positive_mean_iou']:.4f}",f"{100*r['synthetic_positive_recall_iou05']:.2f}%",f"{100*r['synthetic_negative_box_rate']:.2f}%") for r in baseline['rows'] if r['split']=='validation'])
para('三个基线只从合成训练集768个正样本框计算均值或中位数，不看验证框来拟合。它们始终出框，所以负样本出框率为100%；不能把其定位F1与有目标存在性判断的网络当作完全公平的检测比较。正样本IoU约0.255–0.260，低于B11约0.481，说明B11不等价于这几个固定中心/固定模板框。这个结果不能单独证明模型学会了完整涡旋语义。')
para('另一个消融BOXLOSS0的box卷积权重为零且冻结，框宽高原始输出固定，位置仍可随objectness候选变化。它是“固定尺寸、可变候选中心”的诊断，与这里“固定整框”的闭式基线不同。')

heading('6. 成对扰动：哪些变化更影响B11？')
translations={'identity':'原始对应图','shift_x_minus18':'向左18像素','shift_x_plus18':'向右18像素','shift_y_minus18':'向上18像素','shift_y_plus18':'向下18像素','scale_090':'整体缩小至0.9倍','scale_110':'整体放大至1.1倍','brightness_060':'亮度×0.6','brightness_140':'亮度×1.4','background_bright_disk':'目标外加入亮实心圆'}
base=avg(getpair('B11','identity'),'synthetic_positive_mean_iou');pr=[]
for t in transforms:
    q=getpair('B11',t);pr.append((translations[t],fmt(q,'synthetic_positive_mean_iou'),f"{avg(q,'synthetic_positive_mean_iou')-base:+.4f}",fmt(q,'synthetic_positive_recall_iou05',True),fmt(q,'synthetic_negative_box_rate',True)))
table(['预先冻结的变化','正样本平均IoU','相对同批原图变化','Recall@0.5','负样本出框率'],pr)
para('样本在新推理前已冻结：16个不同几何组的验证正样本，各10种变换；加上对应16个负样本的原图和亮圆干扰，共192张。按固定哈希顺序取满足几何条件的样本，不按模型分数选图。目标框在圆形视场内完整保留；亮圆只加在目标外，未覆盖目标。缩放为整幅图像变换，背景也会变化，不是单独控制目标尺寸的实验。')
para('在这个小样本诊断中，暗化和1.1倍放大比±18像素平移带来更明显的平均IoU下降；加入目标外亮圆的平均IoU变化较小，且对应16张负图在三个B11种子上未新增出框。这只能支持本次固定干扰下的局部观察，不能证明模型不会受其他亮斑、背景或真实域变化影响。')
para('有效非空成对输出的等变性、分数变化与IoU变化保存在原始paired_shortcut_tests.json中；其中条件均值只覆盖双方都有框的配对，空输出配对另行保留。上表的正样本指标包含空输出，不剔除失败样本。')

heading('7. 阈值能否解决低验证分？')
tr=[]
for t in read(RAW/'frozen_diagnostic_policy.json')['thresholds']:
    q=[r for r in thresholds if r['job'].startswith('B11_') and r['phase']=='final' and r['split']=='validation' and r['threshold']==t]
    tr.append((t,fmt(q,'synthetic_positive_mean_iou'),fmt(q,'synthetic_f1_iou05',True),fmt(q,'synthetic_positive_recall_iou05',True),fmt(q,'synthetic_negative_box_rate',True)))
table(['固定阈值','正样本IoU','定位F1@0.5','Recall@0.5','负样本出框率'],tr)
para('0.05–0.3范围内，B11正样本平均IoU均约0.4806；因此低分主要不能靠降低出框阈值修复。阈值升高至0.95会增加空输出。此次只展示预先列出的全部阈值，没有据此修改部署阈值0.3，也没有按F1重新选权重。')

heading('8. 真实输出框的几何分布：不涉及真实定位正确率')
rg=[]
for r in geom:
    if not r['job'].startswith('B11_') or r['phase']!='final':continue
    rg.append((r['job'],'77张真实未框评估图' if r['domain']=='real' else '100张展示图',r['boxes'],r['empty'],f"{r['width']['mean']*440:.1f}",f"{r['height']['mean']*440:.1f}",f"{r['area']['mean']*100:.2f}%"))
table(['固定模型','图像范围','有框','空输出','有框时平均宽/像素','有框时平均高/像素','平均面积占比'],rg)
para('这些统计只描述输出形状与空结果，不能判断空输出是正确拒绝还是漏检，也不能判断框是否包住真实涡旋。100张展示图有24个帧名与训练版本重叠，不是100张独立测试样本。最终真实标注的完整性和目标定义仍需人工审查。')

heading('9. 结合96次消融，哪些主张有证据，哪些还不能写？')
para('现有证据较明确：在本固定合成协议下，objectness监督对于可用出框至关重要；加入GIoU后的定位优于关闭GIoU；网络能准确拟合合成训练框，且不是简单固定中心整框。此前96次汇总中，完整B11的真实分类accuracy为82.44%±1.64%，与冻结特征直接头B00的65.95%±1.64%存在差异，但模型容量也大幅不同。')
para('尚不能证明：PSAM带来了独特、稳定的定位优势。匹配容量MLP的合成验证IoU约0.4843，与B11约0.4806接近；去掉真实回放的R0和仅中心格回归的REG_CENTER还显示了值得研究的定位结果。R0三个种子波动较大，不能只挑其中最好的种子。真实分类accuracy与分类BCE也不完全一致，accuracy上升不能被写成所有分类质量都更好。')
para('优先改进方向：先核查“合成局部折返框”的定义是否与真实涡旋框一致，扩大独立形态和目标尺寸的覆盖，再考虑框回归结构与合成/真实损失配比。若目的是解释低合成验证分，盲目增加轮数、只调阈值或只展示好看的P图，当前证据都不充分。这些只是后续建议，本次没有新增训练。')

heading('10. 数据来源、边界与人工任务')
para('合成图是依据用户描述和人工形态参考、由ChatGPT辅助编写/设计程序后批量渲染的图像，不是每张都由ChatGPT图像生成模型直接绘制，也不是真实观测。原始生成记录注明仅5个真实形态设计母本，训练/验证/测试母本为3/1/1；旋转、亮度和背景变体不等于新增独立真实形态。合成负样本通过将指定局部折返替换为平滑桥段构造，其他偶然语义没有独立逐图核验。')
para('本次合成定位指标反映程序指定目标框的拟合，不能直接当作物理涡旋识别真值。没有用不完整真实框计算定位F1、TP/FP/FN或IoU命中，也没有按模型输出挑选“容易答对”的真实测试集。后续人工最有价值的工作是统一目标边界、补齐漏标、审核正负定义，并固定评估集。当前自动任务已全部完成，不需要人工才能完成此次技术交付。')
para('B11前20轮使用合成框/掩膜监督，后100轮使用真实图像标签及合成回放；准确定位是“合成监督预训练＋真实图像级弱监督适配”，不能称为全过程纯弱监督。')

heading('11. 文件、复现与复核记录')
para('本地原始JSON与冻结策略：../../post96_diagnostics/technical_delivery_20261105_1628/。本报告目录另有全部32配置的拟合CSV、成对扰动CSV和逐种子阈值CSV。此前完整消融表见 ../96次消融汇总_20261105/index.html。')
para('远程全部候选数组与新特征保留在 /root/autodl-tmp/aurora_ablation_20261104/post96_diagnostics/run_20261105_145740/，包括new_inference/*.npz和paired_features.npy；文件SHA已写入remaining_completion_receipt.json。只额外下载B11三个final模型的paired原始数组用于CPU可视化，不新增前向。')
para('诊断代码SHA：d0fe0e63a4d10694fbcae79b2e58f85fd9166ce8895fc083b8a55f959414b534；冻结策略SHA：93ddcfc82fa8dca2d73575bc23b609f205a978147913e7b0bdced73a98209342。下载包SHA：d3bc8aac17e44317283bde6320292133680c0eeb24d3dc64472d1990f8d784ac。首次复制远程长行SHA时出现终端换行重复字符，校验主动拦截；以两段32字符重新核对后与本地文件一致，无结果文件被改写。')

# All paired B11 outputs, all three seeds; no model calls and no best-case selection.
records=read(RAW/'frozen_pair_manifest.json')['records'];gallery=OUT/'paired_gallery';gallery.mkdir();preds={}
for seed in [26,27,28]:
    p=RAW/f'B11_seed{seed}__final__paired.npz';remote_name='new_inference/'+p.name
    assert sha(p)==complete['files'][remote_name]['sha256'];ar=np.load(p,allow_pickle=False);b=ar['boxes'];s=ar['scores']
    valid=(b[:,:,2]>b[:,:,0])&(b[:,:,3]>b[:,:,1])&(s>=0);ss=np.where(valid,s,-1);ix=ss.argmax(1);preds[seed]=(b[np.arange(len(b)),ix],ss[np.arange(len(b)),ix])
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
cards=[];sheets=[]
for i,r in enumerate(records):
    ims=[];items=[]
    for seed in [26,27,28]:
        im=Image.open(RAW/r['image']).convert('RGB');draw=ImageDraw.Draw(im);b,s=preds[seed]
        if r['label']:draw.rectangle(r['box_xyxy'],outline=(0,200,255),width=2)
        if s[i]>=.3:draw.rectangle((np.asarray(b[i])*440).tolist(),outline=(255,135,35),width=2)
        draw.rectangle([0,0,439,26],fill=(10,10,10));draw.text((6,3),f'seed {seed} | score {s[i]:.3f}' if s[i]>=.3 else f'seed {seed} | EMPTY',font=font,fill='white')
        name=f'{i:03d}_seed{seed}.jpg';im.save(gallery/name,quality=91);items.append(f'<figure><img loading="lazy" src="paired_gallery/{name}"><figcaption>seed{seed}</figcaption></figure>')
        if seed==26 and r['label'] and r['base_id']==records[0]['base_id']:sheets.append((im.copy(),r['transform']))
    cards.append('<article><h3>'+html.escape(r['source_id']+' / '+r['transform'])+'</h3><div class="triple">'+''.join(items)+'</div></article>')
contact=Image.new('RGB',(1400,620),'white');d=ImageDraw.Draw(contact)
for i,(im,label) in enumerate(sheets):
    x=(i%5)*280;y=(i//5)*310;im.thumbnail((278,278));contact.paste(im,(x,y));d.text((x+3,y+281),label,font=font,fill='black')
contact.save(OUT/'paired_contact_sheet.png')
style='body{font:16px/1.7 Arial,"Microsoft YaHei",sans-serif;color:#24323d;background:#f4f6f8;margin:0}main{max-width:1320px;margin:24px auto;background:white;padding:32px}h1{font-size:30px}h2{font-size:22px;margin-top:36px;border-bottom:1px solid #d4dce2;padding-bottom:8px}.lead{background:#eaf2f7;padding:16px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px 10px;border-bottom:1px solid #dfe5e9;text-align:left;white-space:nowrap}th{background:#eef2f5}.b11{background:#edf6fb}a{color:#135d8a}input{padding:10px;min-width:300px}article{margin-top:24px}.triple{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0}img{max-width:100%}figcaption{font-size:14px;color:#56616c}'
nav='<p><a href="../96次消融汇总_20261105/index.html">原96次消融全表</a> · <a href="paired_gallery.html">全部192张成对图 × B11三个种子</a> · <a href="../../post96_diagnostics/technical_delivery_20261105_1628/remaining_completion_receipt.json">诊断SHA与计数收据</a></p>'
(OUT/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>96次消融与诊断最终汇总</title><style>'+style+'</style><main>'+nav+'<label>筛选表格 <input id="filter" placeholder="输入 B11、MLP、R0 等"></label>'+''.join(HT)+'</main><script>document.querySelector("#filter").oninput=e=>{let q=e.target.value.toLowerCase();document.querySelectorAll("tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));};</script></html>',encoding='utf-8')
(OUT/'最终诊断报告.md').write_text('\n'.join(MD),encoding='utf-8')
(OUT/'paired_gallery.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>冻结成对测试图与B11预测</title><style>'+style+'</style><main><h1>成对测试：192张输入，B11全部三个种子</h1><p>青色：程序合成目标框；橙色：模型单框。空输出原样保留。顺序来自冻结清单，没有按结果选图。这里的标签是合成生成规则，不是人工真实观测真值。</p><p><a href="index.html">返回最终报告</a></p>'+''.join(cards)+'</main></html>',encoding='utf-8')
summary=dict(status='TECHNICAL_REPORT_BUILT',tasks=status['tasks'],counts=complete['counts'],formal_updates=673920,training_jobs=96,
    B11_fit={phase+'_'+split:{k:avg(getfit('B11',phase,split),k) for k in ['synthetic_positive_mean_iou','synthetic_f1_iou05','synthetic_positive_recall_iou05']} for phase in ['source','final'] for split in ['train','validation']},
    gallery_input_images=len(records),gallery_prediction_panels=len(records)*3,new_model_forwards_for_report=0,new_optimizer_updates_for_report=0,
    visual_review='PENDING_ACTUAL_CONTACT_SHEET_INSPECTION',downloaded_b11_arrays_sha_verified=True)
save(OUT/'report_build_receipt.json',summary)
print(json.dumps(summary,ensure_ascii=False))
