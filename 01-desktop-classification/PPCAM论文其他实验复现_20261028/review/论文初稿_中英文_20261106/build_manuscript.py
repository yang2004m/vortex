from pathlib import Path
import collections, datetime, hashlib, json, shutil, statistics
ROOT=Path(__file__).resolve().parent;P=ROOT.parents[1]
REPORT=P/'review/354图_105模型综合评估_20261106/run_20261106_153704_008732'
DIAG=P/'B方案_云端完整消融_20261104/post96_diagnostics/technical_delivery_20261105_1628'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def esc(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def fmt(x,sd=None,percent=True,digits=2):
    k=100 if percent else 1
    if isinstance(x,dict):x,sd=x['mean'],x.get('sd',x.get('sample_sd',0))
    return f'{x*k:.{digits}f}' + (r'$\pm$'+f'{sd*k:.{digits}f}' if sd is not None else '')
def metric(row,k,percent=True,digits=2):return fmt(row[k+'_mean'],row[k+'_sample_sd'],percent,digits)
def table(caption,label,headers,rows,widths=None,long=False):
    spec=widths or ('l'+'r'*(len(headers)-1))
    head=' & '.join(headers)+r' \\ '+ '\n'+r'\midrule'+'\n'
    body='\n'.join(' & '.join(map(str,r))+r' \\' for r in rows)
    if long:return r'\begingroup\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}'+'\n'+r'\begin{longtable}{@{}'+spec+r'@{}}'+'\n'+r'\caption{'+caption+r'}\label{'+label+r'}\\'+'\n'+r'\toprule'+'\n'+head+r'\endfirsthead'+'\n'+r'\toprule'+'\n'+head+r'\endhead'+'\n'+body+'\n'+r'\bottomrule\end{longtable}\endgroup'+'\n'
    return r'\begin{table}[tbp]\centering\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.14}'+'\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'+r'\begin{tabular}{@{}'+spec+r'@{}}\toprule'+'\n'+head+body+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
DESCRIPTIONS={
'B11':'Full residual PSAM, curve mask, real presence, replay',
'B00':'Direct heads; no PSAM; no mask loss',
'B10':'PSAM with mask-loss weight zero',
'B01':'Direct heads with curve-mask loss',
'P0':'Real presence weight zero',
'R0':'Adaptation replay weight zero',
'MLP':'Capacity-matched residual MLP replaces PPBlocks',
'SPATIAL':'Spatial updates only; channel update disabled',
'CHANNEL':'Channel updates only; spatial update disabled',
'PRIOR0':'Remove attention prior from auxiliary P logits',
'BYPASS0':'Remove native-feature bypass; retain zero-initialized correction',
'CLASS0':'Source and real independent classification weights zero',
'BOXMASK':'Generated box mask replaces local curve mask',
'LOCAL0':'Remove depthwise local refinement',
'SOURCE_ONLY':'Synthetic20 only; no real adaptation',
'PRETRAIN0':'No separate source stage; replay retained in adaptation',
'SOURCE_CONTINUE':'After source20, spend5100 further steps on synthetic data',
'REG_CENTER':'Regress boxes at center cell only; radius0',
'OFFSET_BOUND':'Use half-cell tanh center offsets',
'GIOU0':'Remove GIoU; retain5 times SmoothL1',
'OBJ_BCE':'Replace modified focal center loss by BCE',
'RANK64':'Correction rank64 instead of128',
'RANK256':'Correction rank256 instead of128',
'MASK005':'Pattern-loss weight0.05 instead of0.2',
'MASK080':'Pattern-loss weight0.8 instead of0.2',
'REPLAY025':'Replay-loss weight0.25; unchanged replay batch',
'LR1E4':'Initial real task learning rate1e-4',
'CONSTANT_LR':'Constant learning rate in both phases',
'SOURCE40':'Synthetic40 epochs; default adaptation100',
'REAL200':'Adaptation200 epochs; default source20',
'BOXLOSS0':'Freeze zero-initialized box head; no box loss',
'OBJLOSS0':'No synthetic center loss; real presence retained',
'U0':'Online BF16 frozen visual encoder',
'U3':'Last4 visual blocks and main merger trainable',
'U6':'Full visual-output path trainable; unused DeepStack mergers excluded'}

def architecture(zh):
    labels=(['输入图像','Qwen视觉编码器','原生特征 $F$','低秩残差PSAM','相加 $G=F+\\Delta F$','局部细化','Objectness','框回归','单框解码','独立分类读出','分类概率','辅助模式图 $P$','完整特征旁路','注意力先验','输出0或1个框'] if zh else ['Image','Qwen vision encoder','Native features $F$','Low-rank residual PSAM','Add $G=F+\\Delta F$','Local refinement','Objectness','Box regression','Single-box decoder','Image classifier','Class probability','Auxiliary pattern $P$','Full-width bypass','Attention prior','Zero or one box'])
    a,b,c,d,e,f,g,h,i,j,k,l,m,n,o=labels
    s=r'''\begin{figure}[tbp]\centering
\resizebox{\linewidth}{!}{\begin{tikzpicture}[font=\small,>={Latex[length=2mm]},box/.style={draw=black!60,fill=blue!5,minimum height=10mm,text width=22mm,align=center,inner sep=3pt},head/.style={box,fill=orange!10},line/.style={->,thick}]
\node[box] (x) at (0,0) {@A@};
\node[box,fill=black!7] (enc) at (2.9,0) {@B@};
\node[box] (feat) at (5.8,0) {@C@\\$14\times14\times2560$};
\node[box,fill=violet!10] (psam) at (5.8,-2.2) {@D@\\$r=128$\\$L=2$};
\node[box] (add) at (8.8,0) {@E@};
\node[box] (local) at (11.7,0) {@F@};
\node[head] (obj) at (14.6,.8) {@G@};
\node[head] (reg) at (14.6,-.8) {@H@};
\node[head] (decode) at (17.5,0) {@I@\\@O@};
\node[head] (cls) at (11.7,2.0) {@J@};
\node[head] (score) at (14.6,2.0) {@K@};
\node[box,fill=violet!8] (pat) at (11.7,-2.2) {@L@};
\draw[line] (x)--(enc);\draw[line] (enc)--(feat);
\draw[line] (feat)--(add);
\node[font=\scriptsize] at (7.3,.85) {@M@};
\draw[line] (feat)--(psam);\draw[line] (psam)-|(add);
\draw[line] (add)--(local);\draw[line] (local.east)--(13.1,0)|-(obj.west);\draw[line] (local.east)--(13.1,0)|-(reg.west);
\draw[line] (obj.east)--(16.1,.8)--(16.1,0)--(decode.west);\draw[line] (reg.east)--(16.1,-.8)--(16.1,0)--(decode.west);
\draw[line] (add)|-(cls);\draw[line] (cls)--(score);\draw[line] (local)--(pat);
\draw[line,dashed,draw=violet!70!black] (psam.south)--(5.8,-3.55)--node[below,font=\scriptsize]{@N@}(11.7,-3.55)--(pat.south);
\end{tikzpicture}}
\caption{@CAP@}\label{fig:architecture}\end{figure}
\begin{figure}[tbp]\centering
\begin{minipage}[t]{.47\linewidth}\centering\fbox{\parbox{.92\linewidth}{\centering\textbf{@ST1@}\\[4pt]@S1@\\$\mathcal L_s=\mathcal L_{\rm obj}+\mathcal L_{\rm box}+0.5\mathcal L_{s,\rm cls}+0.2\mathcal L_P$}}
\end{minipage}\hfill$\longrightarrow$\hfill\begin{minipage}[t]{.47\linewidth}\centering\fbox{\parbox{.92\linewidth}{\centering\textbf{@ST2@}\\[4pt]@S2@\\$\mathcal L_{\rm adapt}=\mathcal L_r+\mathcal L_s(\mathrm{replay})$}}
\end{minipage}
\caption{@TRAINCAP@}\label{fig:training}\end{figure}
'''
    values=dict(zip(list('ABCDEFGHIJKLMNO'),labels))
    values.update(CAP=('完整B11架构。原生特征旁路与残差PSAM修正相加，分类读取G，局部特征产生objectness和连续框。辅助P只提供训练约束，不与定位图相乘。B11冻结视觉编码器；U3／U6按正文规定启用视觉参数。' if zh else 'Full B11 architecture. Native features and a residual PSAM correction are added; classification reads G while local features feed objectness and geometry. Auxiliary P constrains training and does not multiply the localization map. B11 freezes vision; U3/U6 enable their specified visual parameters.'),ST1=('阶段1：合成预训练20轮' if zh else 'Stage1: synthetic pretraining20 epochs'),ST2=('阶段2：真实适配100轮' if zh else 'Stage2: real adaptation100 epochs'),S1=('人工描述与形态参考\\ChatGPT辅助程序渲染\\类别＋生成框＋曲线掩膜' if zh else 'User descriptions and morphology references\\ChatGPT-assisted procedural rendering\\Labels, generated boxes, curve masks'),S2=('真实图像级标签\\分类＋presence；不使用真实框\\每步回放8张有空间标签合成图' if zh else 'Real image labels\\Classification and presence; no real boxes\\Eight spatially labeled replay images per update'),TRAINCAP=('两阶段监督路由。假图由程序生成，不是真实观测。阶段2真实图也通过presence训练objectness；只有合成图提供明确中心、框与掩膜。图中为默认固定轮数，而非渐进式扩池课程。' if zh else 'Two-stage supervision. Procedurally rendered images are not observations. Real images train objectness through presence; only synthetic images provide explicit centers, boxes and masks. The default uses fixed stage budgets, not a progressively expanding curriculum.'))
    for key in ['S1','S2']:
        values[key]=values[key].replace(chr(92),chr(92)*2)
    if not zh:
        values['ST1']='Synthetic pretraining (20 epochs)'
        values['ST2']='Real adaptation (100 epochs)'
        values['K']='Class score'
    for key,value in values.items():s=s.replace('@'+key+'@',value)
    return s

def figure(path,caption,label,wide=False):return r'\begin{figure}[p]\centering\includegraphics[width=\linewidth'+(',height=.78\\textheight,keepaspectratio' if wide else '')+']{'+path+'}\n'+r'\caption{'+caption+r'}\label{'+label+r'}\end{figure}'+'\n'

def sections(zh,E):
    tr=lambda a,b:a if zh else b
    full={r['configuration']:r for r in E['real_full']};filtered={r['configuration']:r for r in E['real_filtered']}
    original=E['original_summary'];orig={r['id']:r for r in original}
    dataset=table(tr('训练数据与后续评价范围。后续审查集与原训练划分并非独立。','Training partitions and subsequent evaluation cohorts. The reviewed cohort is not independent of the training partitions.'),'tab:data',[tr('集合','Partition'),tr('正例','Positive'),tr('负例','Negative'),tr('合计','Total'),tr('用途','Use')],[
        [tr('合成训练','Synthetic train'),'768','768','1536',tr('源域监督与回放','Source training/replay')],
        [tr('合成验证','Synthetic validation'),'192','192','384',tr('诊断；未据此选权重','Diagnostics; fixed final weights')],
        [tr('合成测试','Synthetic test'),'192','192','384',tr('划分登记；本文未补写成绩','Partition recorded; no new scores here')],
        [tr('真实训练','Real train'),'219','196','415',tr('图像级适配','Image-level adaptation')],
        [tr('真实验证','Real validation'),'47','46','93',tr('历史分类评价','Historical classification')],
        [tr('真实无框子集','Real unboxed subset'),'39','38','77',tr('已有推理；不作框真值','Existing inference, no box truth')],
        [tr('后续审查全量','Reviewed cohort'),'150','204','354',tr('候选辅助主框一致性','Candidate-assisted agreement')],
        [tr('排除已知帧重叠','Known-overlap excluded'),'105','129','234',tr('敏感性分析','Sensitivity analysis')]],widths='lrrrp{59mm}')
    cr=[]
    for scope,lookup in [('354',full),('234',filtered)]:
        for key in ['B11','U0','U3','U6']:
            r=lookup[key];cr.append([scope,key,metric(r,'classification_macro_f1'),metric(r,'localization_precision_iou50'),metric(r,'localization_recall_iou50'),metric(r,'localization_f1_iou50'),metric(r,'negative_false_box_rate')])
    core=table(tr('核心配置在354张全量与234张子集上的结果（\%，三种子均值$\pm$样本标准差）。定位为主框一致性评价。','Core results on 354 reviewed images and the 234-image subset (\%, mean$\pm$sample SD across three seeds). Localization measures primary-box agreement.'),'tab:core',[tr('样本','Images'),'ID',tr('分类宏F1','Cls. macro F1'),tr('定位P','Loc. P'),tr('定位R','Loc. R'),tr('定位F1','Loc. F1'),tr('负类出框','Neg. boxes')],cr)
    fitrows=[]
    for key,label in [('source/train',tr('源域末／训练','Source final/train')),('source/validation',tr('源域末／验证','Source final/validation')),('final/train',tr('适配末／训练','Adapted final/train')),('final/validation',tr('适配末／验证','Adapted final/validation'))]:
        r=E['B11_fit'][key];fitrows.append([label,fmt(r['synthetic_positive_mean_iou'],percent=False,digits=4),fmt(r['synthetic_f1_iou05']),fmt(r['synthetic_positive_recall_iou05']),fmt(r['synthetic_negative_box_rate'])])
    fit=table(tr('B11源域训练拟合与验证差距。IoU为正例均值，其他列为\%。','B11 source fitting versus validation. IoU is averaged over positives; other columns are percentages.'),'tab:fit',[tr('权重／数据','Checkpoint/split'),'IoU',tr('定位F1','Loc. F1'),tr('召回','Recall'),tr('负类出框','Neg. boxes')],fitrows)
    transforms=list(dict.fromkeys(r['transform'] for r in E['B11_pairs']));pr=[]
    for t in transforms:
        rr=[r for r in E['B11_pairs'] if r['transform']==t]
        pr.append([esc(t),fmt(statistics.mean(r['synthetic_positive_mean_iou'] for r in rr),statistics.stdev(r['synthetic_positive_mean_iou'] for r in rr),False,4),fmt(statistics.mean(r['synthetic_positive_recall_iou05'] for r in rr),statistics.stdev(r['synthetic_positive_recall_iou05'] for r in rr))])
    pairs=table(tr('B11预先冻结的成对扰动结果，全部三种子。','Prespecified paired perturbations for B11, all three seeds.'),'tab:pairs',[tr('变换','Transform'),tr('正例平均IoU','Mean positive IoU'),tr('Recall@0.5（\%）','Recall@0.5 (\%)')],pr)
    defs=[]
    for r in original:
        k=r['id'];defs.append([esc(k),esc(r['title'] if zh else DESCRIPTIONS[k]),f"{r['trainable_parameters']:,}",f"{r['updates_per_seed']:,}"])
    for k in ['U0','U3','U6']:defs.append([k,esc({'U0':'在线BF16冻结视觉编码器','U3':'末4视觉块与主merger解冻','U6':'完整视觉输出路径解冻，不含未用DeepStack merger'}[k] if zh else DESCRIPTIONS[k]),'1,114,633' if k=='U0' else tr('任务＋视觉','Task + vision'),'7,020'])
    configs=table(tr('35种配置的定义、冻结族任务参数量与每种子更新数。','Definitions of 35 configurations, frozen-family trainable task parameters, and updates per seed.'),'tab:configs',['ID',tr('改动说明','Intervention'),tr('参数','Parameters'),tr('更新','Updates')],defs,widths=r'l>{\raggedright\arraybackslash}p{79mm}rr',long=True)
    ar=[]
    for k in [r['id'] for r in original]+['U0','U3','U6']:
        r=full[k];ar.append([esc(k),metric(r,'classification_macro_f1') if r['classifier_trained'] else '--',metric(r,'localization_precision_iou50'),metric(r,'localization_recall_iou50'),metric(r,'localization_f1_iou50'),metric(r,'negative_false_box_rate')])
    allresults=table(tr('全部35配置在354张审查图上的结果（\%，均值$\pm$样本标准差，n=3）。','All 35 configurations on 354 reviewed images (\%, mean$\pm$sample SD, n=3).'),'tab:allresults',['ID',tr('分类宏F1','Cls. macro F1'),tr('定位P','Loc. P'),tr('定位R','Loc. R'),tr('定位F1','Loc. F1'),tr('负类出框','Neg. boxes')],ar,long=True)
    fitraw=read(DIAG/'synthetic_train_fit.json')['rows'];sr=[]
    for r in original:
        k=r['id'];rr=[v for v in fitraw if v['job'].startswith(k+'_seed') and v['phase']=='final' and v['split']=='validation'];tt=[v for v in fitraw if v['job'].startswith(k+'_seed') and v['phase']=='final' and v['split']=='train']
        assert len(rr)==len(tt)==3
        stat=lambda rows,key,p=True,d=2:fmt(statistics.mean(v[key] for v in rows),statistics.stdev(v[key] for v in rows),p,d)
        sr.append([esc(k),stat(tt,'synthetic_positive_mean_iou',False,4),stat(rr,'synthetic_positive_mean_iou',False,4),stat(rr,'synthetic_f1_iou05'),stat(rr,'synthetic_positive_recall_iou05'),stat(rr,'synthetic_negative_box_rate')])
    synthetic=table(tr('32种冻结配置最终权重的合成训练／验证诊断，三种子。除IoU外均为\%。','Synthetic training/validation diagnostics for 32 frozen final configurations, three seeds. All columns except IoU are percentages.'),'tab:synthetic',['ID',tr('训练IoU','Train IoU'),tr('验证IoU','Val. IoU'),tr('验证F1','Val. F1'),tr('验证召回','Val. recall'),tr('负类出框','Neg. boxes')],sr,long=True)
    performance=figure('figures/performance_354_'+('zh' if zh else 'en')+'.pdf',tr('核心冻结／解冻对照。柱形、误差线和散点分别表示均值、样本标准差与3次初始化结果。B11为历史冻结基准，U0为在线冻结基准；其执行精度不同。','Core encoder comparison. Bars, error bars and points denote means, sample SD and all three initializations. B11 is the historical frozen control; U0 is the online frozen control, with a different numerical execution route.'),'fig:performance')
    delta=figure('figures/ablation_delta_'+('zh' if zh else 'en')+'.pdf',tr('相对B11的逐种子配对变化。指标为354张候选辅助审查集上的F1；线段不表示置信区间，差异不等于显著性或无偏因果效应。','Seed-paired differences from B11 on the 354-image candidate-assisted cohort. Intervals do not represent confidence intervals; differences do not imply statistical significance or unbiased causal effects.'),'fig:ablation',True)
    hr=[]
    for key in ['B00','B01','B10','B11','MLP','P0','R0','REG_CENTER','GIOU0','OBJLOSS0']:
        r=orig[key];hr.append([esc(key),fmt(r['metrics']['real_accuracy']),fmt(r['metrics']['real_bce'],percent=False,digits=4),f"{r['trainable_parameters']:,}",f"{r['updates_per_seed']:,}"])
    historical=table(tr('原96次实验固定93张真实验证图的分类与训练成本。BCE越低越好；不能与354张宏F1直接混同。','Historical classification and training cost on the fixed 93-image real validation set. Lower BCE is better; these are not the 354-image macro F1 scores.'),'tab:historical',['ID',tr('准确率（\\%）','Accuracy (\\%)'),'BCE',tr('任务参数','Task parameters'),tr('每种子更新','Updates/seed')],hr)
    return dict(ARCH=architecture(zh),DATASET=dataset,CORE=core,PERFORMANCE=performance,FIT=fit,PAIRS=pairs,CONFIGS=configs,ALLRESULTS=allresults,SYNTHETIC=synthetic,DELTAFIG=delta,HISTORICAL=historical,BIB=bibliography())

def bibliography():
    refs=[
('ppcam','Q. Wang, Z. Yang, Z. Liu, and H. Fang. Patch-Pattern Coupled Attention Map for Weakly-Supervised Localization of Aurora Vortex Structures. Supplied research preprint, dated4 August2026; publication status not independently established.'),
('cam',r'B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, and A. Torralba. Learning Deep Features for Discriminative Localization. CVPR, 2016. \url{https://arxiv.org/abs/1512.04150}.'),
('qwen',r'S. Bai et al. Qwen3-VL Technical Report. arXiv:2511.21631,2025. \url{https://arxiv.org/abs/2511.21631}.'),
('vit',r'A. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR, 2021. \url{https://arxiv.org/abs/2010.11929}.'),
('resnet',r'K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016. \url{https://arxiv.org/abs/1512.03385}.'),
('centernet',r'X. Zhou, D. Wang, and P. Kr\"ahenb\"uhl. Objects as Points. arXiv:1904.07850,2019. \url{https://arxiv.org/abs/1904.07850}.'),
('giou',r'H. Rezatofighi et al. Generalized Intersection Over Union: A Metric and a Loss for Bounding Box Regression. CVPR, 2019, pp.658--666. \url{https://openaccess.thecvf.com/content_CVPR_2019/html/Rezatofighi_Generalized_Intersection_Over_Union_A_Metric_and_a_Loss_for_CVPR_2019_paper.html}.'),
('domainrandom',r'J. Tobin et al. Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. IROS, 2017. \url{https://arxiv.org/abs/1703.06907}.'),
('d2df2wod',r'Y. Wang, R. Guerrero, and V. Pavlovic. D2DF2WOD: Learning Object Proposals for Weakly-Supervised Object Detection via Progressive Domain Adaptation. WACV, 2023. \url{https://arxiv.org/abs/2212.01376}.'),
('adamw',r'I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. ICLR, 2019. \url{https://arxiv.org/abs/1711.05101}.'),
('auross',r'Q. Wang et al. Automatically Sketching Auroral Skeleton Structure in All-Sky Image for Measuring Aurora Arcs. Journal of Geophysical Research: Space Physics,129,e2023JA031778,2024. \url{https://doi.org/10.1029/2023JA031778}.')]
    return '\\begin{thebibliography}{99}\\raggedright\n'+'\n'.join('\\bibitem{'+k+'}'+v for k,v in refs)+'\n\\end{thebibliography}'

def preamble(zh):
    return (r'\documentclass[UTF8,a4paper,11pt,scheme=plain]{ctexart}' if zh else r'\documentclass[a4paper,11pt]{article}')+'\n'+r'''
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\usepackage[margin=24mm,headheight=14pt]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,array,graphicx,xcolor,tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\usepackage{caption}
\captionsetup{font=small,labelfont=bf}
\usepackage{hyperref}
\usepackage{url}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,citecolor=blue!45!black,urlcolor=blue!45!black,pdfauthor={Research manuscript draft}}
\setlength{\parskip}{3pt}
\setlength{\parindent}{1.4em}
\renewcommand{\arraystretch}{1.1}
\setlength{\emergencystretch}{2em}
\setcounter{tocdepth}{2}
\begin{document}
'''

def main():
    for k in DESCRIPTIONS:
        for a,b in [('Synthetic20','Synthetic 20'),('Synthetic40','Synthetic 40'),('source20','source 20'),('spend5100','spend 5100'),('radius0','radius 0'),('retain5','retain 5'),('rank64','rank 64'),('rank256','rank 256'),('of128','of 128'),('weight0.','weight 0.'),('of0.','of 0.'),('adaptation100','adaptation 100'),('Adaptation200','Adaptation 200'),('Last4','Last 4')]:
            DESCRIPTIONS[k]=DESCRIPTIONS[k].replace(a,b)
    E=read(ROOT/'evidence_snapshot.json');(ROOT/'figures').mkdir(exist_ok=True);bindings={}
    for lang in ['zh','en']:
        copies={f'performance_354_{lang}.pdf':REPORT/f'figures/academic/performance_354_{lang}.pdf',f'performance_234_{lang}.pdf':REPORT/f'figures/academic/performance_234_{lang}.pdf',f'ablation_delta_{lang}.pdf':REPORT/f'figures/{lang}/fig05_ablation_delta.pdf',f'all35_{lang}.pdf':REPORT/f'figures/{lang}/fig02_all35.pdf'}
        for dest,src in copies.items():
            dst=ROOT/'figures'/dest
            if dst.exists():assert sha(dst)==sha(src)
            else:shutil.copyfile(src,dst)
            bindings['figures/'+dest]=dict(source=str(src),sha256=sha(src))
        parts=sections(lang=='zh',E);body=(ROOT/f'content_{lang}.tex').read_text(encoding='utf-8')
        for key,value in parts.items():body=body.replace('@@'+key+'@@',value)
        assert '@@' not in body
        # Explicit references keep every generated figure/table connected to the argument.
        lead=(r'总体结构和监督路由见图\ref{fig:architecture}、图\ref{fig:training}；数据与评价范围见表\ref{tab:data}。' if lang=='zh' else r'The architecture and supervision routes are shown in Figures~\ref{fig:architecture} and~\ref{fig:training}; Table~\ref{tab:data} defines the data scopes.')
        body=body.replace('\\section{Method}' if lang=='en' else '\\section{方法}',('\\section{Method}' if lang=='en' else '\\section{方法}')+'\n'+lead)
        body=body.replace('@@','')
        # Keep all quantitative tables and figures explicitly cited, including appendices.
        ref=(r'核心结果见表\ref{tab:core}和图\ref{fig:performance}，配对消融见图\ref{fig:ablation}；拟合与扰动诊断分别见表\ref{tab:fit}和表\ref{tab:pairs}。全部定义、真实结果和合成诊断见表\ref{tab:configs}--\ref{tab:synthetic}。' if lang=='zh' else r'Table~\ref{tab:core} and Figure~\ref{fig:performance} report core results; Figure~\ref{fig:ablation} shows paired ablations. Tables~\ref{tab:fit} and~\ref{tab:pairs} give fitting and perturbation diagnostics. Full definitions and results appear in Tables~\ref{tab:configs}--\ref{tab:synthetic}.')
        body=body.replace('\\label{sec:experiments}','\\label{sec:experiments}\n'+ref)
        header=preamble(lang=='zh')
        if lang=='zh':
            header=header.replace('\\begin{document}',r'\renewcommand{\abstractname}{摘要}'+'\n'+r'\renewcommand{\figurename}{图}'+'\n'+r'\renewcommand{\tablename}{表}'+'\n'+r'\renewcommand{\refname}{参考文献}'+'\n'+r'\begin{document}')
        (ROOT/f'paper_{lang}.tex').write_text(header+body+'\n\\end{document}\n',encoding='utf-8')
    manifest=dict(status='SOURCES_READY',created=datetime.datetime.now().isoformat(),kind='general journal research manuscript; not a competition template',entrypoints=['paper_zh.tex','paper_en.tex'],languages=['zh','en'],figure_bindings=bindings,evidence_snapshot_sha256=sha(ROOT/'evidence_snapshot.json'),new_optimizer_updates=0,new_encoder_forwards=0,new_task_forwards=0,data_and_original_results_modified=False)
    (ROOT/'manuscript_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='SOURCES_READY',source_bytes={lang:(ROOT/f'paper_{lang}.tex').stat().st_size for lang in ['zh','en']},figures_bound=len(bindings))))
if __name__=='__main__':main()
