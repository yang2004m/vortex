"""Bilingual fixed-size publication figures; each seed is shown, no significance claims."""
from pathlib import Path
import collections,contextlib,json,statistics,sys,warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tool_deps'))
SCRIPTS=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
sys.path.insert(0,str(SCRIPTS))
from setup_style import setup_style
from visual_qa import audit_layout
from check_figure import check_figure
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
COLORS=['#0072B2','#009E73','#E69F00','#CC79A7'];MARKERS=['o','^','s'];CORE=['B11','U0','U3','U6']

def main():
    only_figures=set(sys.argv[1:])
    out=Path(read(ROOT/'latest_run.json')['run']);figroot=out/'figures';figroot.mkdir(exist_ok=bool(only_figures))
    full=read(out/'all_model_metrics.json');filtered=read(out/'filtered_model_metrics.json');scope=read(out/'evaluation_scope.json')
    groups=collections.defaultdict(list)
    for r in full:groups[r['configuration']].append(r)
    for g in groups.values():g.sort(key=lambda r:r['seed'])
    contract=dict(backend='matplotlib',size_width_inches=7.2,png_dpi=300,formats=['PDF','SVG','PNG','grayscale PNG'],statistics='n=3 seeds; mean±sample SD with all seed values; no confidence interval or significance claim',scope='354 images =150 positives+204 negatives; reviewed primary target only; candidate-assisted labels',figures=[dict(id='fig01_core',claim='Describe fixed core configuration differences on the reviewed cohort',panels=['classification macro F1','localization F1 at fixed IoU0.5']),dict(id='fig02_all35',claim='Show every configuration and seed without cherry-picking',panels=['classification macro F1; CLASS0 untrained marked','localization F1']),dict(id='fig03_confusion',claim='Separate positive misses from negative classification false positives',panels=CORE),dict(id='fig04_iou_ecdf',claim='Describe positive-image localization agreement distribution including empty predictions at zero',panels=['four core configurations; all seed curves']),dict(id='fig05_ablation_delta',claim='Describe paired same-seed metric changes relative to B11; no causal or significance assertion',panels=['classification difference in percentage points','localization difference in percentage points'])])
    save(out/'figure_contract.json',contract)
    audits=[];captions=[]
    for lang in ['zh','en']:
        setup_style(journal='nature',lang=lang,use_sciplots=False)
        plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'font.family':['Arial','SimSun'] if lang=='zh' else ['Arial','DejaVu Sans'],'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,'savefig.dpi':300})
        folder=figroot/lang;folder.mkdir(exist_ok=bool(only_figures))
        def tr(zh,en):return zh if lang=='zh' else en
        def finish(fig,name,title,caption):
            if only_figures and name not in only_figures:plt.close(fig);return
            fig.canvas.draw();issues=audit_layout(fig)
            assert not any(a=='FAIL' for a,b in issues),(name,issues)
            for ext in ['pdf','svg','png']:fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white')
            with Image.open(folder/(name+'.png')) as im:im.convert('L').save(folder/(name+'_gray.png'),dpi=(300,300))
            checks=[]
            for ext in ['pdf','svg','png']:
                iss,info=check_figure(str(folder/(name+'.'+ext)),min_dpi=300,target_inches=tuple(fig.get_size_inches()))
                assert not any(a=='FAIL' for a,b in iss),(name,ext,iss)
                checks.append(dict(format=ext,issues=iss,info=info))
            assert b'/Subtype /Type3' not in (folder/(name+'.pdf')).read_bytes()
            if book is not None:book.savefig(fig,facecolor='white')
            audits.append(dict(language=lang,name=name,size_inches=fig.get_size_inches().tolist(),layout_issues=issues,format_checks=checks))
            captions.append(dict(language=lang,id=name,title=title,caption=caption));plt.close(fig)
        foot=tr('三种子；均值±样本标准差；人工候选辅助标注，非独立盲测。','Three seeds; mean ± sample SD. Candidate-assisted labels; not a blind benchmark.')
        with (contextlib.nullcontext(None) if only_figures else PdfPages(folder/'all_figures.pdf',metadata={'Title':'354-image evaluation |105 fixed-final models','Subject':'Candidate-assisted annotations; three seed descriptive statistics'})) as book:
            fig,axs=plt.subplots(1,2,figsize=(7.2,3.2));fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.79,wspace=.3)
            for ax,metric,label,panel in zip(axs,['classification_macro_f1','localization_f1_iou50'],[tr('分类宏平均 F1 (%)','Classification macro F1 (%)'),tr('定位 F1，IoU≥0.5 (%)','Localization F1 at IoU≥0.5 (%)')],['a','b']):
                for i,k in enumerate(CORE):
                    vals=np.array([r[metric] for r in groups[k]])*100
                    ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='_',ms=13,color='black',capsize=4,lw=1.2,zorder=2)
                    for j,v in enumerate(vals):ax.scatter(i+[-.09,0,.09][j],v,s=27,marker=MARKERS[j],color=COLORS[i],edgecolor='white',linewidth=.4,zorder=3)
                ax.set(xticks=range(4),xticklabels=CORE,ylim=(0,100),ylabel=label,xlim=(-.5,3.5));ax.grid(axis='y',color='#e6e8eb',lw=.5);ax.set_axisbelow(True);ax.set_title(panel,loc='left',fontweight='bold')
            fig.suptitle(tr('354张图像：核心配置比较','354 images: core configuration comparison'),y=.97,fontsize=11,fontweight='bold')
            fig.legend([Line2D([],[],color='#555',ls='',marker=m,ms=4) for m in MARKERS],['seed26','seed27','seed28'],loc='upper center',bbox_to_anchor=(.52,.91),ncol=3,frameon=False)
            fig.text(.5,.035,foot,ha='center',fontsize=6.8)
            finish(fig,'fig01_core',tr('核心配置比较','Core configuration comparison'),tr('150张正例和204张负例。点为seed26/27/28；黑线为均值±样本标准差（n=3）。分类阈值logit≥0；定位固定objectness≥0.3、IoU≥0.5，不以分类过滤框。','150 positives and204 negatives. Points show seeds26/27/28; black marks show mean±sample SD (n=3). Classification uses logit≥0; localization uses fixed objectness≥0.3 and IoU≥0.5 without classification gating.'))

            order=sorted(groups,key=lambda k:-statistics.mean(r['localization_f1_iou50'] for r in groups[k]))
            fig,axs=plt.subplots(1,2,figsize=(7.2,10.2),sharey=True);fig.subplots_adjust(left=.2,right=.98,bottom=.075,top=.91,wspace=.12)
            for ai,(ax,metric,title) in enumerate(zip(axs,['classification_macro_f1','localization_f1_iou50'],[tr('a  分类宏平均 F1','a  Classification macro F1'),tr('b  定位 F1@0.5','b  Localization F1@0.5')])):
                for i,k in enumerate(order):
                    vals=np.array([r[metric] for r in groups[k]])*100;color=COLORS[CORE.index(k)] if k in CORE else '#6b7785'
                    if ai==0 and k=='CLASS0':color='#aaaaaa'
                    ax.errorbar(vals.mean(),i,xerr=vals.std(ddof=1),fmt='|',color=color,capsize=2,ms=8,lw=.8)
                    for j,v in enumerate(vals):ax.scatter(v,i+[-.12,0,.12][j],color=color,s=12,marker=MARKERS[j],linewidth=.3,edgecolor='white',zorder=3)
                ax.set(xlim=(0,105),xticks=[0,20,40,60,80,100],xlabel='F1 (%)',ylim=(34.6,-.7));ax.grid(axis='x',color='#eceff2',lw=.5);ax.set_axisbelow(True);ax.set_title(title,fontsize=9,loc='left')
            axs[0].set_yticks(range(35),[k+(' *' if k=='CLASS0' else '') for k in order])
            fig.suptitle(tr('全部35种配置 × 三种子','All 35 configurations × three seeds'),fontsize=11,fontweight='bold',y=.975)
            fig.text(.5,.94,tr('每个点均保留；按定位F1均值排序，不按结果重选权重。','All seed values retained; sorted for display only, without checkpoint reselection.'),ha='center',fontsize=7)
            fig.text(.5,.025,foot+'\n'+tr('* CLASS0分类头未训练，分类结果仅供诊断。','* CLASS0 classification head was not trained; its classification scores are diagnostic only.'),ha='center',fontsize=6.8)
            finish(fig,'fig02_all35',tr('全部配置概览','All-configuration overview'),tr('固定final权重；同一354张图像。每行3个种子，误差为样本标准差。CLASS0分类头未训练；排序仅为展示，不改变任何模型或阈值。','Fixed-final checkpoints on the same354 images. Three seeds per row; errors denote sample SD. CLASS0 has an untrained classifier. Sorting is descriptive and does not select a checkpoint or threshold.'))

            fig,axs=plt.subplots(2,2,figsize=(7.2,5.5));fig.subplots_adjust(left=.11,right=.89,bottom=.16,top=.86,wspace=.35,hspace=.5)
            for ai,(ax,k) in enumerate(zip(axs.flat,CORE)):
                a=np.array([[[r['classification_tn'],r['classification_fp']],[r['classification_fn'],r['classification_tp']]] for r in groups[k]],float)
                mean=a.mean(0);sd=a.std(0,ddof=1);pct=mean/np.array([[204],[150]])*100
                mesh=ax.pcolormesh(np.arange(3),np.arange(3),pct,cmap='cividis',vmin=0,vmax=100,edgecolors='white',linewidth=.7)
                for i in range(2):
                    for j in range(2):ax.text(j+.5,i+.5,f'{mean[i,j]:.1f} ± {sd[i,j]:.1f}\n({pct[i,j]:.1f}%)',ha='center',va='center',color='white' if pct[i,j]<45 else '#1d2730',fontsize=8)
                ax.set(xticks=[.5,1.5],yticks=[.5,1.5],xticklabels=[tr('负类','Negative'),tr('正类','Positive')],yticklabels=[tr('负类','Negative'),tr('正类','Positive')],xlabel=tr('预测类别','Predicted class'),ylabel=tr('实际类别','True class'),ylim=(2,0),aspect='equal');ax.set_title(f'{chr(97+ai)}  {k}',loc='left',fontweight='bold');ax.tick_params(length=0)
            cb=fig.colorbar(mesh,cax=fig.add_axes([.92,.25,.018,.5]));cb.solids.set_rasterized(False);cb.set_label(tr('行内比例 (%)','Row percentage (%)'),fontsize=8)
            fig.suptitle(tr('分类错误分解：三种子混淆矩阵','Classification error breakdown: three-seed confusion matrices'),fontsize=10,fontweight='bold',y=.97)
            fig.text(.5,.025,tr('格内：计数均值±样本标准差；括号为行内比例。每个种子评估同一354张图。','Cells: mean count±sample SD; parentheses show row percentages. Same 354 images per seed.'),ha='center',fontsize=6.8)
            finish(fig,'fig03_confusion',tr('核心分类混淆矩阵','Core classification confusion matrices'),tr('各配置3次执行的混淆矩阵计数取均值和样本标准差；色彩表示真实类别行内比例。重复种子不当作额外独立图像。','Confusion-matrix counts are averaged across three seed runs, with sample SD. Color encodes the within-true-class percentage. Seed repeats are not counted as additional independent images.'))

            fig,ax=plt.subplots(figsize=(7.2,3.9));fig.subplots_adjust(left=.11,right=.97,bottom=.19,top=.82);grid=np.linspace(0,1,501)
            for j,k in enumerate(CORE):
                curves=[]
                for seed in [26,27,28]:
                    rr=[r for r in read(out/'data/models'/f'{k}_seed{seed}.json') if r['label']==1];vals=np.array([r['iou'] for r in rr]);curve=(vals[:,None]<=grid[None]).mean(0)*100;curves.append(curve)
                    ax.step(grid,curve,where='post',color=COLORS[j],alpha=.25,lw=.6)
                ax.step(grid,np.mean(curves,axis=0),where='post',color=COLORS[j],lw=1.6,linestyle=['-','--','-.',':'][j],label=k)
            ax.axvline(.5,ls='--',color='#777',lw=.8);ax.set(xlim=(0,1.02),ylim=(0,100),xlabel=tr('与人工确认主框的 IoU','IoU with the reviewed primary box'),ylabel=tr('累计图像比例 (%)','Cumulative image percentage (%)'));ax.grid(color='#eceff2',lw=.5);ax.set_axisbelow(True);ax.legend(loc='upper left',frameon=False,ncol=2)
            fig.suptitle(tr('150张正例：定位一致性分布','150 positive images: localization agreement distribution'),fontsize=11,fontweight='bold',y=.96)
            fig.text(.5,.04,tr('空框的IoU记0；细线为各个种子，粗线为三种子平均经验累积分布。','Empty predictions have IoU=0. Thin lines: individual seeds; thick lines: mean empirical CDF.'),ha='center',fontsize=6.8)
            finish(fig,'fig04_iou_ecdf',tr('正例IoU分布','Positive-image IoU distribution'),tr('仅150张正例；空输出记IoU0。曲线越低意味着该阈值以下的样本越少。每个种子单独计算经验累积分布，再平均；不将450次重复观察当作450张独立图片。','Only150 positive images; empty predictions receive IoU0. A lower curve means fewer samples at or below a given IoU. Empirical CDFs are calculated separately per seed and averaged;450 repeated observations are not450 independent images.'))

            selected=['B00','B10','B01','P0','R0','MLP','SPATIAL','CHANNEL','PRIOR0','BYPASS0','LOCAL0','GIOU0','OBJ_BCE','BOXLOSS0','OBJLOSS0']
            fig,axs=plt.subplots(1,2,figsize=(7.2,5.5),sharey=True);fig.subplots_adjust(left=.2,right=.98,bottom=.14,top=.86,wspace=.17)
            for ax,metric,title in zip(axs,['classification_macro_f1','localization_f1_iou50'],[tr('a  分类宏F1变化','a  Classification macro-F1 change'),tr('b  定位F1变化','b  Localization-F1 change')]):
                for i,k in enumerate(selected):
                    delta=np.array([a[metric]-b[metric] for a,b in zip(groups[k],groups['B11'])])*100
                    ax.errorbar(delta.mean(),i,xerr=delta.std(ddof=1),fmt='|',color='#2f536c',capsize=3,ms=8,lw=.9)
                    for j,x in enumerate(delta):ax.scatter(x,i+[-.12,0,.12][j],color='#0072B2',marker=MARKERS[j],s=18,edgecolor='white',linewidth=.3)
                ax.axvline(0,color='#555',ls='--',lw=.8);ax.set(yticks=range(len(selected)),yticklabels=selected,ylim=(len(selected)-.4,-.6),xlabel=tr('相对B11的差值（百分点）','Difference vs B11 (percentage points)'));ax.set_title(title,fontsize=8.5,loc='left');ax.grid(axis='x',color='#eceff2',lw=.5);ax.set_axisbelow(True)
            fig.suptitle(tr('机制消融：相同种子配对差值','Mechanism ablations: paired differences at matching seeds'),fontsize=10.5,fontweight='bold',y=.97)
            fig.text(.5,.035,tr('每个点为同种子配置−B11；误差为三次差值的样本标准差，无显著性检验。','Each point is configuration−B11 at a matching seed; errors show sample SD of 3 differences.'),ha='center',fontsize=6.8)
            finish(fig,'fig05_ablation_delta',tr('机制消融配对差值','Paired mechanism-ablation differences'),tr('固定选取的机制配置与B11按seed26/27/28配对，差值单位为百分点。误差为3个配对差值的样本标准差，不是置信区间，不表示统计显著或因果效应。','Prespecified mechanism configurations are paired with B11 at seeds26/27/28. Differences are in percentage points; errors show sample SD of three paired differences, not confidence intervals or evidence of statistical significance/causality.'))
    if only_figures:
        audits=list({(r['language'],r['name']):r for r in [r for r in read(out/'figure_audit.json') if r['name'] not in only_figures]+audits}.values())
        captions=list({(r['language'],r['id']):r for r in [r for r in read(out/'figure_captions.json') if r['id'] not in only_figures]+captions}.values())
        from pypdf import PdfReader,PdfWriter
        for lang in ['zh','en']:
            writer=PdfWriter()
            for name in ['fig01_core','fig02_all35','fig03_confusion','fig04_iou_ecdf','fig05_ablation_delta']:
                for page in PdfReader(figroot/lang/(name+'.pdf')).pages:writer.add_page(page)
            writer.write(figroot/lang/'all_figures.pdf');writer.close()
    save(out/'figure_audit.json',audits);save(out/'figure_captions.json',captions)
    print(json.dumps(dict(status='FIGURES_EXPORTED',figures=10,formats='PDF/SVG/PNG+gray',out=str(figroot)),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
