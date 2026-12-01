"""Compact academic comparison, with intuitive grouped bars and all three seed values."""
from pathlib import Path
import collections,datetime,hashlib,json,shutil,statistics,sys,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tool_deps'))
sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
from visual_qa import audit_layout
from check_figure import check_figure
from pypdf import PdfReader
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    out=Path(read(ROOT/'latest_run.json')['run']);folder=out/'figures/academic';folder.mkdir(parents=True,exist_ok=True)
    history=out/'delivery_history/01_plain';history.mkdir(parents=True,exist_ok=False)
    for n in ['index.html','completion_receipt.json','technical_visual_acceptance.json']:
        if (out/n).exists():shutil.copyfile(out/n,history/n)
    shutil.copyfile(out/'index.html',out/'plain.html')
    names=['B11','U0','U3','U6'];audits=[];captions=[]
    for label,file,npos,nneg in [('354','all_model_metrics.json',150,204),('234','filtered_model_metrics.json',105,129)]:
        data=read(out/file);g={k:sorted([r for r in data if r['configuration']==k],key=lambda r:r['seed']) for k in names}
        for lang in ['zh','en']:
            zh=lang=='zh';tr=lambda a,b:a if zh else b
            plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'font.family':['Arial','SimSun'] if zh else ['Arial','DejaVu Sans'],'font.size':8,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
            fig,ax=plt.subplots(figsize=(7.2,3.7));fig.subplots_adjust(left=.10,right=.98,top=.78,bottom=.24)
            x=np.arange(4);width=.32
            for metric,offset,color,hatch,title in [('classification_macro_f1',-.18,'#52788E','',tr('分类宏平均F1','Classification macro F1')),('localization_f1_iou50',.18,'#C39B63','///',tr('定位F1（IoU≥0.5）','Localization F1 (IoU≥0.5)'))]:
                a=np.array([[r[metric]*100 for r in g[k]] for k in names]);mean=a.mean(1);sd=a.std(1,ddof=1)
                ax.bar(x+offset,mean,width,color=color,edgecolor='#344b5d' if not hatch else '#8b693d',linewidth=.55,hatch=hatch,alpha=.88,label=title,zorder=2)
                ax.errorbar(x+offset,mean,yerr=sd,fmt='none',ecolor='#253745',capsize=3,capthick=.7,elinewidth=.8,zorder=4)
                for j in range(3):ax.scatter(x+offset+(j-1)*.065,a[:,j],s=12,facecolors='white',edgecolors='#293b49',linewidths=.55,zorder=5)
                for xx,m,s in zip(x+offset,mean,sd):ax.text(xx,m+s+2.6,f'{m:.1f}',ha='center',va='bottom',fontsize=8,color='#1b2d3d')
            labels=[tr('B11\n历史基准','B11\nHistorical baseline'),tr('U0\n冻结视觉编码器','U0\nFrozen encoder'),tr('U3\n解冻末4层','U3\nLast 4 layers'),tr('U6\n全视觉路径解冻','U6\nFull visual path')]
            ax.set(xticks=x,xticklabels=labels,yticks=[0,20,40,60,80,100],ylim=(0,104),xlim=(-.6,3.6),ylabel=tr('F1分数（%）','F1 score (%)'))
            ax.grid(axis='y',color='#dde3e8',lw=.5,alpha=.75);ax.set_axisbelow(True);ax.tick_params(axis='x',length=0,pad=9)
            ax.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2,frameon=False,fontsize=8,handlelength=1.8,columnspacing=2.2)
            fig.suptitle(tr('真实极光涡旋的分类与定位性能','Classification and localization of auroral vortices'),fontsize=12,fontweight='bold',y=.975,color='#1b2d3d')
            fig.text(.5,.905,tr(f'{npos+nneg}张图像：{npos}张正例，{nneg}张负例',f'{npos+nneg} images: {npos} positives and {nneg} negatives'),ha='center',fontsize=8,color='#556a7b')
            fig.text(.5,.055,tr('柱形：均值；误差线：样本标准差；散点：3个初始化种子。\n定位参照人工确认主框；候选辅助标注，非独立盲测。','Bars: means; error bars: sample SD; points: three initialization seeds.\nLocalization uses candidate-assisted reviewed primary boxes; not an independent blind benchmark.'),ha='center',fontsize=7,color='#526576')
            issues=audit_layout(fig);assert not any(a=='FAIL' for a,b in issues)
            stem=f'performance_{label}_{lang}'
            for ext in ['pdf','svg','png']:fig.savefig(folder/(stem+'.'+ext),dpi=300,facecolor='white')
            with Image.open(folder/(stem+'.png')) as im:im.convert('L').save(folder/(stem+'_gray.png'),dpi=(300,300))
            formats=[]
            for ext in ['pdf','svg','png']:
                problems,info=check_figure(str(folder/(stem+'.'+ext)),min_dpi=300,target_inches=(7.2,3.7));assert not any(a=='FAIL' for a,b in problems);formats.append(dict(format=ext,issues=problems,info=info))
            assert len(PdfReader(folder/(stem+'.pdf')).pages)==1
            audits.append(dict(figure=stem,layout=issues,formats=formats));plt.close(fig)
            caption=tr(f'图：{npos+nneg}张真实图像上的分类与定位性能。每种配置均采用固定final权重，显示seed26、27、28全部三次结果，柱形与误差线分别表示均值和样本标准差（n=3）。分类主指标为宏平均F1；定位固定objectness阈值0.3、IoU≥0.5，不以分类结果过滤框。B11为历史基准；U0、U3、U6分别为冻结、末4层解冻及全输出路径视觉解冻。标注经模型候选辅助，不能作为独立盲测。',f'Classification and localization performance on {npos+nneg} real images. Fixed-final checkpoints are used for every configuration; all results at seeds26,27,28 are displayed. Bars and error bars denote means and sample SD (n=3). Classification is evaluated by macro F1. Localization uses fixed objectness0.3 and IoU≥0.5 without classification gating. B11 is a historical baseline; U0,U3,U6 correspond to a frozen encoder, last-four-layer adaptation and full visual-output-path adaptation. Candidate-assisted annotations are not an independent blind benchmark.')
            captions.append(dict(figure=stem,caption=caption))
    save(out/'academic_figure_audit.json',audits);save(out/'academic_figure_captions.json',captions)
    for lang in ['zh','en']:(folder/f'captions_{lang}.md').write_text('\n\n'.join(r['caption'] for r in captions if r['figure'].endswith('_'+lang))+'\n',encoding='utf-8')
    # Retain the intuitive count view, but place the paper-style mean±SD figure first.
    page=(out/'plain.html').read_text(encoding='utf-8')
    page=page.replace('354张照片 · 一眼看懂模型效果','真实极光涡旋 · 分类与定位评估').replace('354张照片，模型表现一眼看懂','真实极光涡旋的分类与定位评估')
    page=page.replace('150张涡旋照片＋204张非涡旋照片。先看“框准几张、误框几张、分对几张”。','150张正例＋204张负例 · 35种配置 × 3个初始化种子 · 固定模型与评价阈值')
    page=page.replace('<option value="26">第1次（seed26）</option>','<option value="26">第1次（seed26）</option>').replace('<option value="mean">','<option value="mean" selected>')
    hero='''<section class="panel academic"><div class="figureHeading"><h2>核心配置性能比较</h2><span>均值 ± 样本标准差 · n=3</span></div><img id="academicFig" src="figures/academic/performance_354_zh.png" alt="分类与定位F1：三种子均值、标准差及各次结果"><p class="note">蓝灰色为分类宏F1，金色为定位F1；柱顶为平均分。每个散点对应一次训练，误差线表示三次结果的波动。</p><div class="downloads"><a id="academicPdf" href="figures/academic/performance_354_zh.pdf">中文PDF</a><a id="academicSvg" href="figures/academic/performance_354_zh.svg">可编辑SVG</a><a id="academicEnglish" href="figures/academic/performance_354_en.pdf">English PDF</a><a href="figures/academic/captions_zh.md">图注</a></div></section>'''
    page=page.replace('<p class="small" id="scopeText"></p>','<p class="small" id="scopeText"></p>'+hero)
    start=page.index('<section class="panel"><div class="question"><h2 id="q1"');end=page.index('<div class="notice">',start)
    page=page[:start]+'<details class="panel"><summary>样本级表现分解：正确定位、负类误框与分类正确数量</summary>'+page[start:end]+'</details>'+page[end:]
    page=page.replace('想用一个分数比较？看F1','核心配置定量结果').replace('分类F1衡量“有／无涡旋”判断；定位F1同时考虑找准、漏框和误框。分数越高越好。下表是三次训练的平均值±标准差（%）。','分类采用宏平均F1；定位同时计入匹配、漏检和误检。下表为3个初始化种子的均值±样本标准差（%），与上方主图一致。')
    page=page.replace('① ${pos}张涡旋照片，框准了多少张？','正例定位召回：正确匹配 / ${pos}张').replace('② ${neg}张负类照片，误框了多少张？','负类误框：出框数量 / ${neg}张').replace('③ 全部${total}张，类别判断对了多少张？','图像分类：正确数量 / ${total}张')
    page=page.replace('renderBars(\'positive\',rows',"const token=filtered?'234':'354';$('academicFig').src='figures/academic/performance_'+token+'_zh.png';$('academicPdf').href='figures/academic/performance_'+token+'_zh.pdf';$('academicSvg').href='figures/academic/performance_'+token+'_zh.svg';$('academicEnglish').href='figures/academic/performance_'+token+'_en.pdf';renderBars('positive',rows")
    page=page.replace('</style>','''body{background:#f6f7f9;color:#263746;font-size:15px}main{max-width:1160px}h1{font-size:28px;font-weight:600;letter-spacing:.25px}.panel{border-radius:3px;border-color:#d8dfe6;box-shadow:none}.button{background:#456a80;border-radius:3px}.light{background:white;color:#456a80}.controls{border-radius:3px;font-size:14px}.academic img{display:block;width:100%;max-width:1000px;margin:5px auto}.figureHeading{display:flex;justify-content:space-between;align-items:baseline;gap:12px;border-bottom:1px solid #e1e6eb;padding-bottom:10px}.figureHeading h2{font-size:19px}.figureHeading span{font-size:13px;color:#62788b}th{font-weight:600;background:#eef1f4}summary{font-size:15px;font-weight:500}.notice{background:#f8f5ec;border-color:#c4ab72}.sub{font-size:14px}.downloads{font-size:14px}</style>''')
    page=page.replace('<a class="button light" href="figures/easy/counts_zh.pdf">下载简明图PDF</a>','<a class="button light" href="figures/academic/performance_354_zh.pdf">下载论文主图</a>')
    (out/'index.html').write_text(page,encoding='utf-8')
    save(out/'academic_revision_receipt.json',dict(status='FIGURES_AND_PAGE_READY',created_china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),previous_completion_receipt_sha256=sha(history/'completion_receipt.json'),statistics_unchanged=True,models=105,images=354,filtered_images=234,n_seeds=3,figure_rule='Mean bars with sample SD and all three raw seed points; no significance claims',new_inference=0,new_optimization=0,code_sha256=sha(__file__)))
    print(json.dumps(dict(status='ACADEMIC_VIEW_READY',url='http://127.0.0.1:8081/',out=str(folder)),ensure_ascii=False))
if __name__=='__main__':main()
