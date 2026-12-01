"""Render two diagnostic figures and a self-contained evidence report."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT=Path(__file__).absolute().parent.parent
os.environ['MPLCONFIGDIR']=str(ROOT/'review/mplconfig')
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
SCRIPTS=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
sys.path.insert(0,str(SCRIPTS))
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout


def read(rel):return json.loads((ROOT/rel).read_text('utf-8'))
def csvrows(rel):return list(csv.DictReader((ROOT/rel).open(encoding='utf-8-sig')))
def save(rel,obj):
    (ROOT/rel).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export_exact(fig, basename, size):
    # The skill's grayscale helper re-saves the color PNG with a tight bbox.
    # Keep the exact same canvas in all formats and preserve preview DPI.
    export_figure(fig,str(basename),formats=['png','pdf','svg'],dpi=300,
                  size_inches=size,grayscale_preview=False,tight=False)
    png=Path(str(basename)+'.png')
    Image.open(png).convert('L').save(str(basename)+'_grayscale.png',dpi=(300,300))
    assert Image.open(png).size==tuple(round(x*300) for x in size)


def main():
    setup_style(journal='nature',lang='en')
    plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,
        'savefig.bbox':None,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False})
    a=read('results/analysis.json')
    hard=csvrows('results/unique_gt_stability.csv')
    syn=csvrows('results/synthetic_target_sizes.csv')
    scans=csvrows('results/posthoc_threshold_scan.csv')
    rows=csvrows('results/per_gt_diagnostics.csv')
    save('review/figure_contract.json',dict(
        claim='The current bottleneck is missed real targets, with stable fold differences, scale mismatch and imperfect proposal localization; post hoc threshold adjustment cannot reach 0.70.',
        backend='matplotlib, exact 7.2-inch width, PNG300/PDF TrueType/SVG editable text plus grayscale',
        figure1=dict(layout='2 x 2 quantitative grid',panels=['Per-seed fold F1, not overall pooled F1','Retrospective scalar threshold sensitivity, no selected new metric','ECDF of real vs synthetic target support size','One point per real GT: median raw proposal IoU vs input size']),
        figure2=dict(layout='three image crops',selection='Outcome-selected diagnostic examples at fixed seed2026; not representative efficacy examples',
            viewport='GT-guided illustration crop only, never an inference crop',annotation='Existing provided box and frozen highest-IoU raw proposal; no invented labels'),
        eda='45 unique GT boxes, 3 repeated fine-tuning seeds, 2275 synthetic targets in3600 replay images; unequal counts and meanings disclosed',
        statistics='No confidence intervals/significance claims; fine-tuning seeds share source and cases; no independent observations assumption',
        alternative='Separate single panels; 2x2 grid is compact and retains independent panel questions'))
    colors=['#0072B2','#D55E00','#009E73'];markers=['o','s','^'];styles=['-','--',':']
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.9))
    fig.subplots_adjust(left=.095,right=.98,bottom=.21,top=.9,wspace=.36,hspace=.53)
    fig.suptitle('Why real localization F1 remains below 0.70',x=.52,y=.98,fontsize=12,weight='bold')
    ax=axs[0,0]
    for si,seed in enumerate((26,42,2026)):
        rr=[r for r in a['fold_metrics'] if r['seed']==seed]
        ax.scatter([r['fold']+(si-1)*.10 for r in rr],[r['f1'] for r in rr],s=30,c=colors[si],marker=markers[si],label=f'Seed {seed}',zorder=3)
    ax.axhline(.7,c='.4',lw=.8,ls='--');ax.set(xlim=(-.4,2.4),ylim=(0,1),xticks=[0,1,2],xticklabels=['Fold 0','Fold 1','Fold 2'],ylabel='Within-fold F1',xlabel='15 provided GT boxes per fold')
    ax.set_title('a  Stable failure on one held-out date fold',loc='left',pad=10)
    ax.legend(loc='upper left',ncol=1,frameon=False,handletextpad=.4,borderpad=.2)
    ax=axs[0,1]
    for si,seed in enumerate((26,42,2026)):
        rr=[r for r in scans if int(r['seed'])==seed]
        ax.plot([float(r['threshold']) for r in rr],[float(r['f1']) for r in rr],c=colors[si],ls=styles[si],lw=1.1)
    ax.axhline(.7,c='.4',lw=.8,ls='--');ax.axvline(.3,c='.5',lw=.8,ls=':')
    ax.text(.32,.89,'Locked 0.30',fontsize=7,color='.3')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Objectness threshold (diagnostic only)',ylabel='39-image pooled F1 per seed')
    ax.set_title('b  Hindsight threshold scans stay below 0.70',loc='left',pad=10)
    ax=axs[1,0]
    for records,key,c,ls,label in [(hard,'sqrt_area224','#0072B2','-',f'Real GT (n=45)'),(syn,'sqrt_area224','#D55E00','--',f'Synthetic target (n={len(syn)})')]:
        x=np.sort([float(r[key]) for r in records]);y=np.arange(1,len(x)+1)/len(x)
        ax.step(x,y,where='post',color=c,ls=ls,lw=1.3,label=label)
    ax.set(xlim=(0,100),ylim=(0,1),xlabel='Square root of box area at 224 input (pixels)',ylabel='Cumulative fraction')
    ax.set_title('c  Synthetic targets have larger footprints',loc='left',pad=10)
    ax.legend(loc='lower right',frameon=False)
    ax=axs[1,1]
    for label,condition,c,marker in [('Missed in all 3 seeds',lambda n:n==0,'#D55E00','x'),('Detected in 1-2 seeds',lambda n:n in (1,2),'#888888','^'),('Detected in all 3 seeds',lambda n:n==3,'#0072B2','o')]:
        rr=[r for r in hard if condition(int(r['detected_seeds']))]
        ax.scatter([float(r['sqrt_area224']) for r in rr],[float(r['median_best_raw_iou']) for r in rr],s=20,c=c,marker=marker,label=label,alpha=.9)
    ax.axhline(.5,c='.4',lw=.8,ls='--')
    ax.set(xlim=(0,50),ylim=(-.035,1.035),yticks=np.arange(0,1.01,.2),xlabel='Real GT size at 224 input (pixels)',ylabel='Median best raw top-10 proposal IoU')
    ax.set_title('d  Size and localization both require attention',loc='left',pad=10)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='center',bbox_to_anchor=(.75,.105),frameon=False,fontsize=6.5,handletextpad=.3)
    fig.text(.095,.055,'Historical internal diagnostics: 39 positive images / 45 boxes; 3 shared-source fine-tuning seeds.',fontsize=7)
    fig.text(.095,.028,'Official score remains threshold 0.30 and strict IoU > 0.50. ECDFs compare different data/target semantics.',fontsize=7)
    issues={'bottlenecks':audit_layout(fig)}
    export_exact(fig,ROOT/'reports/figures/bottlenecks',(7.2,5.9))
    plt.close(fig)

    ids=['21efce1fd4c9baed','355e5150502613a8','582a02db8b9f4660']
    titles=['a  Box too large / misplaced','b  Good box, low objectness','c  No qualifying raw proposal']
    fig,axs=plt.subplots(1,3,figsize=(7.2,3.8))
    fig.subplots_adjust(left=.035,right=.98,bottom=.32,top=.80,wspace=.08)
    fig.suptitle('Three distinct failure modes on held-out Fold 0',x=.5,y=.97,fontsize=11,weight='bold')
    used=[]
    for ax,image_id,title in zip(axs,ids,titles):
        row=next(r for r in rows if r['id']==image_id and int(r['seed'])==2026 and int(r['gt_index'])==0)
        path=Path(row['image_path']);im=Image.open(path).convert('RGB')
        gt=np.asarray(json.loads(row['gt_box']),float);pred=np.asarray(json.loads(row['best_raw_box']),float)
        c=(gt[:2]+gt[2:])/2;half=70
        left=max(0,min(im.width-2*half,c[0]-half));top=max(0,min(im.height-2*half,c[1]-half))
        ax.imshow(im,origin='upper')
        ax.set(xlim=(left,left+2*half),ylim=(top+2*half,top));ax.set_axis_off()
        for b,col,ls in [(gt,'#56B4E9','-'),(pred,'#E69F00','--')]:
            ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,ec=col,lw=1.6,ls=ls))
        ax.set_title(title,fontsize=8.5,pad=6,loc='left')
        ax.text(.02,-.12,f"Score {float(row['best_raw_score']):.3f}; IoU {float(row['best_raw_iou']):.3f}",transform=ax.transAxes,fontsize=8)
        ax.text(.02,-.25,f"{row['date'].replace('DATE_','')} | {image_id[:8]}",transform=ax.transAxes,fontsize=7,color='.3')
        used.append(dict(id=image_id,seed=2026,gt_index=0,original_path=str(path),original_sha256=sha(path),
                         title=title,crop_native=[left,top,left+2*half,top+2*half],frozen_diagnostic_row=row))
    handles=[Line2D([0],[0],color='#56B4E9',lw=1.6,label='Provided GT (solid)'),Line2D([0],[0],color='#E69F00',lw=1.6,ls='--',label='Highest-IoU raw top-10 proposal (dashed)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.10),ncol=2,frameon=False,fontsize=7)
    fig.text(.035,.035,'Outcome-selected diagnostic crops; not inference crops, new labels, or representative efficacy examples.',fontsize=7)
    issues['diagnostic_cases']=audit_layout(fig)
    export_exact(fig,ROOT/'reports/figures/diagnostic_cases',(7.2,3.8))
    plt.close(fig)
    save('review/programmatic_layout.json',issues)
    save('review/diagnostic_case_selection.json',dict(selection='Fixed seed2026, three named failure modes on fold0; selected after outcomes, illustration only',cases=used))

    figdir=ROOT/'reports/figures'
    pdffonts=Path('C:/Program Files/MiKTeX/miktex/bin/x64/pdffonts.exe')
    fonts=[]
    for p in sorted(figdir.glob('*.pdf')):
        proc=subprocess.run([str(pdffonts),str(p)],capture_output=True,text=True,encoding='utf-8',errors='replace')
        assert proc.returncode==0 and 'Type 3' not in proc.stdout and 'TrueType' in proc.stdout
        fonts.append(dict(path=str(p),sha256=sha(p),exit_code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
    save('review/pdf_font_audit.json',dict(status='PASS',actual_pdffonts=str(pdffonts),files=fonts,no_type3=True))
    env=dict(os.environ);env['PATH']=str(pdffonts.parent)+os.pathsep+env['PATH']
    p=subprocess.run([sys.executable,'-B',str(SCRIPTS/'check_figure.py'),str(figdir),'--strict','--min-dpi','300'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
    (ROOT/'review/strict_figure_audit.log').write_bytes((p.stdout+'\n'+p.stderr).encode('utf-8'))
    save('review/strict_figure_audit.json',dict(exit_code=p.returncode,status='PASS' if p.returncode==0 else 'FAIL',files=[str(x) for x in figdir.iterdir()]))
    assert p.returncode==0,p.stdout+p.stderr
    print('Exported two figures (color/gray), actual PDF font checks and strict export audit PASS; visual inspection pending.',flush=True)


if __name__=='__main__':main()
