"""Render only after numeric audit: fixed-case images, no model inference."""
import sys,os,json,csv
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from study import *
os.environ['MPLCONFIGDIR']=str(ROOT/'review/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout

OUT=ROOT/'reports/figures'
ARMS=(CONTROL,ARM);COLORS=('#0072B2','#D55E00');LABELS=('448 control','448 path-pair')
LAYOUT=[]


def source_csv(name,rows):
    csvfile(OUT/(name+'_source.csv'),rows)


def export(fig,name):
    issues=audit_layout(fig);LAYOUT.append(dict(figure=name,issues=issues))
    assert not any(level=='FAIL' for level,msg in issues),issues
    assert not (OUT/(name+'.png')).exists(),'Existing render retained; use separately versioned repair.'
    export_figure(fig,str(OUT/name),formats=('png','pdf','svg'),size_inches=tuple(fig.get_size_inches()),dpi=300,tight=False,grayscale_preview=False)
    with Image.open(OUT/(name+'.png')) as im:im.convert('L').save(OUT/(name+'_grayscale.png'),dpi=(300,300))
    plt.close(fig)


def paired(metrics):
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.5))
    fig.subplots_adjust(left=.085,right=.98,bottom=.25,top=.73,wspace=.4)
    markers=('o','s','^')
    for j,(ax,key) in enumerate(zip(axes,('precision','recall','f1'))):
        for i,seed in enumerate(SEEDS):
            yy=[next(r[key] for r in metrics if r['arm']==arm and r['seed']==seed) for arm in ARMS]
            xx=np.array([0.,1.])+(i-1)*.055
            ax.plot(xx,yy,color='.7',lw=.8,zorder=1)
            for k in range(2):ax.scatter(xx[k],yy[k],c=COLORS[k],marker=markers[i],s=25,zorder=3)
        ax.set(xlim=(-.25,1.25),ylim=(0,1.04),xticks=[0,1],xticklabels=['Control','Path-pair'],ylabel=key.capitalize())
        ax.set_yticks([0,.25,.5,.75,1]);ax.set_title('abc'[j],loc='left',fontweight='bold')
    fig.suptitle('Held-out date-group localization: strict IoU > 0.50',y=.97,fontsize=10)
    handles=[Line2D([0],[0],color='.3',marker=m,ls='',label=f'Seed {s}') for m,s in zip(markers,SEEDS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=3,frameon=False,fontsize=7)
    fig.text(.5,.055,'Each point = per-seed pooled 39 images / 45 GT. Shared pretrained source; three paired fine-tuning seeds.\nControl and path-pair use the same score 0.30 / NMS 0.30. Training-fit scores are not validation.',ha='center',fontsize=7)
    source_csv('paired_metrics',metrics);export(fig,'paired_metrics')


def tolerance(metrics):
    xx=(.1,.2,.3,.4,.5,.6,.7,.75,.8,.9)
    fig,ax=plt.subplots(figsize=(7.2,3.7));fig.subplots_adjust(left=.10,right=.97,bottom=.23,top=.8)
    for arm,color,marker,style,label in zip(ARMS,COLORS,('o','s'),('-','--'),LABELS):
        traces=[]
        for seed in SEEDS:
            yy=[next(r['f1'] for r in metrics if r['arm']==arm and r['seed']==seed and r['strict_iou']==x) for x in xx]
            traces.append(yy);ax.plot(xx,yy,color=color,ls=style,alpha=.25,lw=.7)
        ax.plot(xx,np.mean(traces,axis=0),color=color,marker=marker,ls=style,lw=1.4,ms=4,label=label)
    ax.axvline(.5,ls=':',color='.4',lw=.8)
    ax.set(xlim=(.08,.92),ylim=(0,1.02),xticks=xx,xlabel='Strict matching threshold: IoU > threshold',ylabel='Per-seed pooled F1')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.03),ncol=2,frameon=False)
    fig.text(.5,.055,'Bold = mean of 3 shared-source fine-tuning seeds; thin = each seed. Fixed predictions, score / NMS both 0.30.\nRelaxing the IoU criterion changes the evaluation, not the model.',ha='center',fontsize=7)
    source_csv('iou_tolerance',metrics);export(fig,'iou_tolerance')


def misses(targets):
    categories=['detected','iou_compatible_raw_below_0.3','no_iou_compatible_top10','competition_or_nms']
    labels=['Matched','Low-score IoU match','No IoU-compatible top10','Competition / NMS']
    colors=['#0072B2','#E69F00','#999999','#CC79A7'];hatches=['','//','xx','..']
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.5));fig.subplots_adjust(left=.13,right=.98,bottom=.26,top=.68,wspace=.38)
    source=[]
    for ai,arm in enumerate(ARMS):
        rr=[r for r in targets if r['arm']==arm];assert len(rr)==135
        left=0
        for category,label,color,hatch in zip(categories,labels,colors,hatches):
            count=sum(r['category']==category for r in rr)
            axes[0].barh(ai,count,left=left,color=color,hatch=hatch,edgecolor='white',height=.5)
            if count>=7:axes[0].text(left+count/2,ai,str(count),ha='center',va='center',fontsize=7,color='white' if category=='detected' else 'black')
            source.append(dict(arm=arm,category=category,count=count,total_repeated_GT=135));left+=count
        assert left==135
        yy=np.sort([r['positive_cell_probability'] for r in rr])
        axes[1].step(np.r_[0,yy,1],np.r_[0,np.arange(1,136)/135,1],where='post',color=COLORS[ai],ls=['-','--'][ai],label=LABELS[ai])
    axes[0].set(xlim=(0,137),ylim=(1.7,-.7),yticks=[0,1],yticklabels=['Control','Path-pair'],xlabel='GT presentations across 3 seeds')
    axes[0].set_title('a  Detection / missed-target breakdown',loc='left',fontsize=9)
    axes[1].set(xlim=(0,1),ylim=(0,1.02),xlabel='Assigned GT-center response',ylabel='Cumulative fraction')
    axes[1].set_title('b  Center response distribution',loc='left',fontsize=9)
    axes[1].legend(loc='lower right',fontsize=6.5,frameon=False)
    handles=[Rectangle((0,0),1,1,facecolor=c,hatch=h,label=l) for c,h,l in zip(colors,hatches,labels)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False,fontsize=7)
    fig.text(.5,.06,'135 presentations repeat the same 45 GT across 3 seeds; not 135 independent targets.\nRaw-top10 IoU uses GT hindsight, not a deployed rule. Assigned GT-center response differs from candidate peak score.',ha='center',fontsize=7)
    source_csv('miss_diagnosis_counts',source);source_csv('miss_diagnosis_gt',targets);export(fig,'miss_diagnosis')


def boxes(ax,record,row):
    for b in record['boxes']:ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,ec=COLORS[0],lw=1.1,ls='-'))
    for p in row['predictions_native']:ax.add_patch(Rectangle((p['x1'],p['y1']),p['x2']-p['x1'],p['y2']-p['y1'],fill=False,ec=COLORS[1],lw=1.1,ls='--'))


def plate(number,record,rows):
    seed=26;rr=[next(x for x in rows if x['id']==record['id'] and x['seed']==seed and x['arm']==arm) for arm in ARMS]
    verify(dict(path=record['path'],sha256=record['sha256'],bytes=Path(record['path']).stat().st_size))
    with Image.open(record['path']) as im:image=np.asarray(im.convert('RGB'))
    w,h=record['width'],record['height'];truth=np.asarray(record['boxes'])
    lo=truth[:,:2].min(0);hi=truth[:,2:].max(0);pad=max(hi-lo)*.7
    limits=(max(0,lo[0]-pad),min(w,hi[0]+pad),min(h,hi[1]+pad),max(0,lo[1]-pad))
    fig,axes=plt.subplots(3,2,figsize=(7.2,9.1));fig.subplots_adjust(left=.10,right=.89,top=.88,bottom=.13,hspace=.36,wspace=.25)
    source=[];mesh=None
    for col,row in enumerate(rr):
        with np.load(row['center_heatmap'],allow_pickle=False) as z:p=z['center_probability'].copy()
        for ri in range(3):
            ax=axes[ri,col]
            if ri<2:ax.imshow(image,extent=(0,w,h,0),interpolation='nearest')
            else:mesh=ax.imshow(p,extent=(0,w,h,0),vmin=0,vmax=1,cmap='cividis',interpolation='nearest')
            boxes(ax,record,row)
            if ri==0:ax.set_xlim(0,w);ax.set_ylim(h,0)
            else:ax.set_xlim(limits[:2]);ax.set_ylim(limits[2:])
            title=(f'{LABELS[col]} | TP {row["tp"]} FP {row["fp"]} FN {row["fn"]}' if ri==0 else
                   ('Identical GT-defined crop' if ri==1 else 'Absolute center response [0,1]'))
            ax.set_title('abcdef'[ri*2+col]+'  '+title,loc='left',fontsize=7)
            ax.set_xlabel('Native x (pixels)',fontsize=6.5);ax.set_ylabel('Native y (pixels)',fontsize=6.5)
            ax.tick_params(labelsize=6);ax.locator_params(axis='both',nbins=4)
        for gi,b in enumerate(record['boxes']):source.append(dict(id=record['id'],seed=seed,arm=row['arm'],kind='provided_GT',index=gi,x1=b[0],y1=b[1],x2=b[2],y2=b[3],score=None))
        for pi,pred in enumerate(row['predictions_native']):source.append(dict(id=record['id'],seed=seed,arm=row['arm'],kind='prediction',index=pi,**pred))
    cax=fig.add_axes([.925,.17,.017,.18]);fig.colorbar(mesh,cax=cax,ticks=[0,.5,1])
    fig.suptitle(f'Fixed case {number}: {record["id"]} | fold {record["fold"]} | seed 26',y=.985,fontsize=9)
    handles=[Line2D([0],[0],color=COLORS[0],lw=1.1,label='Provided GT: solid'),Line2D([0],[0],color=COLORS[1],lw=1.1,ls='--',label='Prediction: dashed, score >=0.30')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.945),ncol=2,frameon=False,fontsize=7)
    fig.text(.5,.036,'Four cases inherited from the SHA selection before stage1 training. Native coordinates and fixed absolute [0,1] heat scale.\nWhole date excluded from training; same GT-only crop. Counts use strict IoU >0.50. No extra local inference.',ha='center',fontsize=7)
    source_csv(f'case_{number}',source);export(fig,f'case_{number}')


def main():
    bound=read(ROOT/'review/render_binding.json');assert bound['script']['sha256']==sha(__file__)
    checked=read(ROOT/'review/numeric_audit.json');assert checked['status']=='PASS_LOCAL_NUMERIC_AUDIT' and not checked['independent_P2']
    assert checked['summary']['sha256']==sha(ROOT/'results/summary.json')
    summary=read(ROOT/'results/summary.json');rows=read(ROOT/'results/oof_records.json')['records']
    OUT.mkdir(parents=True,exist_ok=True);assert not list(OUT.glob('*.png'))
    with (ROOT/'review/gt_diagnosis.csv').open(encoding='utf-8-sig',newline='') as f:
        targets=list(csv.DictReader(f))
    for r in targets:r['positive_cell_probability']=float(r['positive_cell_probability'])
    profile=dict(images=39,provided_boxes=45,date_groups=28,arms=2,seeds=3,new_pretraining_seeds=0,
        OOF_image_rows=len(rows),GT_rows=len(targets),repeated_observations=True,
        metrics={k:dict(finite=all(np.isfinite(r[k]) for r in summary['seed_metrics']),minimum=min(r[k] for r in summary['seed_metrics']),maximum=max(r[k] for r in summary['seed_metrics'])) for k in ('precision','recall','f1')},
        source='Numeric audit verified; every seed separately pools39images/45GT; negative-only real dataset unavailable.')
    atomic_json(ROOT/'review/figure_data_profile.json',profile)
    setup_style(journal='nature',lang='en')
    plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'savefig.bbox':None,
        'font.family':['Arial','DejaVu Sans'],'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'legend.fontsize':8,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
    paired(summary['seed_metrics']);tolerance(summary['supplementary_iou_metrics']);misses(targets)
    selection=read(ROOT/'data/case_selection.json');assert selection['visual_seed']==26 and len(selection['ids'])==4
    for i,ident in enumerate(selection['ids'],1):plate(i,next(r for r in records() if r['id']==ident),rows)
    atomic_json(ROOT/'review/figure_layout_audit.json',LAYOUT)
    atomic_json(ROOT/'review/figure_exports.json',dict(figures=7,actual_views_pending=14,files=[entry(p) for p in sorted(OUT.iterdir()) if p.is_file()]))
    print(json.dumps(dict(status='RENDERED_PENDING_ACTUAL14VIEWS',figures=7,exports=28)),flush=True)


if __name__=='__main__':main()
