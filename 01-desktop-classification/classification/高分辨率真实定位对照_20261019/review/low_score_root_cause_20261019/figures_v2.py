"""Fixed-scale explanatory image plates; no prediction/training changes."""
import os
import sys
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(HERE/'mplconfig')
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE))
import diagnose as d
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from setup_style import setup_style
from visual_qa import audit_layout
setup_style(journal='general',lang='en')
plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,
    'savefig.bbox':None,'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
FIG=HERE/'figures_v2';FIG.mkdir(exist_ok=True)
issues={};manifest=[]


def save(fig,name):
    fig.canvas.draw()
    issues[name]=audit_layout(fig)
    for fmt in ('png','pdf','svg'):
        path=FIG/(name+'.'+fmt)
        assert not path.exists()
        fig.savefig(path,dpi=300,facecolor='white',bbox_inches=None)
        manifest.append(d.a.entry(path))
    with Image.open(FIG/(name+'.png')) as im:
        gray=im.convert('L').convert('RGB')
        path=FIG/(name+'_grayscale.png');gray.save(path,dpi=(300,300));manifest.append(d.a.entry(path))
    plt.close(fig)


def rectangle(ax,b,color,ls,lw=1.1):
    ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,
                           edgecolor=color,linestyle=ls,linewidth=lw))


def plates():
    held=d.a.read(HERE/'heldout_diagnosis.json')
    low=[r for r in held['gt_rows'] if r['category']=='low_score_iou_compatible']
    choose={}
    # Fixed deterministic representative: first seed in protocol order per GT.
    for row in low:
        choose.setdefault((row['id'],row['gt_index']),row)
    none=next(r for r in held['gt_rows'] if r['id']=='921e9af604d57f77' and r['seed']==26 and r['gt_index']==0)
    cases=[choose[k] for k in sorted(choose)]+[none]
    assert len(cases)==9
    legacy={r['id']:r for r in d.c.records()}
    rr={(r['id'],r['seed']):r for r in d.inputs()}
    d.write(HERE/'case_selection.json',dict(rule='All8unique IoU-compatible low-score targets, first available seed in protocol order, plus persistent no-candidate target. No favorable case selection.',cases=cases))
    for page in range(3):
        fig,axes=plt.subplots(3,4,figsize=(11.8,10.4),squeeze=False)
        fig.subplots_adjust(left=.038,right=.945,bottom=.085,top=.88,wspace=.09,hspace=.30)
        fig.suptitle(f'Low-score diagnosis: original images and fixed model responses ({page+1}/3)',x=.49,y=.985,fontsize=13)
        fig.text(.49,.954,'Blue solid: provided GT | orange dashed: diagnostic candidate | x: assigned center cell | +: candidate peak cell',ha='center',fontsize=9)
        last=None
        for rowi,case in enumerate(cases[page*3:page*3+3]):
            rec=legacy[case['id']];record=rr[(case['id'],case['seed'])]
            d.a.verify(dict(path=rec['path'],sha256=rec['sha256']))
            image=np.asarray(Image.open(rec['path']).convert('RGB'))
            gt=rec['boxes'][case['gt_index']];w,h=rec['width'],rec['height']
            with np.load(record['center_heatmap'],allow_pickle=False) as z:
                raw=d.c.original_predictions(d.a.decode448(z,threshold=0.,nms=1.),w,h,448)
                cells=d.peak_cells(z)
                j=next(i for i,(y,x) in enumerate(cells) if x==case['candidate_x'] and y==case['candidate_y'])
                pred=d.a.boxes(raw)[j]
                center=z['center_probability'].copy();curve=1/(1+np.exp(-z['curve_logits'][0]))
            cx,cy=(np.asarray(gt[:2])+np.asarray(gt[2:]))/2
            span=max(gt[2]-gt[0],gt[3]-gt[1])*2.2
            # Preserve source scale; coordinates shown are original pixels.
            xmin=max(0,cx-span/2);xmax=min(w,cx+span/2)
            ymin=max(0,cy-span/2);ymax=min(h,cy+span/2)
            rowaxes=axes[rowi]
            for col,ax in enumerate(rowaxes):
                ax.set_xticks([]);ax.set_yticks([])
                ax.spines[['top','bottom','left','right']].set_visible(False)
                if col in (0,1):ax.imshow(image,extent=(0,w,h,0),interpolation='nearest')
                else:
                    last=ax.imshow(center if col==2 else curve,extent=(0,w,h,0),vmin=0,vmax=1,cmap='cividis',interpolation='nearest')
                if col==0:
                    for b in rec['boxes']:rectangle(ax,b,'#0072B2','-')
                else:
                    rectangle(ax,gt,'#0072B2','-')
                rectangle(ax,pred,'#D55E00','--')
                if col>0:
                    ax.set_xlim(xmin,xmax);ax.set_ylim(ymax,ymin)
                if col==2:
                    ax.plot((case['positive_x']+.5)*w/112,(case['positive_y']+.5)*h/112,'x',color='white',ms=7,mew=1.5)
                    ax.plot((case['candidate_x']+.5)*w/112,(case['candidate_y']+.5)*h/112,'+',color='#D55E00',ms=8,mew=1.5)
                title=['Full original + boxes','Same crop + boxes','Center response [0,1]','Curve response [0,1]'][col]
                if rowi==0:
                    pos=ax.get_position()
                    fig.text((pos.x0+pos.x1)/2,.919,title,ha='center',fontsize=10)
            ax=rowaxes[0]
            ax.text(0,1.025,Path(rec['path']).name+' | seed '+str(case['seed']),transform=ax.transAxes,fontsize=8,ha='left')
            text=f"candidate score={case['candidate_score']:.3f} | IoU={case['candidate_iou']:.3f} | GT-center score={case['positive_cell_probability']:.3f}"
            if case['compatible_top10_count']==0:text+=' | no IoU >0.5 top10'
            rowaxes[1].text(0,-.055,text,transform=rowaxes[1].transAxes,fontsize=8,ha='left')
        cbax=fig.add_axes([.957,.16,.012,.67]);fig.colorbar(last,cax=cbax,ticks=[0,.25,.5,.75,1])
        fig.text(.49,.026,'Post-hoc historical OOF diagnostic. Candidate uses GT hindsight; it is not an adopted prediction.\nProvided rectangle center is not a physical vortex center. Curve responses have no expert pixel-level truth.',ha='center',fontsize=9)
        save(fig,f'failure_plate_{page+1}')


def comparison():
    held=d.a.read(HERE/'heldout_diagnosis.json')
    total=d.a.read(HERE/'train_vs_heldout.json')
    train=total['training_gt_rows']
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.8))
    fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.84,wspace=.3)
    ax=axes[0]
    for rows,label,color,style in [(train,'Training fit (270 repeats)','#0072B2','-'),
                                 (held['gt_rows'],'Held-out dates (135 repeats)','#D55E00','--')]:
        vals=np.sort([r['positive_cell_probability'] for r in rows])
        ax.step(np.r_[0,vals,1],np.r_[0,np.arange(1,len(vals)+1)/len(vals),1],where='post',label=label,color=color,ls=style)
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Response at the assigned GT center cell',ylabel='Cumulative fraction')
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.20),fontsize=8,frameon=False)
    ax.set_title('a  Center response gap',loc='left',pad=32)
    ax=axes[1]
    pair=[]
    for fold in range(3):
        for seed in d.c.SEEDS:
            tv=d.a.pooled([r for r in total['training_image_metrics'] if r['fold']==fold and r['seed']==seed])['f1']
            hv=d.a.pooled([r for r in held['image_rows'] if r['fold']==fold and r['seed']==seed])['f1']
            ax.plot([0,1],[tv,hv],color=['#0072B2','#D55E00','#009E73'][fold],marker=['o','s','^'][d.c.SEEDS.index(seed)],alpha=.7,lw=1)
            pair.append(dict(fold=fold,seed=seed,training_f1=tv,heldout_f1=hv))
    ax.set(xticks=[0,1],xticklabels=['Training fit','Held-out dates'],ylabel='Box F1 (score >=0.3, IoU >0.5)',xlim=(-.15,1.15),ylim=(0,1.04))
    ax.set_title('b  Nine fixed-model comparisons',loc='left',pad=32)
    fig.text(.51,.06,'Training fit is resubstitution, not validation. Same 39 images / 45 boxes reused across models.\nLines connect the same model; date-fold colors and seed shapes distinguish the nine models. No significance claim.',ha='center',fontsize=8)
    d.csv_write(HERE/'train_heldout_paired_f1_v2.csv',pair)
    save(fig,'training_vs_heldout')


if __name__=='__main__':
    d.write(HERE/'figure_contract_v2.json',dict(
        claim='Training fit is high while heldout-date confidence is low; inspect every low-score target without rescaling response magnitudes.',
        evidence=['Eight unique IoU-compatible low-score GT','One persistent no-candidate GT','All nine fixed models: CPU training resubstitution versus signed OOF caches'],
        layout='3 image plates, each3rows x4columns; one2panel empiricalCDF/pairedF1',backend='Python matplotlib',
        units='native pixels; all heatmaps absolute0..1; no per-case normalization',exports='300dpi PNG, PDF type42, SVG editable text, grayscale PNG',
        warning='No new models, thresholds, candidate adoption, independent validation, or real curve ground truth.'))
    plates();comparison()
    d.write(HERE/'figure_programmatic_audit_v2.json',issues)
    d.write(HERE/'figure_exports_v2.json',manifest)
    print(json.dumps(dict(figures=4,actual_views_pending=8,issues=issues),ensure_ascii=False))
