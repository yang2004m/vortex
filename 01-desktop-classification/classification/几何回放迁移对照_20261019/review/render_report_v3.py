"""Figures from fixed-source CSV/NPZ/results. Rendering never changes a model."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import replay_experiment as x
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
SKILL=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
sys.path.insert(0,str(SKILL))
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout

BLUE='#0072B2'; ORANGE='#D55E00'; GREEN='#009E73'
OUT=ROOT/'reports/figures'
SOURCES=ROOT/'reports/figure_sources'
LAYOUT=[]; EXPORTED=[]


def save(fig,name,size):
    fig.canvas.draw()
    issues=audit_layout(fig)
    LAYOUT.append(dict(figure=name,issues=issues))
    if any(level=='FAIL' for level,_ in issues):
        raise RuntimeError('Figure layout failure: '+str(issues))
    paths=export_figure(fig,str(OUT/name),formats=('png','pdf','svg'),dpi=300,size_inches=size,grayscale_preview=True,tight=False)
    EXPORTED.extend(paths);plt.close(fig)


def fig1(summary):
    rows=summary['seed_metrics']
    x.write_csv(SOURCES/'real_metrics.csv',['arm','seed','tp','fp','fn','gt_count','precision','recall','f1'],rows)
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.7))
    for ax,key in zip(axes,('precision','recall','f1')):
        for j,seed in enumerate(x.SEEDS):
            control=next(r[key] for r in rows if r['arm']=='ordinary_control_reused' and r['seed']==seed)
            replay=next(r[key] for r in rows if r['arm']=='geometry_replay' and r['seed']==seed)
            ax.plot([j-.14,j+.14],[control,replay],color='.65',lw=1,zorder=1)
            ax.scatter(j-.14,control,s=32,c=BLUE,marker='o',label='Ordinary G1' if j==0 else None,zorder=3)
            ax.scatter(j+.14,replay,s=32,c=ORANGE,marker='s',label='Geometry replay' if j==0 else None,zorder=3)
            ax.annotate(f'{control:.3f}',(j-.14,control),xytext=(-6,-13),textcoords='offset points',ha='right',fontsize=7,color=BLUE)
            ax.annotate(f'{replay:.3f}',(j+.14,replay),xytext=(6,8),textcoords='offset points',ha='left',fontsize=7,color=ORANGE)
        ax.set(ylim=(0,1.06),xlim=(-.7,2.7),xticks=range(3),xticklabels=[str(s) for s in x.SEEDS],xlabel='Fine-tuning seed',ylabel=key.capitalize())
        ax.grid(axis='y',color='.9',lw=.5);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.925),ncol=2,frameon=False)
    fig.suptitle('Historical positive-only OOF localization',y=1.03,fontsize=11)
    fig.text(.5,.015,'Per seed: pool all 39 images / 45 boxes; strict IoU > 0.5; score >= 0.3. No threshold or weight selection.',ha='center',fontsize=7)
    fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.80,wspace=.38)
    # Suptitle deliberately kept inside the fixed final canvas.
    fig._suptitle.set_y(.995)
    save(fig,'fig1_real_oof',(8.4,3.7))


def fig2(summary):
    new=summary['replay_retention']; prior=summary['prior_control_and_source_retention']
    source=next(r for r in prior if r['stage']=='source')
    pairs=[]
    for fold in range(3):
        for seed in x.SEEDS:
            a=next(r for r in prior if r['stage']=='adapted' and r['fold']==fold and r['seed']==seed)
            b=next(r for r in new if r['fold']==fold and r['seed']==seed)
            pairs.append(dict(fold=fold,seed=seed,control_curve_f1=a['curve_pixel_f1'],replay_curve_f1=b['curve_pixel_f1'],
                              control_axial_degrees=a['axial_mean_error_degrees'],replay_axial_degrees=b['axial_mean_error_degrees']))
    x.write_csv(SOURCES/'retention_pairs.csv',list(pairs[0]),pairs)
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.8))
    for ax,key,unit,source_key in zip(axes,('curve_f1','axial_degrees'),('Curve pixel F1','Axial angle MAE (degrees)'),('curve_pixel_f1','axial_mean_error_degrees')):
        a=[r['control_'+key] for r in pairs];b=[r['replay_'+key] for r in pairs]
        for j,(p,q) in enumerate(zip(a,b)):
            ax.plot([j-.1,j+.1],[p,q],color='.7',lw=.8,zorder=1)
        ax.scatter(np.arange(9)-.1,a,c=BLUE,marker='o',s=25,label='Ordinary G1',zorder=3)
        ax.scatter(np.arange(9)+.1,b,c=ORANGE,marker='s',s=25,label='Geometry replay',zorder=3)
        ax.axhline(source[source_key],color='.2',ls='--',lw=1,label='Source G1 before adaptation',zorder=2)
        ax.set(xticks=np.arange(9),xticklabels=[f"{r['fold']}/{r['seed']}" for r in pairs],ylabel=unit,xlabel='Held-out fold / fine-tuning seed',xlim=(-.6,8.6))
        ax.tick_params(axis='x',labelrotation=45,labelsize=7)
        ax.set_ylim(0,1.04 if key=='curve_f1' else max(15,max(a+b)*1.15))
        ax.grid(axis='y',color='.9',lw=.5);ax.set_axisbelow(True)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.97),ncol=3,frameon=False,fontsize=8)
    fig.text(.5,.015,'Same 256 synthetic validation images; descriptive retention check only. This does not measure real-aurora curve accuracy.',ha='center',fontsize=7)
    fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.82,wspace=.28)
    save(fig,'fig2_retention',(8.4,3.8))


def fig3(summary):
    rows=[]; series={k:[] for k in ('real_detection_loss','aux_curve','aux_axial')}
    for final in summary['finals']:
        saved=x.torch.load(final['path'],map_location='cpu',weights_only=False)
        for k in series:series[k].append([r[k] for r in saved['history']])
        rows += [dict(fold=final['fold'],seed=final['seed'],**{k:h[k] for k in ('step','real_detection_loss','aux_curve','aux_axial','loss')}) for h in saved['history']]
        del saved
    x.write_csv(SOURCES/'training_steps.csv',list(rows[0]),rows)
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.4))
    for ax,(key,values),color in zip(axes,series.items(),(BLUE,ORANGE,GREEN)):
        matrix=np.asarray(values);mean=matrix.mean(0);sd=matrix.std(0,ddof=1);steps=np.arange(1,601)
        ax.fill_between(steps,np.maximum(0,mean-sd),mean+sd,color=color,alpha=.18,lw=0)
        ax.plot(steps,mean,color=color,lw=1)
        ax.set(xlabel='Optimizer update',ylabel=key.replace('_',' ').capitalize(),xlim=(-5,615),ylim=(0,None))
        ax.grid(axis='y',color='.9',lw=.5)
    fig.text(.5,.02,'Mean +/- sample SD over nine fold/seed runs, for training diagnostics only; not confidence intervals over independent events.',ha='center',fontsize=7)
    fig.subplots_adjust(left=.08,right=.98,bottom=.21,top=.95,wspace=.38)
    save(fig,'fig3_training',(8.4,3.4))


def draw_boxes(ax,boxes,color,style,width=1.5):
    for b in boxes:
        ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=color,lw=width,ls=style,
                              path_effects=[pe.Stroke(linewidth=width+1,foreground='black'),pe.Normal()]))


def cases(summary):
    chosen=x.read(ROOT/'data/case_selection.json');records={r['id']:r for r in x.records()}
    oof=x.read(ROOT/'results/oof_records.json')['records'];source_rows=[]
    for number,id in enumerate(chosen['ids'],1):
        r=records[id]
        assert x.sha256(r['path'])==r['sha256']
        with Image.open(r['path']) as im:image=np.asarray(im.convert('RGB'))
        ordinary=next(v for v in oof if v['id']==id and v['seed']==2026 and v['arm']=='ordinary_control_reused')
        replay=next(v for v in oof if v['id']==id and v['seed']==2026 and v['arm']=='geometry_replay')
        fig,axes=plt.subplots(1,3,figsize=(9,3.65))
        for ax in axes:
            ax.imshow(image,origin='upper');ax.set_xlim(0,r['width']);ax.set_ylim(r['height'],0);ax.set_aspect('equal');ax.axis('off')
            draw_boxes(ax,r['boxes'],'#56B4E9','--',1.25)
        axes[0].set_title('Provided GT (dashed)',fontsize=10)
        for ax,value,color,label in ((axes[1],ordinary,BLUE,'Ordinary G1'),(axes[2],replay,ORANGE,'Geometry replay')):
            draw_boxes(ax,[[p[k] for k in ('x1','y1','x2','y2')] for p in value['predictions_native']],color,'-',1.7)
            ax.set_title(label+' (solid)',fontsize=10)
            ax.text(.02,.02,f"TP {value['tp']}   FP {value['fp']}   FN {value['fn']}",transform=ax.transAxes,ha='left',va='bottom',color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.7,pad=3,edgecolor='none'))
            for p in value['predictions_native']:
                ax.text(p['x1'],max(18,p['y1']-5),f"{p['score']:.2f}",ha='left',va='bottom',fontsize=7,color='white',clip_on=True,bbox=dict(facecolor='black',alpha=.65,pad=1,edgecolor='none'))
        fig.suptitle(f"{id}   date {r['date']}   held-out fold {r['fold']} / seed 2026",y=.98,fontsize=10)
        fig.text(.5,.025,'Hash-preselected example. Native coordinates; score >= 0.3; strict IoU > 0.5. GT never enters model inference.',ha='center',fontsize=7)
        fig.subplots_adjust(left=.01,right=.99,bottom=.10,top=.84,wspace=.035)
        save(fig,f'case_{number}',(9,3.65))
        source_rows.append(dict(id=id,date=r['date'],fold=r['fold'],seed=2026,truth=json.dumps(r['boxes']),ordinary_predictions=json.dumps(ordinary['predictions_native']),replay_predictions=json.dumps(replay['predictions_native']),
                                ordinary_final_sha256=ordinary['final_sha256'],replay_final_sha256=replay['final_sha256'],image_sha256=r['sha256']))
    x.write_csv(SOURCES/'case_boxes.csv',list(source_rows[0]),source_rows)


def main():
    setup_style(journal='general',lang='en',use_sciplots=False)
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'font.sans-serif':['Arial','DejaVu Sans'],
                         'figure.constrained_layout.use':False,'figure.autolayout':False,'savefig.bbox':None})
    OUT.mkdir(parents=True,exist_ok=True);SOURCES.mkdir(parents=True,exist_ok=True)
    summary=x.read(ROOT/'results/summary.json')
    assert x.read(ROOT/'review/result_verification.json')['status']=='PASS'
    fig1(summary);fig2(summary);fig3(summary);cases(summary)
    x.atomic_json(ROOT/'review/figure_layout_audit.json',dict(status='PASS' if not any(level=='FAIL' for r in LAYOUT for level,_ in r['issues']) else 'FAIL',figures=LAYOUT,source_sha256=x.sha256(__file__),exports=[x.entry(p) for p in EXPORTED],rendered_utc=x.utc_now(),actual_visual_review_pending=True))
    print(json.dumps(dict(figures=7,export_files=len(EXPORTED)),ensure_ascii=False))


if __name__=='__main__':main()
