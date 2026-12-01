"""Repair overlapping seed labels only; immutable numerical source unchanged."""
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import make_report_figures_v1 as f


def main():
    before=f.audit.entry(f.OUT/'paired_metrics_source.csv')
    history=f.REVIEW/'figure_history/v1';history.mkdir(parents=True,exist_ok=True)
    saved=[]
    for suffix in ('.png','_grayscale.png','.pdf','.svg'):
        p=f.OUT/('paired_metrics'+suffix);destination=history/p.name
        assert not destination.exists();shutil.copy2(p,destination)
        assert f.audit.sha(p)==f.audit.sha(destination);saved.append(f.audit.entry(destination))
    f.setup_style(journal='nature',lang='en')
    plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'savefig.bbox':None,
                         'font.family':['Arial','DejaVu Sans'],'font.size':8,'axes.labelsize':8,
                         'xtick.labelsize':7,'ytick.labelsize':7,'svg.fonttype':'none','pdf.fonttype':42})
    data=f.audit.read(f.REVIEW/'numeric_audit_v1.json')['metrics']['iou']
    data=[r for r in data if r['strict_iou']==.5]
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.3))
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.73,wspace=.40)
    for j,(ax,key) in enumerate(zip(axes,('precision','recall','f1'))):
        for i,(seed,marker) in enumerate(zip(f.SEEDS,('o','s','^'))):
            y=[next(r[key] for r in data if r['arm']==arm and r['seed']==seed) for arm in f.ARMS]
            x=np.array([0.,1.])+(i-1)*.045
            ax.plot(x,y,color='.7',lw=.85,zorder=1)
            for k,color in enumerate((f.BLUE,f.ORANGE)):
                ax.scatter(x[k],y[k],color=color,marker=marker,s=28,edgecolors='white',linewidths=.35,zorder=3)
        ax.set(xlim=(-.3,1.3),ylim=(0,1.04),xticks=(0,1),xticklabels=('224','448'),
               xlabel='Input adaptation',ylabel=key.capitalize())
        ax.set_yticks((0,.25,.5,.75,1.));ax.set_title('abc'[j],loc='left',fontweight='bold')
    handles=[Line2D([0],[0],color='.3',marker=m,ls='none',markersize=4,label=f'Seed {s}')
             for s,m in zip(f.SEEDS,('o','s','^'))]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.87),ncol=3,frameon=False,fontsize=8)
    fig.suptitle('Held-out real localization at strict IoU > 0.50',y=.97,fontsize=10)
    fig.text(.5,.035,'39 images / 45 provided boxes; points = 3 paired fine-tuning seeds, shared pretrained source.',ha='center',fontsize=7)
    f.export(fig,'paired_metrics')
    assert f.audit.sha(f.OUT/'paired_metrics_source.csv')==before['sha256']
    f.audit.write_json(f.REVIEW/'paired_label_repair_v2.json',dict(status='RERENDERED_PENDING_COLOR_GRAY_READ',
        reason='Actual color and grayscale read found overlapping seed26/42 text labels in v1; replace text with seed-shape legend.',
        preserved_versions=saved,source_csv=before,unchanged_training_binding=f.audit.EXPECTED_BINDING,
        script=f.audit.entry(__file__),programmatic_layout=f.LAYOUT,
        outputs=[f.audit.entry(f.OUT/('paired_metrics'+s)) for s in ('.png','_grayscale.png','.pdf','.svg')]))


if __name__=='__main__':main()
