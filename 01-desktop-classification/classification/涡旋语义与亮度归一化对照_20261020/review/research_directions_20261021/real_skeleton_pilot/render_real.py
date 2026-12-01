import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator
from PIL import Image
from real_core import dump, sha


def render(root,protocol):
    sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
    from visual_qa import audit_layout
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,
                         'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    out=root/'results'; figs=root/'figures'; figs.mkdir(exist_ok=True)
    images={r['id']:r for r in json.loads((root/'images_manifest.json').read_text(encoding='utf-8'))['records']}
    boxes={r['id']:r['boxes'] for r in json.loads((root/'evaluation_boxes.json').read_text(encoding='utf-8'))['records']}
    sources,layout=[],[]
    def save(fig,name):
        issues=audit_layout(fig)
        layout.append(dict(figure=name,issues=issues,actual_visual_review_pending=True))
        if any(x[0]=='FAIL' for x in issues):
            raise AssertionError(f'Glyph/layout failure: {issues}')
        for fmt in ('png','pdf','svg'):
            fig.savefig(figs/f'{name}.{fmt}',dpi=300)
        with Image.open(figs/f'{name}.png') as im:
            im.convert('L').save(figs/f'{name}_grayscale.png',dpi=(300,300))
        plt.close(fig)
    for case_i,case in enumerate(protocol['selected_visual_cases']):
        record=images[case['id']]
        dat=np.load(out/'maps'/f"{case['id']}.npz",allow_pickle=False)
        gray=dat['gray']/255
        h,w=gray.shape
        b=np.array(boxes[case['id']])
        center=(b[:,:2].min(axis=0)+b[:,2:].max(axis=0))/2
        span=max(np.ptp(b[:,[0,2]]),np.ptp(b[:,[1,3]]))*1.7
        span=max(span,50.)
        lim=(center[0]-span/2,center[0]+span/2,center[1]-span/2,center[1]+span/2)
        fig,axes=plt.subplots(2,3,figsize=(10.5,7.3))
        fig.subplots_adjust(left=.055,right=.985,bottom=.08,top=.91,wspace=.22,hspace=.28)
        fig.suptitle(Path(record['path']).name+' | fixed whole-image extraction',fontsize=11,y=.975)
        methods=[None,'E0_local_contrast','E1_sato_ridge']
        colors=[None,'#D55E00','#0072B2']
        for row in range(2):
            for col,method in enumerate(methods):
                ax=axes[row,col]
                ax.imshow(gray,cmap='gray',vmin=0,vmax=1,origin='upper',interpolation='nearest')
                if method:
                    yy,xx=np.nonzero(dat[method+'__nominal__skeleton'])
                    ax.scatter(xx,yy,s=.55 if row==0 else 2.5,c=colors[col],marker='.',linewidths=0)
                for box in b:
                    rect=Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,edgecolor='white',
                                   linewidth=.8,linestyle='--')
                    rect.set_path_effects([pe.withStroke(linewidth=1.35,foreground='black')])
                    ax.add_patch(rect)
                if row==0:
                    ax.set_xlim(-.5,w-.5); ax.set_ylim(h-.5,-.5)
                else:
                    ax.set_xlim(lim[0],lim[1]); ax.set_ylim(lim[3],lim[2])
                ax.set_aspect('equal'); ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.set_xlabel('x (native pixels)')
                if col==0: ax.set_ylabel('y (native pixels)')
                title=('Raw' if method is None else ('E0 local contrast' if col==1 else 'E1 Sato ridge'))
                ax.set_title(f"{chr(97+row*3+col)}  {title} | {'whole field' if row==0 else 'posthoc detail'}",loc='left',pad=5)
        fig.text(.5,.022,'Dashed boxes: historical annotations, display only. Detail views do not enter extraction.',
                 ha='center',fontsize=8)
        name=f'case_{case_i+1:02d}_{Path(record["path"]).stem}'
        save(fig,name)
        sources.append(dict(figure=name,image_id=case['id'],original_path=record['path'],source_sha256=record['sha256'],
                            map_sha256=sha(out/'maps'/f"{case['id']}.npz"),
                            display_boxes=json.dumps(boxes[case['id']]),detail_extent=json.dumps(lim),
                            extraction_used_box=False))
    with (out/'whole_repeatability.csv').open(encoding='utf-8-sig',newline='') as f:
        stability=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.8))
    fig.subplots_adjust(left=.065,right=.985,bottom=.20,top=.80,wspace=.30)
    scatter_sources=[]
    for ax,view,title in zip(axes,('gamma07','gamma13','noise001'),('Gamma 0.7','Gamma 1.3','Noise SD 0.01')):
        look={(r['id'],r['method']):r for r in stability if r['view']==view}
        x,y=[],[]
        for image_id in images:
            a,b=look[image_id,'E0_local_contrast']['f1'],look[image_id,'E1_sato_ridge']['f1']
            if a=='' or b=='':
                continue
            x.append(float(a));y.append(float(b))
            scatter_sources.append(dict(image_id=image_id,view=view,E0_repeatability_f1=float(a),E1_repeatability_f1=float(b)))
        ax.scatter(x,y,s=17,facecolor='#0072B2',edgecolor='white',linewidth=.3,alpha=.8)
        ax.plot([0,1],[0,1],color='.5',linestyle='--',linewidth=.8,zorder=0)
        ax.set_xlim(-.02,1.02);ax.set_ylim(-.02,1.02);ax.set_aspect('equal')
        ax.set_xlabel('E0 skeleton repeatability');ax.set_ylabel('E1 skeleton repeatability')
        ax.set_title(title+f' (n={len(x)})',loc='left')
        ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1])
    fig.suptitle('Whole-image skeleton repeatability within 3 pixels',fontsize=11,y=.96)
    fig.text(.5,.87,'39 historical images / 28 dates; neither skeleton is ground truth',ha='center',fontsize=9)
    fig.text(.5,.045,'Each point is one image. This is not aurora detection F1; no significance or independent-event claim.',
             ha='center',fontsize=8)
    save(fig,'repeatability')
    for name,rows in [('case_sources.csv',sources),('repeatability_source.csv',scatter_sources)]:
        with (figs/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump(figs/'layout_audit.json',dict(records=layout,actual_visual_QA=False,
                                    imageplate_svg_contains_source_raster_photographs=True,
                                    claim='Editable vector labels and skeleton points with embedded source grayscale photos; not wholly-vector imagery'))
