"""CPU-only follow-up checks and figure layout repair. No new fit or visual forward.
Added after the first results to test whether very high raw cosine hides score changes.
All initial case plates are preserved before re-rendering.
"""
from pathlib import Path
import csv,json,math,hashlib,shutil,os
import numpy as np
R=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'cache/matplotlib')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,rr):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def auc(y,s):
    d=s[y==1,None]-s[None,y==0];return float(((d>0)+.5*(d==0)).mean())
rows=read(R/'regions.json');images=read(R/'images.json');recmap={r['id']:r for r in images}
stages=['pre6','pre12','pre18','pre24','post6','post12','post18','post24']
train=np.array([j for j,r in enumerate(rows) if r['split']=='train' and r['kind']!='human_prediction'])
dev=np.array([j for j,r in enumerate(rows) if r['split']=='development' and r['kind']!='human_prediction'])
y=np.array([rows[j]['reference_positive'] for j in dev]);models=np.load(R/'linear_readouts.npz')
base={s:np.load(R/'features'/f'base_{s}.npz')['features'].astype(float) for s in stages}
summ=[];pairs=[];robust=[]
for gamma in [.8,1.2]:
    projected={}
    for s in stages:
        z=np.load(R/'features'/f'gamma{gamma}_{s}.npz');idx=z['indices'];x=z['features'].astype(float);mu=base[s][train].mean(axis=0)
        centered=(unit(x-mu)*unit(base[s][idx]-mu)).sum(axis=1)
        vals=[]
        for ident in sorted({rows[j]['image_id'] for j in idx}):
            v=float(np.mean(centered[[rows[j]['image_id']==ident for j in idx]]));vals.append(v)
            pairs.append(dict(stage=s,gamma=gamma,image_id=ident,centered_ROI_cosine=v))
        summ.append(dict(stage=s,gamma=gamma,median_centered_image_cosine=float(np.median(vals)),minimum_image_cosine=float(min(vals))))
        Z=unit((x@models[s+'_projection']-models[s+'_mean'])/models[s+'_scale']);projected[s]=(idx,Z)
        ids=np.array([int(np.flatnonzero(idx==j)[0]) for j in dev]);score=Z[ids]@models[s+'_coef'][0]+models[s+'_intercept'][0]
        robust.append(dict(stage=s,gamma=gamma,development_control_AUROC=auc(y,score),CPU_new_fits=0))
    for label,keys in [('pre_fusion',stages[:4]),('post_fusion',stages[4:])]:
        idx=projected[keys[0]][0];z=np.concatenate([projected[s][1] for s in keys],axis=1)
        z=unit((z@models[label+'_projection']-models[label+'_mean'])/models[label+'_scale'])
        ids=np.array([int(np.flatnonzero(idx==j)[0]) for j in dev]);score=z[ids]@models[label+'_coef'][0]+models[label+'_intercept'][0]
        robust.append(dict(stage=label,gamma=gamma,development_control_AUROC=auc(y,score),CPU_new_fits=0))
csvout(R/'brightness_centered_per_image.csv',pairs);csvout(R/'brightness_centered_summary.csv',summ);csvout(R/'fixed_readout_brightness_rank.csv',robust)
fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for ax,g in zip(axs,[.8,1.2]):
    for si,s in enumerate(stages):
        v=[r['centered_ROI_cosine'] for r in pairs if r['stage']==s and r['gamma']==g]
        ax.scatter(si+np.random.default_rng(26).uniform(-.12,.12,len(v)),v,s=11,alpha=.6,color='#0072B2' if s.startswith('pre') else '#D55E00')
        ax.plot([si-.15,si+.15],[np.median(v)]*2,color='black',lw=2)
    ax.set_xticks(range(8),stages,rotation=45);ax.set(ylim=(-1.02,1.02),title=f'Gamma {g}; train-mean-centered features',ylabel='Paired ROI cosine, then mean within image')
for ext in ['png','pdf']:fig.savefig(R/f'04_centered_brightness.{ext}',dpi=300)
plt.close(fig)
# Preserve initial figures with a manifest before layout correction.
hist=R/'figure_history_initial';hist.mkdir(exist_ok=True)
initial=[]
for p in [R/'03_human_boxes.png',R/'03_human_boxes.pdf',*sorted((R/'cases').glob('*_plate.png'))]:
    dest=hist/p.name;assert not dest.exists();shutil.copy2(p,dest)
    initial.append(dict(path=str(dest.relative_to(R)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
dump(hist/'manifest.json',dict(reason='Initial case reference title clipped at left; similarity panel points touched upper edge. Original computations unchanged.',entries=initial))
human=list(csv.DictReader((R/'human_box_feature_descriptors.csv').open(encoding='utf-8-sig')))
geom={r['key']:r for r in csv.DictReader((R/'region_geometry.csv').open(encoding='utf-8-sig'))}
fig,axs=plt.subplots(1,2,figsize=(10.5,4.8),layout='constrained')
for j,label in enumerate(['correct','incorrect']):
    rr=[r for r in rows if r['kind']=='human_prediction' and r['human_judgment']==label]
    v=[float(geom[r['key']]['effective_cells14']) for r in rr]
    axs[0].scatter(j+np.random.default_rng(26).uniform(-.15,.15,len(v)),v,color=['#0072B2','#D55E00'][j],marker=['o','^'][j],alpha=.8)
axs[0].set_xticks([0,1],['Human correct (35)','Human incorrect (13)']);axs[0].set(ylabel='Effective 14x14 cells',title='Spatial support of reviewed boxes')
for j,s in enumerate(stages):
    for k,label in enumerate(['correct','incorrect']):
        v=[float(r['cosine_to_train_positive_mean']) for r in human if r['stage']==s and r['human_judgment']==label]
        axs[1].scatter(j+(k-.5)*.22+np.random.default_rng(26).uniform(-.03,.03,len(v)),v,s=11,alpha=.6,color=['#0072B2','#D55E00'][k],marker=['o','^'][k])
axs[1].set_xticks(range(8),stages,rotation=45);axs[1].set(ylim=(-1.03,1.03),ylabel='Cosine to train-positive mean',title='Descriptive only; incorrect box is not a class')
for ext in ['png','pdf']:fig.savefig(R/f'03_human_boxes.{ext}',dpi=300)
plt.close(fig)
caseids=[r['id'] for r in read(Path('D:/classification/MD知识单组B1200步实验_20261026/review/pilot_visual_cases.json'))['records']]+['I6abb1b49b6d79d3034f7']
protos={s:unit(base[s][[j for j in train if rows[j]['reference_positive']==1]].mean(axis=0,keepdims=True))[0] for s in stages}
layout_issues=[]
for ident in caseids:
    r=recmap[ident];maps=np.load(R/'cases'/f'{ident}_maps.npz')
    fig=plt.figure(figsize=(14,6.4),layout='constrained');gs=fig.add_gridspec(2,6,width_ratios=[1.15,1,1,1,1,.075])
    axs=np.array([[fig.add_subplot(gs[i,j]) for j in range(5)] for i in range(2)]);cax=fig.add_subplot(gs[:,5])
    for ax in axs.ravel():ax.set_axis_off()
    original=np.asarray(Image.open(Path('D:/classification/MD知识单组B1200步实验_20261026')/r['path']).convert('RGB'))
    axs[0,0].imshow(original);axs[0,0].set_title('Original + reviewed B boxes\nblue: correct / orange: incorrect',fontsize=8)
    for reg in rows:
        if reg['image_id']==ident and reg['kind']=='human_prediction':
            x1,y1,x2,y2=reg['box'];col='#0072B2' if reg['human_judgment']=='correct' else '#D55E00'
            axs[0,0].add_patch(plt.Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=col,lw=1.4))
    axs[1,0].imshow(original);axs[1,0].set_title('Legacy reference boxes\nmay be incomplete',fontsize=8)
    for box in r['boxes']:
        x1,y1,x2,y2=box;axs[1,0].add_patch(plt.Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='#009E73',lw=1.4))
    for row,prefix in enumerate(['pre','post']):
        for col,layer in enumerate([6,12,18,24],1):
            s=f'{prefix}{layer}';m=maps[s].astype(float);heat=np.einsum('hwc,c->hw',unit(m),protos[s])
            im=axs[row,col].imshow(heat,cmap='cividis',vmin=-1,vmax=1,extent=(0,440,440,0),interpolation='nearest')
            axs[row,col].set_title(f'{s}\ncosine to positive mean',fontsize=8)
    fig.colorbar(im,cax=cax,label='Cosine [-1,1]; not probability')
    fig.suptitle(r['filename']+' | frozen features | same color scale; no causal or physical claim',fontsize=11)
    fig.canvas.draw();ren=fig.canvas.get_renderer();W,H=fig.canvas.get_width_height()
    for ax in axs.ravel():
        bb=ax.title.get_window_extent(ren)
        if bb.x0<0 or bb.x1>W or bb.y0<0 or bb.y1>H:layout_issues.append(dict(id=ident,issue='title outside canvas'))
    fig.savefig(R/'cases'/f'{ident}_plate.png',dpi=300);plt.close(fig)
assert not layout_issues,layout_issues
dump(R/'supplement_receipt.json',dict(state='PASS',scope='CPU post-result caution checks and layout repair, not pre-registered confirmatory evidence',
    new_Qwen_forwards=0,new_Qwen_updates=0,new_probe_fits=0,centered_similarity=summ,fixed_readout_gamma_rank=robust,
    preserved_initial_figures=True,case_layout_outside_canvas=[],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
print(json.dumps(dict(state='PASS',centered_summary=summ,readout_gamma=robust),indent=2))
