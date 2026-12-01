from pathlib import Path
import json, hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Arial','font.size':7.5,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
C={'ink':'#26313C','muted':'#56616C','rule':'#CCD2D7','frozen':'#EEF0F2','blue':'#E6F0F7','blueedge':'#4D7899','orange':'#FBEEE1','orangeedge':'#A77744','purple':'#EEEAF5','purpleedge':'#88769F'}
fig=plt.figure(figsize=(183/25.4,124/25.4),facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,200);ax.set_ylim(135.52,0);ax.set_aspect('equal');ax.axis('off')
texts=[]
def txt(x,y,s,size=7.4,weight='normal',color=None,ha='center',va='center'):
    t=ax.text(x,y,s,fontsize=size,fontweight=weight,color=color or C['ink'],ha=ha,va=va,linespacing=1.28)
    texts.append(t);return t
def box(x,y,w,h,s,fill='white',edge=None,size=7.4,weight='normal'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge or C['ink'],lw=.72))
    txt(x+w/2,y+h/2,s,size,weight)
def path(points,color=None,dashed=False,arrow=True,lw=.85):
    color=color or C['ink']
    xs,ys=zip(*points)
    if len(points)>2:ax.plot(xs[:-1],ys[:-1],color=color,lw=lw,ls=(0,(3,2)) if dashed else '-',solid_capstyle='butt')
    a,b=points[-2:]
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>' if arrow else '-',mutation_scale=6,lw=lw,color=color,linestyle=(0,(3,2)) if dashed else '-',shrinkA=0,shrinkB=0))
def dot(x,y):ax.add_patch(Circle((x,y),.52,fc=C['ink'],ec='none'))

txt(5,7,'a',9,'bold',ha='left');txt(10,7,'Model architecture',8.3,'bold',ha='left')
box(5,34,18,18,'Aurora\nimage',size=7.5)
box(29,34,30,18,'Frozen Qwen\nvision encoder',C['frozen'],size=7.4)
txt(44,58,'Qwen3-VL-4B',6.8,color=C['muted'])
path([(23,43),(29,43)]);path([(59,43),(108-2,43)])
dot(65,43);txt(65,37,'F',7.7,'bold')
txt(83.5,33,'Full-width bypass',7.1)
txt(82.5,48.2,'14 × 14 × 2560',6.7,color=C['muted'])
ax.add_patch(Circle((108,43),1.9,fc='white',ec=C['ink'],lw=.8));txt(108,42.8,'+',8)
path([(109.9,43),(118,43)]);dot(113,43);txt(113,37,'G',7.7,'bold')
box(118,35,23,16,'Local\nrefinement',size=7.2)
path([(141,43),(144,43)],arrow=False);dot(144,43);txt(144,37,'H',7.7,'bold')

# Independent classification reads the residual feature before local refinement.
path([(113,43),(113,17),(123,17)])
box(123,10,38,14,'Independent image\nclassification',C['orange'],C['orangeedge'],7.4)
path([(161,17),(170,17)])
box(170,10,25,14,'Class score',size=7.4)

# Localization heads share H. Classification never gates box readout.
path([(144,43),(144,32),(149,32)])
path([(144,43),(144,54),(149,54)])
box(149,26,23,12,'Objectness',C['orange'],C['orangeedge'],7.2)
box(149,48,23,12,'Box regression',C['orange'],C['orangeedge'],7.0)
box(179,35,16,16,'Single-box\nreadout',size=6.8)
path([(172,32),(175.5,32),(175.5,39),(179,39)])
path([(172,54),(175.5,54),(175.5,47),(179,47)])
txt(187,57,'≤1 box',7.1,'bold');txt(187,62,'Empty allowed',6.3,color=C['muted'])

# Low-rank residual correction; the attention prior has a separate auxiliary route.
path([(65,43),(65,72),(70,72)],color=C['blueedge'])
box(70,63,32,18,'Residual PSAM\nSpatial + channel\n2 blocks · rank 128',C['blue'],C['blueedge'],7.0)
path([(102,72),(108,72),(108,44.9)],color=C['blueedge'])
txt(112,64,'ΔF',7.3,color=C['blueedge'])
box(123,68,37,14,'Auxiliary P map\nTraining only',C['purple'],C['purpleedge'],7.1)
path([(144,54),(144,68)])
path([(86,81),(86,88),(138,88),(138,82)],color=C['purpleedge'],dashed=True)
txt(112,85.1,'Attention prior',6.8,color=C['purpleedge'])

ax.plot([5,195],[94,94],color=C['rule'],lw=.65)
txt(5,100,'b',9,'bold',ha='left');txt(10,100,'Two-stage training',8.3,'bold',ha='left')

def stage(x,y,w,h,head,lines):
    ax.add_patch(Rectangle((x,y),w,h,fc='white',ec=C['ink'],lw=.72))
    ax.add_patch(Rectangle((x,y),w,7,fc=C['frozen'],ec='none'))
    ax.plot([x,x+w],[y+7,y+7],color=C['rule'],lw=.55)
    txt(x+3,y+3.5,head,7.6,'bold',ha='left')
    for i,line in enumerate(lines):txt(x+3,y+10.8+i*4.5,line,7.0,ha='left')
stage(5,106,90,23,'1  Synthetic pretraining · 20 epochs',[
    'User vortex descriptions → ChatGPT synthesis',
    'Synthetic images, not real observations',
    'Labels + generated boxes + curve masks'])
stage(105,106,90,23,'2  Real-data training · 100 epochs',[
    'Real aurora images + image-level labels',
    'Synthetic replay during adaptation',
    'No real box or mask supervision'])
path([(95,117.5),(105,117.5)])
txt(100,133,'Both stages: encoder frozen; PSAM and task heads trainable.',7.0,color=C['muted'])

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
outside=[]
for t in texts:
    bb=t.get_window_extent(renderer)
    if bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height:outside.append(t.get_text())
assert not outside, outside
for ext in ['svg','pdf','png']:
    fig.savefig(OUT/f'B_architecture_paper_v4.{ext}',dpi=450,facecolor='white',metadata={'Creator':'B architecture vector artwork'} if ext=='pdf' else None)
receipt={'format':'vector SVG/PDF; 450 dpi PNG','width_mm':183,'height_mm':124,'text_outside_canvas':outside,'architecture':'B11 complete B','source':'aurora_b_cloud/model.py; reference/network_original.py; experiments.py','new_training_updates':0,'new_inference_forwards':0,'files':{}}
for p in OUT.glob('B_architecture_paper_v4.*'):receipt['files'][p.name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(OUT/'export_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False))
