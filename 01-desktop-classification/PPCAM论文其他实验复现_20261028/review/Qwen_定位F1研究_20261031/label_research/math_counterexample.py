"""Deterministic analytic fixtures, not images, annotations, or model predictions."""
import sys,json,csv,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.stdout.reconfigure(encoding='utf-8');O=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
from visual_qa import audit_layout
def write(name,v):(O/name).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
t=np.linspace(0,1,2001);a=.12
line=np.column_stack((t,t));curve=np.column_stack((t,t+a*np.sin(2*np.pi*t)))
th0=np.full(t.size,np.pi/4);th1=np.arctan(1+2*np.pi*a*np.cos(2*np.pi*t))
signed=np.r_[0,np.cumsum(np.diff(th1))];absolute=np.r_[0,np.cumsum(np.abs(np.diff(th1)))]
def bounds(p):return [float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())]
def turns(p):
 v=np.diff(p,axis=0);u=v[:-1];w=v[1:]
 dt=np.arctan2(u[:,0]*w[:,1]-u[:,1]*w[:,0],np.einsum('ij,ij->i',u,w))
 return {'signed_turn_rad':float(dt.sum()),'total_absolute_turn_rad':float(np.abs(dt).sum()),'positive_turn_rad':float(np.maximum(dt,0).sum()),'negative_turn_magnitude_rad':float(np.maximum(-dt,0).sum())}
phi=.73;R=np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
q=turns(curve);qr=turns(curve[::-1]);qt=turns(2.7*curve@R.T+np.array([3.,-2.]))
assert np.allclose(bounds(line),bounds(curve),atol=1e-12)
assert abs(q['signed_turn_rad'])<1e-10 and q['total_absolute_turn_rad']>1
assert abs(q['total_absolute_turn_rad']-qr['total_absolute_turn_rad'])<1e-9
assert abs(q['total_absolute_turn_rad']-qt['total_absolute_turn_rad'])<1e-9
assert np.all(1+2*np.pi*a*np.cos(2*np.pi*t)>0)
write('math_fixture_results.json',{'scope':'analytic synthetic counterexample only; not aurora evidence or model score','samples_per_curve':len(t),'amplitude':a,'formula_straight':'(t,t)','formula_bending':'(t,t+0.12*sin(2*pi*t))','line_bounds':bounds(line),'bending_bounds':bounds(curve),'line_turns':turns(line),'bending_turns':q,'reversed_bending_turns':qr,'rotated_scaled_translated_turns':qt,'analytic_betti_both':{'beta0':1,'beta1':0,'reason':'x=t gives an injective graph homeomorphic to [0,1]; not a computed persistent-homology result'},'checks_pass':True,'new_model_forwards':0,'new_optimizer_updates':0})
with (O/'math_fixture_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['t','x_line','y_line','x_bending','y_bending','theta_line_rad','theta_bending_rad','signed_turn_from_start_rad','absolute_turn_from_start_rad'])
 w.writerows(zip(t,line[:,0],line[:,1],curve[:,0],curve[:,1],th0,th1,signed,absolute))
write('figure_contract.json',{'claim':'Identical bounding boxes and topology can hide different bending geometry; signed turn can cancel.','data_origin':'Two analytic curves; 2001 deterministic evaluation points each; no statistical samples','layout':'three quantitative panels','panel_a':'xy curves with identical box; equal aspect','panel_b':'tangent angle as a function of curve parameter t','panel_c':'accumulated signed and absolute turn for the bending curve','backend':'matplotlib','export':'10.6x3.4 inches, PNG 300dpi, SVG editable text, grayscale preview','uncertainty':'none: deterministic illustration, not experiment or confidence interval','alternatives':'equations and numeric table; no inferential bar/violin plot'})
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,ax=plt.subplots(1,3,figsize=(10.6,3.4),layout='constrained')
blue='#0072B2';orange='#D55E00'
ax[0].plot(*line.T,color=blue,lw=2,ls='--',label='Straight');ax[0].plot(*curve.T,color=orange,lw=2,label='Opposite bends')
ax[0].add_patch(Rectangle((0,0),1,1,fill=False,ls=':',ec='0.5'));ax[0].set(xlim=(-.06,1.06),ylim=(-.06,1.06),xlabel='x',ylabel='y');ax[0].set_aspect('equal');ax[0].legend(loc='upper left',fontsize=8,frameon=False)
ax[1].plot(t,th0,color=blue,lw=2,ls='--');ax[1].plot(t,th1,color=orange,lw=2);ax[1].set(xlabel='Curve parameter t',ylabel='Tangent angle (rad)',ylim=(0,1.22),xlim=(0,1))
ax[2].plot(t,signed,color=blue,lw=2,ls='--',label='Signed turn');ax[2].plot(t,absolute,color=orange,lw=2,label='Absolute turn');ax[2].axhline(0,color='0.7',lw=.7);ax[2].set(xlabel='Curve parameter t',ylabel='Accumulated turn (rad)',xlim=(0,1),ylim=(-1,2))
ax[2].legend(loc='upper left',frameon=False,fontsize=8)
for i,(aax,title) in enumerate(zip(ax,['Same box, different curves','Different local directions','Cancellation hides bending'])):
 aax.set_title(f'{chr(65+i)}  {title}',loc='left',fontsize=10,fontweight='bold');aax.tick_params(labelsize=8)
fig.get_layout_engine().execute(fig)
issues=audit_layout(fig);write('figure_layout_audit.json',issues)
fig.savefig(O/'box_vs_bending.png',dpi=300);fig.savefig(O/'box_vs_bending.svg')
from PIL import Image
Image.open(O/'box_vs_bending.png').convert('L').save(O/'box_vs_bending_gray.png',dpi=(300,300))
plt.close(fig)
print(json.dumps({'fixtures':'PASS','line':turns(line),'opposite_bends':q,'layout_audit':issues},ensure_ascii=False))
