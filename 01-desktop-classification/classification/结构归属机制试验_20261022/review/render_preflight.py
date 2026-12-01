"""Small, preselected geometry QA plate; no image dataset or prediction gallery."""
from pathlib import Path
import json
import sys
import hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import data
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
matplotlib.rcParams.update({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
records=json.loads((ROOT/'data/family_records.json').read_text(encoding='utf-8'))['train'][:2]
out=ROOT/'review/preflight_visual';out.mkdir(exist_ok=True)
contract={'purpose':'Verify visible anchor, marked terminal and whole-route labels before training.',
          'selection':'First two accepted training families, both views; fixed before results.',
          'format':'Two-by-two coordinate plates; equal axes; chosen main route solid blue, other curves dashed gray; star anchor and square marked terminal.',
          'units':'Normalized synthetic canvas; not aurora images.',
          'data_profile':{'families':2,'views':4,'missing':0,'class_values':[r['cls'] for r in records]},
          'export':{'size_inches':[7.2,4.5],'dpi':300,'formats':['png','pdf','svg']}}
(out/'figure_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
fig,axes=plt.subplots(2,2,figsize=(7.2,4.5),layout='constrained')
for row,record in enumerate(records):
    views,meta=data.generate_family(record['seed'],record['sections'],protocol)
    for col,nodes in enumerate(views):
        ax=axes[row,col]
        for node in nodes:
            pts=node['points']
            chosen=node['target']>.5
            ax.plot(pts[:,0],pts[:,1],color='#0072B2' if chosen else '#999999',
                    lw=1.5 if chosen else .65,ls='-' if chosen else '--',zorder=3 if chosen else 1)
            if node['anchor']:
                ax.plot(pts[0,0],pts[0,1],marker='*',color='#D55E00',ms=9,zorder=5)
            if node['marked']:
                ax.plot(pts[-1,0],pts[-1,1],marker='s',mfc='none',mec='#000000',ms=6,zorder=5)
        ax.set(xlim=(0,1),ylim=(0,1),xticks=[0,.5,1],yticks=[0,.5,1],
               title=f'{chr(97+row*2+col)}  Family {row}, view {col}; terminal label {meta["cls"]}')
        ax.set_aspect('equal',adjustable='box')
        ax.spines[['top','right']].set_visible(False)
fig.suptitle('Ideal primitive grouping: reference support',fontsize=10)
fig.supxlabel('Star: visible anchor. Square: marked terminal. Interior crossings are not junctions.',fontsize=8)
fig.canvas.draw()
for fmt in ('png','pdf','svg'):
    fig.savefig(out/('preflight_geometry.'+fmt),dpi=300)
plt.close(fig)
with Image.open(out/'preflight_geometry.png') as im:im.convert('L').save(out/'preflight_geometry_gray.png',dpi=(300,300))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
(out/'export_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
