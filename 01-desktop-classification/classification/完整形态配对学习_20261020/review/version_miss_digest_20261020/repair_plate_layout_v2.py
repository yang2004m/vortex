"""Preserve first exports; repair display margins only and recheck actual fonts."""
import hashlib,json,os,re,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
OUT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(OUT/'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
sys.path.insert(0,r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout

def ent(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(name,value):
 with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 data=OUT/'comparison_data.json';d=json.loads(data.read_text(encoding='utf-8'));freq=d['frequencies'];ims=d['images']
 save('repair_v2_binding.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),script=ent(__file__),data=ent(data),prior=ent(OUT/'presentation_binding.json'),old_exports=ent(OUT/'export_audit.json'),changes='Explicitly disable constrained/autolayout and honor reserved title/footer margins. Native images, boxes, ordering, data and colors unchanged. Preserve first exports.'))
 setup_style(journal='general',lang='en')
 plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
 exports=[];layouts=[];names=[]
 for old,persistent,cols,size in [('persistent_misses_v4',True,4,(14.8,9.3)),('occasional_misses_v4',False,3,(11.2,9.1))]:
  name=old+'_v2';names.append(name)
  selected=[f for f in freq if f['version']=='v4' and (f['missed_repeats']==3 if persistent else 0<f['missed_repeats']<3)]
  ids=sorted({f['id'] for f in selected},key=lambda k:ims[k]['file']);rows=(len(ids)+cols-1)//cols
  fig,axes=plt.subplots(rows,cols,figsize=size,squeeze=False,layout='none')
  fig.subplots_adjust(left=.018,right=.982,bottom=.13,top=.83,wspace=.065,hspace=.2)
  for ax in axes.flat:ax.set_axis_off()
  for ax,ident in zip(axes.flat,ids):
   im=ims[ident]
   with Image.open(im['path']) as image:ax.imshow(image.convert('RGB'),extent=[0,im['width'],im['height'],0])
   chosen={f['gt_number']:f for f in selected if f['id']==ident}
   for i,b in enumerate(im['boxes'],1):
    hit=i in chosen;c='#D55E00' if hit else '#f2f2f2'
    ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=c,lw=2 if hit else 1.2,ls='-' if hit else ':'))
    text=f"GT{i}: FN {chosen[i]['missed_repeats']}/3" if hit else f'GT{i}'
    x=min(max(b[0],2),im['width']-125);y=min(max(b[1]-6,13),im['height']-4)
    ax.text(x,y,text,color=c,fontsize=9.5,fontweight='bold',bbox=dict(facecolor='black',edgecolor='none',alpha=.82,pad=1.7))
   desc='; '.join(f"GT{g}: {chosen[g]['miss_seeds']}" for g in chosen)
   ax.set_title(im['file']+'\n'+desc,fontsize=10.2,pad=7)
   ax.set(xlim=(0,im['width']),ylim=(im['height'],0),aspect='equal')
  title='Original448: 9 targets in 8 images missed in all3 repeats' if persistent else 'Original448: 6 targets in 6 images missed in only1 or2 repeats'
  fig.suptitle(title,fontsize=16,y=.976)
  fig.text(.5,.925,'Seeds 26 / 42 / 2026; each target evaluated with its entire date group held out.',ha='center',fontsize=10.5)
  fig.text(.5,.034,'Orange solid: selected missed GT, numbered from1. White dotted: other provided GT. Full original RGB photos.\nNo predictions drawn in this sheet. Score >=0.30; strict IoU >0.50. Post-result exhaustive list, not a new blind test.',ha='center',fontsize=10.3,linespacing=1.5)
  issues=audit_layout(fig);assert not any(a=='FAIL' for a,b in issues),issues;layouts.append(dict(name=name,issues=issues))
  assert not (OUT/(name+'.png')).exists()
  export_figure(fig,str(OUT/name),formats=('png','pdf','svg'),size_inches=size,dpi=300,tight=False,grayscale_preview=False);plt.close(fig)
  with Image.open(OUT/(name+'.png')) as im:im.convert('L').save(OUT/(name+'_grayscale.png'),dpi=(300,300))
  exports.extend(ent(OUT/(name+x)) for x in ('.png','.pdf','.svg','_grayscale.png'))
 report=(OUT/'各版本F1与漏检图片.md').read_text(encoding='utf-8')
 report=report.replace('persistent_misses_v4.png','persistent_misses_v4_v2.png').replace('occasional_misses_v4.png','occasional_misses_v4_v2.png')
 with (OUT/'各版本F1与漏检图片_v2.md').open('x',encoding='utf-8') as f:f.write(report)
 env=dict(os.environ);env['PATH']=os.pathsep.join(x for x in env['PATH'].split(os.pathsep) if Path(x).is_dir());fonts=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe');tables=[]
 for name in names:
  p=subprocess.run([str(fonts),str(OUT/(name+'.pdf'))],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
  (OUT/(name+'_pdffonts.stdout.txt')).write_text(p.stdout,encoding='utf-8');(OUT/(name+'_pdffonts.stderr.txt')).write_text(p.stderr,encoding='utf-8')
  assert p.returncode==0 and 'Type 3' not in p.stdout and 'Type3' not in p.stdout
  assert p.stdout.splitlines()[2:] and all(re.search(r'\byes\s+yes\s+yes\b',x) for x in p.stdout.splitlines()[2:] if x.strip()),p.stdout
  tables.append(dict(pdf=ent(OUT/(name+'.pdf')),actual_pdffonts=p.stdout,no_Type3=True))
 env['PATH']=str(fonts.parent)+os.pathsep+env['PATH'];checker=r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py'
 p=subprocess.run([sys.executable,'-B',checker,*[e['path'] for e in exports],'--strict','--min-dpi','300'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
 (OUT/'strict_export_v2.stdout.txt').write_text(p.stdout,encoding='utf-8');(OUT/'strict_export_v2.stderr.txt').write_text(p.stderr,encoding='utf-8');assert p.returncode==0,(p.stdout,p.stderr)
 save('layout_audit_v2.json',layouts);save('export_audit_v2.json',dict(files=exports,fonts=tables,strict_exit_code=0,actual_visual_review_still_required=4))
 print(json.dumps(dict(new_figure_names=names,source_data_sha=ent(data)['sha256'],new_report=str(OUT/'各版本F1与漏检图片_v2.md')),ensure_ascii=False))
if __name__=='__main__':main()
