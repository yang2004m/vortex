"""Exhaustive FP photo inventory. FP means unmatched providedGT, not expert-proven negative."""
import base64,csv,hashlib,json,os,re,subprocess,sys
from collections import Counter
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
def xy(p):return [p[k] for k in ('x1','y1','x2','y2')]
def iou(p,g):
 p=xy(p);a=max(0,min(p[2],g[2])-max(p[0],g[0]))*max(0,min(p[3],g[3])-max(p[1],g[1]));return a/((p[2]-p[0])*(p[3]-p[1])+(g[2]-g[0])*(g[3]-g[1])-a)
def main():
 d=json.loads((OUT/'comparison_data.json').read_text(encoding='utf-8'));ims=d['images'];preds=[]
 save('fp_presentation_binding.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),script=ent(__file__),template=ent(OUT/'fp_template.html'),data=ent(OUT/'comparison_data.json'),reason='User requests every false-positive image after questioning apparently correct boxes; preserve original labels/counts and disclose IoU/annotation ambiguity.'))
 for r in d['records']:
  matched={m['prediction_index'] for m in r['matches']};gts=ims[r['id']]['boxes'];count=0
  for pi,p in enumerate(r['predictions']):
   if pi in matched:continue
   vals=[iou(p,g) for g in gts];gi=max(range(len(gts)),key=lambda k:vals[k]);best=vals[gi]
   x,y=(p['x1']+p['x2'])/2,(p['y1']+p['y2'])/2;inside=any(g[0]<=x<=g[2] and g[1]<=y<=g[3] for g in gts)
   if best>.5:cat,label='duplicate_or_competition','IoU可达标，但该预测未获一对一匹配（重复/竞争）'
   elif inside:cat,label='center_inside_gt_iou_failed','预测中心位于已有GT内，但框IoU≤0.5'
   elif best>=.1:cat,label='partial_overlap_iou_failed','与已有GT部分重叠，但IoU≤0.5；需看图判断'
   else:cat,label='no_close_provided_gt','缺少紧邻的已有GT：可能误检，也可能漏标，尚待人工判断'
   preds.append(dict(version=r['version'],seed=r['seed'],id=r['id'],file=ims[r['id']]['file'],prediction_index=pi,prediction_number=pi+1,score=p['score'],x1=p['x1'],y1=p['y1'],x2=p['x2'],y2=p['y2'],best_gt_number=gi+1,best_gt_iou=best,prediction_center_inside_any_GT=int(inside),category=cat,category_label=label,final_sha256=r['final_sha256']))
   count+=1
  assert count==r['fp']
 assert len(preds)==sum(s['fp_sum'] for s in d['summaries'])==179
 pref=('v4','v6','v5','v3','v2','v1');seeds=(26,42,2026);images=[]
 for n,ident in enumerate(sorted({r['id'] for r in preds},key=lambda k:ims[k]['file']),1):
  rr=[r for r in d['records'] if r['id']==ident and r['fp']>0];rr.sort(key=lambda r:(pref.index(r['version']),seeds.index(r['seed'])))
  counts='; '.join(f'{v.upper()}='+str(sum(r['fp'] for r in rr if r['version']==v)) for v in ('v1','v2','v3','v4','v5','v6'))
  images.append(dict(number=n,id=ident,file=ims[ident]['file'],version_counts=counts,witness_version=rr[0]['version'],witness_seed=rr[0]['seed']))
 assert len(images)==25
 fp=dict(images=images,predictions=preds,category_counts={v:dict(Counter(p['category'] for p in preds if p['version']==v)) for v in pref})
 save('fp_data.json',fp)
 for fn,rows in [('fp_predictions.csv',preds),('fp_images.csv',images)]:
  with (OUT/fn).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 template=(OUT/'fp_template.html').read_text(encoding='utf-8')
 imgdata={i:'data:image/jpeg;base64,'+base64.b64encode(Path(im['path']).read_bytes()).decode() for i,im in ims.items()}
 html=template.replace('__DATA__',json.dumps(d,ensure_ascii=False).replace('</','<\\/')).replace('__FP__',json.dumps(fp,ensure_ascii=False)).replace('__IMAGES__',json.dumps(imgdata))
 with (OUT/'fp_gallery.html').open('x',encoding='utf-8') as f:f.write(html)
 setup_style(journal='general',lang='en');plt.rcParams.update({'figure.constrained_layout.use':False,'figure.autolayout':False,'pdf.fonttype':42,'svg.fonttype':'none','font.size':10})
 pages=[images[:9],images[9:17],images[17:]];exports=[];layouts=[]
 for page,rr in enumerate(pages,1):
  name=f'fp_all_images_page{page}';fig,axes=plt.subplots(3,3,figsize=(12,14.3),layout='none');fig.subplots_adjust(left=.02,right=.98,bottom=.10,top=.87,wspace=.09,hspace=.22)
  for ax in axes.flat:ax.set_axis_off()
  for ax,item in zip(axes.flat,rr):
   im=ims[item['id']];r=next(x for x in d['records'] if x['id']==item['id'] and x['version']==item['witness_version'] and x['seed']==item['witness_seed'])
   with Image.open(im['path']) as photo:ax.imshow(photo.convert('RGB'),extent=[0,im['width'],im['height'],0])
   for gi,g in enumerate(im['boxes'],1):
    ax.add_patch(Rectangle((g[0],g[1]),g[2]-g[0],g[3]-g[1],fill=False,ec='#56B4E9',lw=1.5))
    ax.text(min(max(g[0],2),im['width']-45),min(g[3]+12,im['height']-4),f'GT{gi}',fontsize=8.2,color='#90dcff',bbox=dict(fc='black',ec='none',alpha=.8,pad=1))
   pp=[p for p in preds if p['id']==item['id'] and p['version']==r['version'] and p['seed']==r['seed']]
   for p in pp:
    ax.add_patch(Rectangle((p['x1'],p['y1']),p['x2']-p['x1'],p['y2']-p['y1'],fill=False,ec='#D55E00',lw=2,ls='--'))
    text=f"P{p['prediction_number']} {p['score']:.3f}\nIoU {p['best_gt_iou']:.3f}"
    ax.text(min(max(p['x1'],2),im['width']-93),max(27,p['y1']-6),text,va='bottom',fontsize=8.2,color='#ff914f',bbox=dict(fc='black',ec='none',alpha=.85,pad=1))
   ax.set_title(f"{item['number']}. {im['file']}\n{r['version'].upper()} seed{r['seed']} / FP{r['fp']}",fontsize=10,pad=6)
   ax.set(xlim=(0,im['width']),ylim=(im['height'],0),aspect='equal')
  fig.suptitle(f'All25 images with scoring false positives - page{page}/3',y=.978,fontsize=16)
  fig.text(.5,.937,'Orange dashed = actual FP prediction; blue solid = provided GT. Labels show score and best-GT IoU.',ha='center',fontsize=10)
  fig.text(.5,.026,'One disclosed witness per photo: V4 preferred, then V6/V5/V3/V2/V1; seed26,42,2026 order.\nAll179 FP predictions across six versions are available in the interactive gallery/CSV.\nUnmatched GT is a scoring definition, not expert proof of a natural negative. Score >=0.3, strict IoU >0.5.',ha='center',fontsize=9.8,linespacing=1.5)
  issues=audit_layout(fig);assert not any(x=='FAIL' for x,_ in issues);layouts.append(dict(name=name,issues=issues))
  export_figure(fig,str(OUT/name),formats=('png','pdf','svg'),size_inches=(12,14.3),dpi=300,tight=False,grayscale_preview=False);plt.close(fig)
  with Image.open(OUT/(name+'.png')) as im:im.convert('L').save(OUT/(name+'_grayscale.png'),dpi=(300,300))
  exports.extend(ent(OUT/(name+x)) for x in ('.png','.pdf','.svg','_grayscale.png'))
 save('fp_layout_audit.json',layouts)
 env=dict(os.environ);env['PATH']=os.pathsep.join(x for x in env['PATH'].split(os.pathsep) if Path(x).is_dir());exe=Path(r'C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe');fonttables=[]
 for page in (1,2,3):
  name=f'fp_all_images_page{page}';p=subprocess.run([str(exe),str(OUT/(name+'.pdf'))],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
  (OUT/(name+'_pdffonts.stdout.txt')).write_text(p.stdout,encoding='utf-8');(OUT/(name+'_pdffonts.stderr.txt')).write_text(p.stderr,encoding='utf-8')
  assert p.returncode==0 and 'Type 3' not in p.stdout and 'Type3' not in p.stdout and p.stdout.splitlines()[2:]
  assert all(re.search(r'\byes\s+yes\s+yes\b',x) for x in p.stdout.splitlines()[2:] if x.strip()),p.stdout;fonttables.append(p.stdout)
 env['PATH']=str(exe.parent)+os.pathsep+env['PATH'];checker=r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts\check_figure.py'
 p=subprocess.run([sys.executable,'-B',checker,*[e['path'] for e in exports],'--strict','--min-dpi','300'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
 (OUT/'fp_strict_export.stdout.txt').write_text(p.stdout,encoding='utf-8');(OUT/'fp_strict_export.stderr.txt').write_text(p.stderr,encoding='utf-8');assert p.returncode==0,(p.stdout,p.stderr)
 save('fp_export_audit.json',dict(exports=exports,actual_pdffonts_calls=3,fonttables=fonttables,no_Type3=True,strict_exit_code=0,actual_visual_views_still_required=6))
 print(json.dumps(dict(images=25,FP_records=179,per_version_categories=fp['category_counts'],all_static_pages=3),ensure_ascii=False))
if __name__=='__main__':main()
