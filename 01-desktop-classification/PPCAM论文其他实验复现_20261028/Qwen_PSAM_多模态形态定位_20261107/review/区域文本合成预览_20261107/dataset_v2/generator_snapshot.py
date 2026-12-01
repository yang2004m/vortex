"""Local CPU-only paired morphology rendering, candidate annotations, no training."""
from pathlib import Path
import sys,json,hashlib,shutil,html,csv
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent;PROJECT=R.parents[2]
ORIGINAL=PROJECT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/source/generator'
sys.dont_write_bytecode=True
SNAP=R/'source';SNAP.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name in ['boxed_morphology_preview.py','glow_render.py','flow_geometry.py']:
 p=SNAP/name
 if p.exists():assert sha(p)==sha(ORIGINAL/name)
 else:shutil.copyfile(ORIGINAL/name,p)
sys.path.insert(0,str(SNAP))
from boxed_morphology_preview import smooth_curve,draw_band
S=440;yy,xx=np.mgrid[:S,:S];pix=np.c_[xx.ravel(),yy.ravel()];fov=np.clip((219-np.hypot(xx-219.5,yy-219.5))/1.7,0,1)
FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
SHAPES={
 'fold':dict(zh='非对称局部回折',points=[[-151,24],[-112,13],[-67,-7],[-26,-24],[7,-27],[20,-14],[5,0],[-20,13],[-28,24],[-7,31],[20,27],[55,9],[97,-2],[153,11]],
   en='A continuous auroral ribbon turns back beside its incoming section, forming an asymmetric local fold.',cn='连续极光带折返到来向带段旁，形成不对称的局部回折。',ids=['local_fold_01','local_fold_03'],role='designated_fold_candidate'),
 's_bend':dict(zh='拉伸的非对称S形',points=[[-151,7],[-112,-20],[-75,-39],[-43,-36],[-25,-17],[-9,14],[9,37],[37,45],[66,33],[93,6],[119,-12],[152,-7]],
   en='A continuous auroral ribbon forms two connected opposing bends with a narrow transition and unequal curved lobes.',cn='连续极光带形成两个相连的反向弯曲，过渡段较窄，两侧弯曲部分不对称。',ids=['s_bend_01','s_bend_02'],role='project_S_shape_candidate'),
 'hook':dict(zh='开放耳状回钩',points=[[-151,40],[-110,26],[-68,6],[-28,-21],[4,-38],[35,-37],[55,-21],[57,2],[42,20],[21,22],[8,9],[12,-7]],
   en='A hooked auroral arm has an inward-facing returning tip and an open dark interior next to a longer band.',cn='钩状极光臂具有向内的折返端，邻近长带，并部分围住开放暗区。',ids=['hook_ear_01','hook_ear_02'],role='hook_candidate_not_automatically_a_vortex'),
 'spiral':dict(zh='非均匀开放卷曲',points=None,
   en='An asymmetric auroral ribbon curls around a local center, with an inner curved tip and a connected outer arm.',cn='不对称极光带围绕局部中心卷曲，弯曲内端连接外侧延伸臂。',ids=['open_spiral_01','open_spiral_04'],role='geometric_spiral_candidate_not_physical_truth')}

def save_json(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def make_curves(family,parent):
 rng=np.random.default_rng(26110700+parent*193+list(SHAPES).index(family)*1009)
 if family=='spiral':
  t=np.linspace(0,1,850);theta=.37+(2.70+rng.uniform(-.08,.08))*np.pi*t**.86
  radius=14+70*t**1.28;radius*=1+.09*np.sin(2.3*theta+.4)
  q=np.c_[radius*np.cos(theta),.77*radius*np.sin(theta)];q[:,0]+=.24*q[:,1]
  direction=q[-1]-q[-10];direction/=np.linalg.norm(direction)
  end=q[-1]+direction*82+np.array([12.,-10.]);tail=np.array([q[-1],q[-1]+direction*28,end])
  tq,_=smooth_curve(tail,240);q=np.r_[q,tq[1:]]
 else:q,_=smooth_curve(SHAPES[family]['points'],1100)
 # Localized differential rotations and smooth shear avoid regular ideal curves.
 q=q.copy();q[:,0]+=.11*q[:,1]+.00065*q[:,1]**2
 center=np.array([rng.uniform(-25,25),rng.uniform(-8,8)])
 d=q-center;rad=np.linalg.norm(d,axis=1);ang=.13*np.exp(-(rad/72)**2)
 q=center+np.c_[np.cos(ang)*d[:,0]-np.sin(ang)*d[:,1],np.sin(ang)*d[:,0]+np.cos(ang)*d[:,1]]
 q+=gaussian_filter1d(rng.normal(size=q.shape),45,axis=0)*1.1
 scale=float(rng.uniform(.78,.96));angle=float([-.42,.35,1.18][parent]+rng.uniform(-.13,.13))
 rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
 center=np.array([220.,220.])+rng.uniform(-20,20,2);q=q@rot.T*scale+center
 # Same endpoints, a smooth low-curvature bridge, independent of brightness.
 u=np.linspace(0,1,len(q));direction=q[-1]-q[0];normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
 control=(1-u[:,None])*q[0]+u[:,None]*q[-1]+normal*12*np.sin(np.pi*u)[:,None]
 # The hook/spiral endpoint bridge may be short; extend its contextual outer tail is unnecessary.
 assert np.max(np.linalg.norm(q-219.5,axis=1))<202
 return q,control,rng,dict(seed=26110700+parent*193+list(SHAPES).index(family)*1009,scale=scale,angle=angle,center=center.tolist())

def mask_for(q,width):
 distance,ix=cKDTree(q).query(pix)
 return ((distance<np.maximum(1.5,width[ix]*.58))&(fov.ravel()>.99)).reshape(S,S)

def background(q,c,rng):
 # Same protected union for target/control, hence no label-dependent background gate.
 dist,_=cKDTree(np.r_[q,c]).query(pix);protection=(1-np.exp(-(dist.reshape(S,S)/23)**4))
 emission=np.zeros((S,S),np.float32)
 angle=float(rng.uniform(-.6,.6));tangent=np.array([np.cos(angle),np.sin(angle)]);normal=np.array([-tangent[1],tangent[0]])
 u=np.linspace(0,1,580)
 for j,offset in enumerate([-159,-116,-73,67,109,157]):
  along=(u-.5)*480
  across=offset+20*np.sin(4*u+j*.7)+12*np.cos(8*u+j)
  qb=219.5+along[:,None]*tangent+across[:,None]*normal
  a,b,_,_=draw_band(qb,u,rng,rng.uniform(8,21),rng.uniform(25,65),asym=rng.uniform(-1,1))
  segment=.3+.7*np.sin(np.pi*u)**.4
  emission+=(a+b)*(.7+.3*np.cos(xx/55+j))*protection
 for k in range(24):
  cx,cy=rng.uniform(40,400,2);axis=rng.uniform(-1,1);dx=xx-cx;dy=yy-cy
  along=dx*np.cos(axis)+dy*np.sin(axis);across=-dx*np.sin(axis)+dy*np.cos(axis)
  emission+=rng.uniform(2,14)*np.exp(-.5*((along/rng.uniform(15,42))**2+(across/rng.uniform(3,10))**2))*protection
 spots=[]
 for k in range(2):
  for attempt in range(100):
   xy=rng.uniform(65,375,2);rad=float(rng.uniform(5,11))
   if np.linalg.norm(xy-219.5)<175 and cKDTree(np.r_[q,c]).query(xy)[0]>rad+32:break
  else:raise RuntimeError('Cannot place background light spot safely')
  d=np.hypot(xx-xy[0],yy-xy[1]);disk=1/(1+np.exp(np.clip((d-rad)/1.6,-50,50)))
  emission+=rng.uniform(80,130)*disk;spots.append(dict(center=xy.tolist(),radius=rad))
 haze=gaussian_filter(rng.normal(size=(S,S)),22);haze/=haze.std()
 bg=np.clip(8+3*haze+9*(yy/S)**2,1,30)
 noise=rng.normal(0,.75,(S,S))
 return emission,bg,noise,spots

def generate(pilot=False):
 out=R/('pilot_v3' if pilot else 'dataset_v2');out.mkdir(exist_ok=False)
 for n in ['images','boxed','masks','geometry']:(out/n).mkdir()
 rows=[];groups=[];bank_path=R.parent/'文本形态库_v2_20261107/text_bank_v2.json';bank=json.loads(bank_path.read_text(encoding='utf-8'));byid={x['id']:x for x in bank['entries']}
 for family,definition in SHAPES.items():
  for parent in range(1 if pilot else 3):
   q,bridge,rng,meta=make_curves(family,parent);u=np.linspace(0,1,len(q));em,bg,noise,spots=background(q,bridge,rng)
   gid=f'{family}_{parent+1:02d}'
   # Shared material profiles for both shapes.
   widths={'fold':[14,28,26,11,7,14,25,12],'s_bend':[14,29,24,13,16,27,22,10],
           'hook':[13,26,24,16,10,8,9,6],'spiral':[5,7,8,12,19,14,11,7]}
   wk=np.array(widths[family])*rng.uniform(.85,1.05)
   lk=[1.2,1.1,.9,1.0,1.2,.8,1.0,.7] if family=='spiral' else [.5,1.1,.7,.95,1.4,.7,1.05,.6]
   arrays={};boxes={}
   for variant,path in [('target',q),('control',bridge)]:
    core,halo,width,strength=draw_band(path,u,np.random.default_rng(meta['seed']+778),float(wk.mean()),145.,asym=.65,width_knots=wk,light_knots=lk)
    texture=gaussian_filter(np.random.default_rng(meta['seed']+232).normal(size=(S,S)),(2,5));texture/=texture.std()
    principal=core*np.clip(1+.12*texture,.6,1.4)+halo
    direction=path[-1]-path[0];direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
    curtain=np.zeros_like(core)
    for distance in range(2,52,2):
     delta=(normal*.8+direction*.35)*distance
     curtain+=shift(gaussian_filter(core,1.8),(delta[1],delta[0]),order=1,mode='constant')*.034*np.exp(-distance/24)
    principal+=curtain
    principal+=.13*gaussian_filter(principal,5)+.045*gaussian_filter(principal,11)
    mask=mask_for(path,width);ys,xs=np.where(mask);bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    Image.fromarray(mask.astype('uint8')*255).save(out/'masks'/f'{gid}_{variant}.png')
    arrays[variant]=path;boxes[variant]=bbox
    for level,gain in [('dim',.52),('bright',1.28)]:
     emission=em+gain*principal
     im=np.uint8(np.clip((bg+(255-bg)*(1-np.exp(-emission/130))+noise)*fov,0,255))
     ident=f'{gid}_{variant}_{level}';ip=out/'images'/f'{ident}.png';Image.fromarray(im).save(ip)
     overlay=Image.fromarray(im).convert('RGB');dr=ImageDraw.Draw(overlay);dr.rectangle(bbox,outline=(255,125,66),width=2);overlay.save(out/'boxed'/f'{ident}.png')
     if variant=='target':en,cn=definition['en'],definition['cn'];textids=definition['ids'];role=definition['role']
     else:en='A smooth auroral bridge connects the two endpoints of the designated region along one gradually bending path.';cn='平滑极光带沿单向渐弯路径连接指定区域的两个端点。';textids=['smooth_bridge_01','smooth_bridge_04'];role='designated_smooth_control_candidate'
     ids=[byid[i] for i in textids];relative='目标较暗，周围可有更亮极光带。' if level=='dim' else '目标发光较强，但亮度沿带不均匀。'
     rows.append(dict(id=ident,image=f'images/{ident}.png',image_sha256=sha(ip),image_size=[440,440],mode='L',group_id=gid,pair_id=gid+'_'+level,
       geometry_parent_id=gid,background_parent_id=gid,form_variant=variant,brightness_variant=level,role=role,
       regions=[dict(region_id='r1',bbox_xyxy_original=bbox,bbox_convention='continuous [xmin,ymin,xmax,ymax], xmax/ymax exclusive',curve_mask=f'masks/{gid}_{variant}.png',
         mask_sha256=sha(out/'masks'/f'{gid}_{variant}.png'),text_en=en,text_zh=cn,appearance_zh=relative,text_bank_ids=textids,
         alternate_descriptions=[dict(id=i['id'],text_en=i['text_en'],text_zh=i['text_zh']) for i in ids],
         correspondence='description from designated generated curve; pending human visual acceptance',unknown_attributes='Do not infer physical vortex identity or unassigned subtype from candidate role.')],
       image_class_label=None,split='preview_only',semantic_acceptance='pending_user_review',real_pixels_copied=False))
   np.savez_compressed(out/'geometry'/f'{gid}.npz',target_centerline=q,control_centerline=bridge,width_knots=wk)
   groups.append(dict(id=gid,family=family,source='project-authored asymmetric control geometry with localized smooth twist and shear',parameters=meta,background_spots=spots,
      pair_rule='Identical scene background/noise/material profile at the same brightness; only principal centerline differs.',bbox_by_variant=boxes,
      nuisance_rule='The two brightness variants share geometry and mask. Whole-image negative truth is not assigned.'))
   print('GENERATED',gid,'images',len(rows),flush=True)
 manifest=dict(schema='aurora_region_text_pairs_preview_v1',size=[440,440],rows=rows,groups=groups,
   images=len(rows),geometry_pairs=len(groups),real_observations_added=0,new_model_forwards=0,new_optimizer_updates=0,
   rendering='ChatGPT-assisted procedural grayscale emission using a snapshot of the previously accepted renderer. Geometry-inspired, not a plasma physics simulation.',
   provenance=dict(original_renderer=str(ORIGINAL),source_sha256={p.name:sha(p) for p in SNAP.glob('*.py')},generator_sha256=sha(Path(__file__)),user_prompt_sha256=sha(Path('C:/Users/DeepLearningGroup/Desktop/涡旋.md')),text_bank_sha256=sha(bank_path)),
   limitations=['All images are design previews, not accepted training data.','Reference-inspired geometry is not independent real observation.','Split by geometry/background parent before training; do not split brightness siblings.','Physical vortex truth and real localization metrics are not provided.'])
 save_json(out/'manifest.json',manifest)
 with (out/'regions.jsonl').open('w',encoding='utf-8') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 # Exact annotation consistency, not semantic acceptance.
 for row in rows:
  region=row['regions'][0];mask=np.array(Image.open(out/region['curve_mask']))>0;ys,xs=np.where(mask)
  assert region['bbox_xyxy_original']==[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
  assert sha(out/row['image'])==row['image_sha256'] and np.all(fov[mask]>.99)
 save_json(out/'integrity_receipt.json',dict(status='PASS',images=len(rows),groups=len(groups),mask_bbox_consistency=True,image_sha=True,model_forwards=0,optimizer_updates=0,semantic_acceptance='pending_user_review'))
 overview=Image.new('RGB',(1320,len(groups)*264),(245,247,249));draw=ImageDraw.Draw(overview)
 for index,g in enumerate(groups):
  rr=[r for r in rows if r['group_id']==g['id']];ys=index*264
  for j,row in enumerate(rr):
   x=j*330;im=Image.open(out/row['image']).convert('RGB').resize((232,232));overview.paste(im,(x+49,ys));draw.text((x+12,ys+235),row['id'],font=FONT,fill=(30,45,60))
 overview.save(out/'overview_all.png')
 # Compact four-family contact sheet for actual inspection; use dim/bright targets.
 contact=Image.new('RGB',(880,4*252),(247,249,251));cd=ImageDraw.Draw(contact)
 for i,family in enumerate(SHAPES):
  for j,level in enumerate(['dim','bright']):
   row=next(r for r in rows if r['group_id']==family+'_01' and r['form_variant']=='target' and r['brightness_variant']==level)
   contact.paste(Image.open(out/row['image']).convert('RGB').resize((220,220)),(j*440+110,i*252));cd.text((j*440+22,i*252+223),SHAPES[family]['zh']+' · '+level,font=FONT,fill=(30,45,60))
 contact.save(out/'four_family_preview.png')
 cards=[]
 for g in groups:
  rr=[r for r in rows if r['group_id']==g['id']]
  cards.append('<h2>'+html.escape(g['id'])+'</h2><section>'+''.join('<article><img data-original="'+r['image']+'" data-boxed="boxed/'+r['id']+'.png" data-mask="'+r['regions'][0]['curve_mask']+'" src="'+r['image']+'"><b>'+r['id']+'</b><p>'+html.escape(r['regions'][0]['text_zh'])+'</p><p class="en">'+html.escape(r['regions'][0]['text_en'])+'</p></article>' for r in rr)+'</section>')
 page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>极光区域—文本合成预览</title><style>body{font:16px/1.6 system-ui;margin:24px;color:#24374a;background:#f4f6f8}header{max-width:1200px}.note{padding:15px;background:#fff0d3}section{display:grid;grid-template-columns:repeat(4,minmax(240px,1fr));gap:14px}article{background:white;padding:12px;border:1px solid #d9e0e6}img{width:100%;max-width:440px}p{margin:8px 0}.en{font-size:14px;color:#536679}select{padding:9px}h2{margin-top:30px}@media(max-width:1050px){section{grid-template-columns:repeat(2,1fr)}}</style><header><h1>极光区域—文本配对：48张本地合成预览</h1><p class="note">全部为程序渲染假图。文字描述与指定曲线几何对应，框和掩膜可核对；语义是否符合你的涡旋标准仍待你审查。未启动训练，未加入真实标签。每组4张按“目标暗／目标亮／平滑控制暗／平滑控制亮”排列。</p><p>440×440灰度；同组背景、亮点和噪声固定；仅改变主带形态或亮度。周围杂带不覆盖指定主带。控制图仅表示指定局部形态已替换，不等于整图物理负类。</p><select id="view"><option value="original">无框原图＋文本</option><option value="boxed">设计区域框＋文本</option><option value="mask">指定曲线支持掩膜</option></select> <a href="manifest.json">完整标注清单</a> · <a href="overview_all.png">全部图总览</a></header>'''+''.join(cards)+'''<script>document.getElementById('view').onchange=e=>{for(const im of document.querySelectorAll('img'))im.src=im.dataset[e.target.value]}</script></html>'''
 if pilot:page=page.replace('48张','16张')
 (out/'index.html').write_text(page,encoding='utf-8');print(out)
 return out

if __name__=='__main__':generate('--pilot' in sys.argv)
