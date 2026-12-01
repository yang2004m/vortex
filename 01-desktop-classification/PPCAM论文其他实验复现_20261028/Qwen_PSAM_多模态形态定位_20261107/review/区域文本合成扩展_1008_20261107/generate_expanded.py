"""CPU-only expanded region-text candidates; deterministic groups, no model/training."""
from pathlib import Path
import sys,os,json,hashlib,importlib.util,csv,html,shutil,datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont

R=Path(__file__).resolve().parent;PREVIOUS=R.parent/'区域文本合成预览_20261107'
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('previous_renderer',PREVIOUS/'generate_pairs.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
yy,xx=np.mgrid[:440,:440];pix=np.c_[xx.ravel(),yy.ravel()];FOV=d.fov
OUT=R/'dataset';FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
FAMILIES=list(d.SHAPES)
PARENTS=63
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p=Path(p);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def geometry(family,index):
 seed=2611075100+FAMILIES.index(family)*100003+index*193;rng=np.random.default_rng(seed)
 if family=='spiral':
  u=np.linspace(0,1,850);turn=float(rng.uniform(2.35,3.15));inner=float(rng.uniform(12,20));outer=float(rng.uniform(58,83));phase=rng.uniform(-np.pi,np.pi)
  th=phase+turn*np.pi*u**rng.uniform(.78,1.1)
  rad=(inner+outer*u**rng.uniform(1.1,1.5))*(1+rng.uniform(.04,.13)*np.sin(2.4*th+rng.uniform(-1,1)))
  q=np.c_[rad*np.cos(th),rng.uniform(.62,.94)*rad*np.sin(th)]
  direction=q[-1]-q[-10];direction/=np.linalg.norm(direction)
  end=q[-1]+rng.uniform(45,90)*direction+np.array([rng.uniform(-14,14),rng.uniform(-10,10)])
  tail,_=d.smooth_curve(np.array([q[-1],q[-1]+direction*24,end]),230);q=np.r_[q,tail[1:]]
  geometric_family_parameters=dict(total_angle_pi=turn,inner_radius=inner,radial_growth=outer)
 else:
  points=np.asarray(d.SHAPES[family]['points'],float).copy()
  # Smooth non-rigid control-point changes, in addition to pose/lighting changes.
  noise=gaussian_filter1d(rng.normal(size=points.shape),1.0,axis=0)
  noise/=max(noise.std(),1e-8);points+=noise*rng.uniform(1.5,4.5)
  points[:,1]*=rng.uniform(.78,1.28)
  points[:,0]*=rng.uniform(.88,1.10)
  q,_=d.smooth_curve(points,1050);geometric_family_parameters=dict(control_points=points.tolist())
 shear=float(rng.uniform(-.28,.28));q[:,0]+=shear*q[:,1]+rng.uniform(-.0008,.0008)*q[:,1]**2
 vortex_center=rng.uniform([-30,-18],[35,18]);relative=q-vortex_center;radius=np.linalg.norm(relative,axis=1)
 twist=float(rng.uniform(-.22,.22));ang=twist*np.exp(-(radius/rng.uniform(60,95))**2)
 q=vortex_center+np.c_[np.cos(ang)*relative[:,0]-np.sin(ang)*relative[:,1],np.sin(ang)*relative[:,0]+np.cos(ang)*relative[:,1]]
 mirror=bool(rng.random()<.5)
 if mirror:q[:,0]*=-1
 scale=float(rng.uniform(.5,1.05));angle=float(rng.uniform(-np.pi,np.pi));rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
 center=rng.uniform(145,295,2);q=q@rot.T*scale+center
 maxrad=np.linalg.norm(q-219.5,axis=1).max();shrink=min(1.,188/maxrad);q=219.5+(q-219.5)*shrink
 u=np.linspace(0,1,len(q));direction=q[-1]-q[0];normal=np.array([-direction[1],direction[0]])/np.linalg.norm(direction)
 bridge=(1-u[:,None])*q[0]+u[:,None]*q[-1]+normal*rng.uniform(-10,10)*np.sin(np.pi*u)[:,None]
 return q,bridge,rng,dict(seed=seed,shear=shear,local_twist=twist,mirror=mirror,scale=scale,angle=angle,frame_shrink=shrink,parameters=geometric_family_parameters)

def scene(q,control,rng):
 distance,_=cKDTree(np.r_[q,control]).query(pix)
 protection=1-np.exp(-(distance.reshape(440,440)/rng.uniform(18,25))**4)
 emission=np.zeros((440,440),np.float32);u=np.linspace(0,1,550)
 count=int(rng.integers(5,9));axis=rng.uniform(-np.pi,np.pi);tangent=np.array([np.cos(axis),np.sin(axis)]);normal=np.array([-tangent[1],tangent[0]])
 offsets=np.linspace(-165,165,count)+rng.uniform(-12,12,count)
 for j,offset in enumerate(offsets):
  along=(u-.5)*490;across=offset+rng.uniform(12,28)*np.sin(u*rng.uniform(3,5)+j)+rng.uniform(4,13)*np.cos(u*rng.uniform(6,9)+j)
  qb=219.5+along[:,None]*tangent+across[:,None]*normal
  a,b,_,_=d.draw_band(qb,u,rng,rng.uniform(9,24),rng.uniform(20,70),asym=rng.uniform(-1,1))
  emission+=(a+b)*(.62+.38*np.cos(xx/rng.uniform(40,80)+j))*protection
 for _ in range(18):
  cx,cy=rng.uniform(40,400,2);a=axis+rng.uniform(-.8,.8);dx=xx-cx;dy=yy-cy
  along=dx*np.cos(a)+dy*np.sin(a);across=-dx*np.sin(a)+dy*np.cos(a)
  emission+=rng.uniform(2,13)*np.exp(-.5*((along/rng.uniform(15,40))**2+(across/rng.uniform(3,10))**2))*protection
 spots=[];tree=cKDTree(np.r_[q,control])
 for _ in range(int(rng.integers(1,4))):
  for trial in range(200):
   xy=rng.uniform(50,390,2);rad=float(rng.uniform(4,11))
   if np.linalg.norm(xy-219.5)<180 and tree.query(xy)[0]>rad+30:break
  else:raise RuntimeError('No safe light-spot position')
  dd=np.hypot(xx-xy[0],yy-xy[1]);emission+=rng.uniform(75,145)/(1+np.exp(np.clip((dd-rad)/1.6,-50,50)))
  spots.append(dict(center=xy.tolist(),radius=rad))
 haze=gaussian_filter(rng.normal(size=(440,440)),rng.uniform(17,27));haze/=haze.std()
 bg=np.clip(rng.uniform(5,11)+rng.uniform(1,4)*haze+rng.uniform(5,12)*(yy/440)**2,1,34)
 noise=rng.normal(0,rng.uniform(.6,1.1),(440,440))
 return emission,bg,noise,spots,count

def describe(family,variant,level,region,spot_count,arc_count,width,angle,mean_intensity):
 definition=d.SHAPES[family]
 if variant=='target':base_en,base_zh=definition['en'],definition['cn']
 else:base_en='A smooth auroral bridge follows a single gently bending path between the two ends of the designated region.';base_zh='平滑极光带沿单向缓弯路径连接指定区域两端。'
 box=region['bbox_xyxy_original'];cx=(box[0]+box[2])/2/440;cy=(box[1]+box[3])/2/440
 xname=('left','左侧') if cx<.4 else ('right','右侧') if cx>.6 else ('middle','中部')
 yname=('upper','上部') if cy<.4 else ('lower','下部') if cy>.6 else ('central','中央')
 contrast_en='The principal band uses the lower-illumination version of this scene.' if level=='dim' else 'The principal band uses the higher-illumination version of this scene.'
 contrast_zh='主带是同组中较暗的版本。' if level=='dim' else '主带是同组中较亮的版本。'
 width_en='The continuous band includes both narrow and broadened sections along its length.'
 width_zh='连续带沿长度方向同时包含收窄段和膨宽段。'
 context_en=f'{spot_count} round luminous background spot'+('s lie' if spot_count>1 else ' lies')+f' outside the designated ribbon, with {arc_count} generated surrounding bands.'
 context_zh=f'指定主带外有{spot_count}处圆形背景亮点，四周生成了{arc_count}条干扰带。'
 location_en=f'The described region is in the {yname[0]} {xname[0]} portion of the image.'
 location_zh=f'所描述区域位于图像{yname[1]}、{xname[1]}位置。'
 captions=[dict(kind='geometry_appearance',text_en=base_en+' '+width_en+' '+contrast_en,text_zh=base_zh+width_zh+contrast_zh),
           dict(kind='region_context',text_en=base_en+' '+location_en+' '+context_en,text_zh=base_zh+location_zh+context_zh),
           dict(kind='comprehensive',text_en=base_en+' '+contrast_en+' '+location_en+' '+context_en,text_zh=base_zh+contrast_zh+location_zh+context_zh)]
 return captions,dict(generated_width_min_pixels=float(width.min()),generated_width_max_pixels=float(width.max()),
  foreground_support_mean_intensity=float(mean_intensity),display_rotation_radians=angle,round_background_spots=spot_count,generated_background_bands=arc_count,
  visibility_note='Spot/band counts describe generator layers, not a claim that every layer is visually resolved.')

def worker(task):
 family,index=task;q,control,rng,meta=geometry(family,index);u=np.linspace(0,1,len(q));background,bg,noise,spots,arc_count=scene(q,control,rng)
 group=f'{family}_{index+1:04d}';definition=d.SHAPES[family]
 base={'fold':[14,28,26,11,7,14,25,12],'s_bend':[14,29,24,13,16,27,22,10],
       'hook':[13,26,24,16,10,8,9,6],'spiral':[5,7,8,12,19,14,11,7]}[family]
 wk=np.array(base)*rng.uniform(.72,1.15)*np.clip(gaussian_filter1d(rng.uniform(.7,1.3,8),.7),.72,1.25)
 lk=gaussian_filter1d(rng.uniform(.45,1.5,8),.5)
 if family=='spiral':lk[:2]=[1.1,1.1]
 peak=float(rng.uniform(115,170));rows=[];geometric_arrays={}
 for variant,path in [('target',q),('control',control)]:
  material_rng=np.random.default_rng(meta['seed']+778)
  core,halo,width,strength=d.draw_band(path,u,material_rng,float(wk.mean()),peak,asym=.65,width_knots=wk,light_knots=lk)
  texture=gaussian_filter(np.random.default_rng(meta['seed']+232).normal(size=(440,440)),(2,5));texture/=texture.std()
  principal=core*np.clip(1+.12*texture,.6,1.4)+halo
  direction=path[-1]-path[0];direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
  blurred=gaussian_filter(core,1.8);curtain=np.zeros_like(core)
  for dist in range(2,52,2):
   delta=(normal*.8+direction*.35)*dist
   curtain+=shift(blurred,(delta[1],delta[0]),order=1,mode='constant')*.034*np.exp(-dist/24)
  principal+=curtain;principal+=.13*gaussian_filter(principal,5)+.045*gaussian_filter(principal,11)
  mask=d.mask_for(path,width);ys,xs=np.where(mask);box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
  assert np.linalg.norm(path-219.5,axis=1).max()+width.max()*.58<219
  mp=OUT/'masks'/f'{group}_{variant}.png';Image.fromarray(mask.astype('uint8')*255).save(mp)
  geometric_arrays[variant+'_centerline']=path;geometric_arrays[variant+'_width']=width
  for level,gain in [('dim',.50),('bright',1.30)]:
   emission=background+gain*principal
   im=np.uint8(np.clip((bg+(255-bg)*(1-np.exp(-emission/130))+noise)*FOV,0,255))
   ident=f'{group}_{variant}_{level}';ip=OUT/'images'/f'{ident}.png';Image.fromarray(im).save(ip)
   boxed=Image.fromarray(im).convert('RGB');ImageDraw.Draw(boxed).rectangle(box,outline=(255,128,60),width=2);boxed.save(OUT/'boxed'/f'{ident}.jpg',quality=93)
   region=dict(region_id='r1',bbox_xyxy_original=box,bbox_convention='continuous xyxy; xmax/ymax exclusive',curve_mask=f'masks/{mp.name}',mask_sha256=sha(mp),
      geometry_family=family if variant=='target' else 'smooth_bridge',semantic_acceptance='pending_user_review',caption_origin='Original bilingual descriptions from saved geometry/render parameters; not generated per-image physical truth.')
   captions,attributes=describe(family,variant,level,region,len(spots),arc_count,width,meta['angle'],im[mask].mean());region.update(captions=captions,attributes=attributes)
   rows.append(dict(id=ident,image=f'images/{ip.name}',image_sha256=sha(ip),size=[440,440],mode='L',group_id=group,pair_id=group+'_'+level,
      geometry_parent_id=group,background_parent_id=group,family=family,variant=variant,brightness=level,regions=[region],image_class_label=None,
      split='preview_only',real_pixels_copied=False,semantic_acceptance='pending_user_review'))
 np.savez_compressed(OUT/'geometry'/f'{group}.npz',**geometric_arrays,width_knots=wk,light_knots=lk)
 group_meta=dict(id=group,family=family,parameters=meta,spots=spots,background_bands=arc_count,
  background_emission_sha256=hashlib.sha256(background.tobytes()).hexdigest(),background_noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
  pair_rule='Shared background, noise and material profiles; only principal centerline or illumination changes.',
  note='Shape family is a procedural design label, not accepted physical auroral-vortex truth.')
 write(OUT/'geometry'/f'{group}.json',group_meta)
 return rows,group_meta

def gallery(rows,groups):
 styles='body{font:16px/1.6 system-ui;color:#24384a;background:#f3f6f8;margin:24px}header{max-width:1200px}.note{background:#fff0d7;padding:15px}.grid{display:grid;grid-template-columns:repeat(4,minmax(240px,1fr));gap:12px}article{background:white;padding:12px;border:1px solid #dce3e9}img{width:100%;max-width:440px}p{margin:6px 0}.en{font-size:13px;color:#586c7c}select,button{padding:8px;margin:5px}nav{margin:15px 0}@media(max-width:1050px){.grid{grid-template-columns:repeat(2,1fr)}}'
 template='<!doctype html><html lang="zh"><meta charset="utf-8"><title>1008张极光区域文本配对</title><style>'+styles+'</style>'
 template+='<header><h1>1008张极光区域—文本配对候选</h1><p class="note">4大类，252组采样几何，每组4张；每张3条中英文描述。全部为程序假图和待审区域标注，未训练、未自动赋真实正负类。背景层数量来自生成记录，不保证每一层都在图中清楚可辨。</p><p>同组目标／平滑控制及明暗版本共享背景。形态、带宽、局部扭转、位置、朝向和周围干扰均有变化。仍只有4大类生成规则，不能称为252个独立真实事件。</p><select id="view"><option value="image">原图</option><option value="boxed">设计框</option><option value="mask">支持掩膜</option></select><select id="caption"><option value="0">形态＋外观</option><option value="1">区域＋背景</option><option value="2">综合描述</option></select> <a href="../index.html">总目录</a></header>'
 pages=[]
 for page,start in enumerate(range(0,len(groups),12)):
  chosen=groups[start:start+12];ids={g['id'] for g in chosen};part=[r for r in rows if r['group_id'] in ids]
  prev=f'page_{max(0,page-1)+1:02d}.html';nxt=f'page_{min(20,page+1)+1:02d}.html'
  body=f'<nav><a href="{prev}">上一页</a> · 第{page+1}/21页 · <a href="{nxt}">下一页</a></nav>'
  for g in chosen:
   body+='<h2>'+g['id']+' · '+d.SHAPES[g['family']]['zh']+'</h2><div class="grid">'
   for r in part:
    if r['group_id']!=g['id']:continue
    reg=r['regions'][0];caps=html.escape(json.dumps(reg['captions'],ensure_ascii=False),quote=True)
    body+='<article data-captions="'+caps+'"><img loading="lazy" data-image="../'+r['image']+'" data-boxed="../boxed/'+r['id']+'.jpg" data-mask="../'+reg['curve_mask']+'" src="../'+r['image']+'"><b>'+r['id']+'</b><p class="zh">'+html.escape(reg['captions'][0]['text_zh'])+'</p><p class="en">'+html.escape(reg['captions'][0]['text_en'])+'</p></article>'
   body+='</div>'
  js='<script>document.getElementById("view").onchange=e=>{for(const im of document.querySelectorAll("img"))im.src=im.dataset[e.target.value]};document.getElementById("caption").onchange=e=>{for(const a of document.querySelectorAll("article")){const c=JSON.parse(a.dataset.captions)[Number(e.target.value)];a.querySelector(".zh").textContent=c.text_zh;a.querySelector(".en").textContent=c.text_en}}</script>'
  p=OUT/'pages'/f'page_{page+1:02d}.html';p.write_text(template+body+js,encoding='utf-8');pages.append(dict(page=page+1,images=len(part),families=sorted({r['family'] for r in part}),path=str(p.relative_to(OUT))))
 links=''.join(f'<li><a href="{p["path"]}">第{p["page"]}页 · {p["images"]}张 · {", ".join(p["families"])}</a></li>' for p in pages)
 home=template.replace('<a href="../index.html">总目录</a>','<a href="pages/page_01.html">从第1页开始</a>')+'<h2>分页浏览</h2><ol>'+links+'</ol><p><a href="captions.csv">3024条中英文说明CSV</a> · <a href="manifest.json">完整标注JSON</a></p>'
 (OUT/'index.html').write_text(home,encoding='utf-8')

def main():
 assert not OUT.exists(),'Preserve any existing run; use a fresh revision rather than overwrite.'
 OUT.mkdir()
 for n in ['images','boxed','masks','geometry','pages','source']:(OUT/n).mkdir()
 shutil.copyfile(Path(__file__),OUT/'source/generate_expanded.py')
 shutil.copyfile(PREVIOUS/'generate_pairs.py',OUT/'source/previous_generate_pairs.py')
 for p in (PREVIOUS/'source').glob('*.py'):shutil.copyfile(p,OUT/'source'/p.name)
 tasks=[(family,i) for family in FAMILIES for i in range(PARENTS)];rows=[];groups=[]
 write(OUT/'generation_plan.json',dict(images=1008,groups=252,per_group_images=4,families=FAMILIES,captions_per_image=3,workers=4,optimizer_updates=0,model_forwards=0))
 with ThreadPoolExecutor(max_workers=4) as pool:
  for count,(rr,g) in enumerate(pool.map(worker,tasks),1):
   rows.extend(rr);groups.append(g)
   if count%8==0 or count==len(tasks):
    print(f'GENERATED {count}/252 groups | {len(rows)}/1008 images',flush=True)
    write(OUT/'generation_status.json',dict(status='RUNNING',groups=count,images=len(rows)))
 assert len(rows)==1008 and len(groups)==252 and len({r['id'] for r in rows})==1008
 for r in rows:
  im=Image.open(OUT/r['image']);assert im.size==(440,440) and im.mode=='L' and sha(OUT/r['image'])==r['image_sha256']
  reg=r['regions'][0];mask=np.asarray(Image.open(OUT/reg['curve_mask']))>0;ys,xs=np.where(mask)
  assert reg['bbox_xyxy_original']==[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
  assert sha(OUT/reg['curve_mask'])==reg['mask_sha256']
 captions=[c['text_en'] for r in rows for c in r['regions'][0]['captions']]
 write(OUT/'manifest.json',dict(schema='aurora_region_text_expanded_v1',rows=rows,groups=groups,images=1008,geometry_groups=252,template_families=4,
     caption_records=3024,unique_english_full_captions=len(set(captions)),semantic_acceptance='pending_user_review',class_labels_not_assigned=True,split='preview_only',
     source_sha256={p.name:sha(p) for p in (OUT/'source').glob('*.py')},limitations=['Parameter samples, not independent real observations.','Generated background layer counts need not equal visually distinguishable bands.','Paired and illumination siblings must remain in the same split.','No model training or evaluation performed.']))
 with (OUT/'regions.jsonl').open('w',encoding='utf-8') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 with (OUT/'captions.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['image_id','image','group_id','kind','text_zh','text_en','bbox_xyxy_original','curve_mask']);w.writeheader()
  for r in rows:
   for c in r['regions'][0]['captions']:w.writerow(dict(image_id=r['id'],image=r['image'],group_id=r['group_id'],bbox_xyxy_original=r['regions'][0]['bbox_xyxy_original'],curve_mask=r['regions'][0]['curve_mask'],**c))
 gallery(rows,groups)
 # Fixed examples: first two target-bright groups per family, chosen before inspection.
 sheet=Image.new('RGB',(960,4*262),(246,248,250));draw=ImageDraw.Draw(sheet)
 for k,family in enumerate(FAMILIES):
  for j,index in enumerate([0,1,31,62]):
   r=next(r for r in rows if r['group_id']==f'{family}_{index+1:04d}' and r['variant']=='target' and r['brightness']=='bright')
   sheet.paste(Image.open(OUT/r['image']).resize((230,230)).convert('RGB'),(j*240,k*262));draw.text((j*240+4,k*262+234),r['group_id'],font=FONT,fill=(25,40,55))
 sheet.save(OUT/'fixed_preview_16.png')
 write(OUT/'generation_status.json',dict(status='COMPLETE',images=1008,groups=252,captions=3024))
 write(OUT/'integrity_receipt.json',dict(status='PASS',images=1008,geometry_groups=252,template_families=4,caption_records=3024,
   unique_english_full_captions=len(set(captions)),image_sha='PASS',bbox_mask='PASS',model_forwards=0,optimizer_updates=0,semantic_acceptance='pending_user_review'))
 print('COMPLETE',OUT,'| caption records 3024 | unique full captions',len(set(captions)),flush=True)

if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback
  if OUT.exists():write(OUT/'failure.json',dict(traceback=traceback.format_exc(),automatic_retry=False))
  raise
