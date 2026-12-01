"""Five CPU visual repairs following the user's fluid-ribbon prompt. No training."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,importlib.util,json,math,shutil,sys,time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
FAILED=BASE/'synthesis_preview_20261102_182011_385472'
PROMPT=Path('C:/Users/DeepLearningGroup/Desktop/涡旋.md')
STYLE=ROOT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/training_source/generator/boxed_morphology_preview.py'
FLOW=ROOT/'review/流场涡旋合成_20261102/flow_geometry.py'
SELECTED=[1,4,6,12,13]
WIDTHS=[
 [6,15,31,35,25,10,9,16,27,13],
 [7,20,29,23,10,19,12,27,21,8],
 [5,17,29,23,11,9,18,32,23,6],
 [8,23,33,25,13,11,15,29,32,11],
 [7,21,36,29,19,11,13,16,10,5]]
LIGHT=[
 [.05,.25,1.0,1.55,1.35,.55,.65,1.15,.95,.1],
 [.08,.35,1.2,.9,.6,.7,1.05,1.5,.8,.1],
 [.06,.4,1.45,1.15,.6,.65,.9,1.35,.85,.08],
 [.08,.7,1.4,1.05,.5,.6,.85,1.3,.85,.12],
 [.05,.25,.9,1.4,1.2,.85,.9,.8,.6,.1]]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def execute():
    started=time.monotonic();out=BASE/datetime.now().strftime('prompt_repair_%Y%m%d_%H%M%S_%f');out.mkdir(exist_ok=False)
    for name in ['source','images','masks','geometry','params','references','annotated']:(out/name).mkdir()
    shutil.copy2(__file__,out/'source'/Path(__file__).name);shutil.copy2(PROMPT,out/'source/涡旋.md');shutil.copy2(FLOW,out/'source/flow_geometry.py')
    source_text=STYLE.read_text(encoding='utf-8');node=next(n for n in ast.parse(source_text).body if isinstance(n,ast.FunctionDef) and n.name=='draw_band')
    # Arc-integrated continuous emission avoids nearest-branch Voronoi seams at broad folds.
    glow_path=ROOT/'review/流场涡旋合成_20261102/glow_render.py'
    glow_text=glow_path.read_text(encoding='utf-8')
    splat_node=next(n for n in ast.parse(glow_text).body if isinstance(n,ast.FunctionDef) and n.name=='splat_curve')
    splat=ast.get_source_segment(glow_text,splat_node).replace('yy,xx=np.mgrid[y0:y1,x0:x1]','if x0>=x1 or y0>=y1: continue\n        yy,xx=np.mgrid[y0:y1,x0:x1]')
    helper='import numpy as np\nfrom scipy.ndimage import gaussian_filter,gaussian_filter1d\n'
    helper+='def normal(q):\n    t=np.gradient(q,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9);return np.c_[-t[:,1],t[:,0]]\n'
    helper+=splat+'\n'
    helper+='''
def draw_band(q,u,rng,width,peak,asym=.6,width_knots=None,light_knots=None):
    w=np.interp(u,np.linspace(0,1,len(width_knots)),width_knots) if width_knots is not None else np.full(len(u),width)
    strength=np.interp(u,np.linspace(0,1,len(light_knots)),light_knots) if light_knots is not None else np.ones(len(u))
    knots=gaussian_filter1d(rng.uniform(.65,1.2,20),1)
    strength*=np.interp(u,np.linspace(0,1,len(knots)),knots)
    strength*=.15+.85*np.sin(np.pi*u)**.4
    asymmetry=asym*(.6+.25*np.sin(5*u+rng.uniform(0,6.28)))
    core=splat_curve(q,w,peak*strength,440,asymmetry)
    broad=.24*gaussian_filter(core,float(np.mean(w)*.52))
    return core,broad,w,strength
'''
    (out/'source/render_style.py').write_text(helper,encoding='utf-8')
    flow=load_module(out/'source/flow_geometry.py','repair_flow');style=load_module(out/'source/render_style.py','repair_style')
    refs=read(FAILED/'source/parent_manifest.json')['records'];rows=[];cards=[];tiles=[]
    yy,xx=np.mgrid[:440,:440];pixels=np.c_[xx.ravel(),yy.ravel()];radius=np.hypot(xx-219.5,yy-219.5);fov=np.clip((219.5-radius)/1.5,0,1)
    for i,index in enumerate(SELECTED):
        if time.monotonic()-started>300:raise RuntimeError('Five-minute CPU repair preview budget exceeded')
        r=refs[index-1];assert r['proposed_split']=='train' and sha(r['image_path'])==r['image_sha256']
        oldp=read(FAILED/'geometry'/f'parent_{index:02d}.json')
        with np.load(FAILED/'geometry'/f'parent_{index:02d}.npz',allow_pickle=False) as z:base=z['full_centerline'].copy();oldlocal=z['local_centerline'].copy()
        rng=np.random.default_rng(260620+i*919);u=np.linspace(0,1,len(base));n=flow.normal(base)
        center=oldlocal.mean(0)
        p={'seed':260620+i*919,'shear':float(rng.uniform(-.13,.13)),'strain':float(rng.uniform(-.035,.035)),
           'quadratic_shear':float(rng.uniform(-.035,.035)), 'integration_time':1.,'rk4_steps':48,
           'vortices':[{'center':[.06,-.03],'sigma':[.65,.4],'omega':float([.35,-.4,.3,-.28,.22][i]),'drift':[.04,-.02],'asymmetry':.32}],
           'smooth_modes':[{'kx':float(rng.uniform(.6,1.7)),'ky':float(rng.uniform(.6,1.8)),'amplitude':float(rng.uniform(.012,.035)),'phase':float(rng.uniform(0,6.28))} for _ in range(4)]}
        width=np.interp(u,np.linspace(0,1,len(WIDTHS[i])),WIDTHS[i])
        # Advect both boundaries with the same field; thickness responds to shear and stretch.
        material=np.stack([base,base-n*width[:,None]/2,base+n*width[:,None]/2])
        deformed=flow.advect((material-center)/150,p)*150+center
        q=deformed[0];physical_width=np.linalg.norm(deformed[2]-deformed[1],axis=1)
        physical_width=gaussian_filter1d(physical_width,9).clip(6,42)
        prefix=249;local_len=len(oldlocal);local=q[prefix:prefix+local_len]
        width_knots=np.interp(np.linspace(0,1,40),u,physical_width).tolist()
        # Width and brightness are purposefully not constant along the ribbon.
        core,broad,w,strength=style.draw_band(q,u,rng,1.,float([205,190,185,165,205][i]),width_knots=width_knots,light_knots=LIGHT[i])
        texture=gaussian_filter(rng.normal(size=(440,440)),(2.5,7));texture/=max(texture.std(),1e-8)
        material_variation=gaussian_filter(rng.normal(size=(440,440)),(1.2,4));material_variation/=max(material_variation.std(),1e-8)
        emission=np.maximum(core*np.clip(1+.16*texture+.05*material_variation,.4,1.7)+broad,0)
        # Unequal one-sided curtains: extended surface light, not a symmetric blurred line.
        tangent=q[-1]-q[0];tangent/=max(np.linalg.norm(tangent),1e-6);no=np.array([-tangent[1],tangent[0]])
        curtain=np.zeros_like(emission)
        for distance in range(3,62,3):
            delta=(no*.9+tangent*.25)*distance
            curtain+=shift(gaussian_filter(core,(2,4)),(delta[1],delta[0]),order=1,mode='constant')*.027*np.exp(-distance/33)
        emission+=curtain+.10*gaussian_filter(core,7)+.04*gaussian_filter(core,17)
        # Faint material-following strands have interrupted illumination, not equal parallel strokes.
        for offset in [-.8,.65,1.15]:
            strand=flow.advect((base+n*width[:,None]*offset-center)/150,p)*150+center
            strand_w=(np.asarray(width_knots)*rng.uniform(.11,.23)).clip(1.5,5).tolist()
            light=(gaussian_filter1d(rng.uniform(.05,.6,15),.8)).tolist()
            c,b,_,_=style.draw_band(strand,u,rng,1.,float(rng.uniform(9,22)),width_knots=strand_w,light_knots=light)
            emission+=c+b*.3
        dlocal,near=cKDTree(local).query(pixels);protect=gaussian_filter((dlocal.reshape(440,440)<28).astype(float),8)
        # Irregularly located patchy neighbor bands. Their gaps/widths/curvature are independent.
        for j in range(9):
            ctr=rng.uniform(35,405,2);angle=np.arctan2(tangent[1],tangent[0])+rng.uniform(-.45,.45)
            t=np.array([np.cos(angle),np.sin(angle)]);nn=np.array([-t[1],t[0]])
            s=np.linspace(-rng.uniform(35,110),rng.uniform(35,110),250)
            bends=np.interp(np.linspace(0,1,250),np.linspace(0,1,7),gaussian_filter1d(rng.normal(0,13,7),.8))
            fragment=ctr+t[None,:]*s[:,None]+nn[None,:]*bends[:,None]
            wk=rng.uniform(9,28,7).tolist();lk=(np.sin(np.linspace(0,np.pi,7))**.5*rng.uniform(.3,1,7)).tolist()
            c,b,_,_=style.draw_band(fragment,np.linspace(0,1,250),rng,1.,float(rng.uniform(12,38)),width_knots=wk,light_knots=lk)
            emission+=(c+b)*(1-.9*protect)
        low=gaussian_filter(rng.normal(size=(440,440)),22);low/=max(low.std(),1e-8)
        bg=np.clip(8+3*low+6*(yy/440)**2,2,31)
        image=bg+(255-bg)*(-np.expm1(-emission/130));image+=rng.normal(0,.8,(440,440))
        image=np.uint8(np.clip(image*fov,0,255))
        localw=w[prefix:prefix+local_len];mask=(dlocal.reshape(440,440)<localw[near].reshape(440,440)*.5)&(radius<217)
        ys,xs=np.where(mask);bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
        rid=f'repair_{i+1:02d}';im=Image.fromarray(image);im.save(out/'images'/f'{rid}.png');Image.fromarray(np.uint8(mask)*255).save(out/'masks'/f'{rid}.png')
        np.savez_compressed(out/'geometry'/f'{rid}.npz',centerline=q,local_centerline=local,width=w,material_boundary_minus=deformed[1],material_boundary_plus=deformed[2])
        write(out/'params'/f'{rid}.json',{'flow':p,'base_trace_source':str(FAILED/'geometry'/f'parent_{index:02d}.npz'),
             'width_knots':width_knots,'light_knots':LIGHT[i],'algorithm':'reference-guided material ribbon with shared RK4 boundary advection, arc-integrated continuous asymmetric emission, heterogeneous opacity and directional curtains',
             'new_physical_observation':False,'physical_MHD_solver':False,'no_real_pixels_composited':True,
             'stars_or_bright_disks_added':False,'scope':'geometry/emission repair preview; extra bright disk distractors deferred to isolate prompt compliance',
             'reference_id':r['id'],'reference_sha256':r['image_sha256'],'source_split':'train','width_range':[float(w.min()),float(w.max())],
             'width_coefficient_of_variation':float(w.std()/w.mean()),'saturated_fraction_in_fov':float(np.mean(image[radius<210]>=250))})
        reference=Image.open(r['image_path']).convert('RGB');rd=ImageDraw.Draw(reference);rd.rectangle(r['xyxy'],outline='#00e5ff',width=3);reference.save(out/'references'/f'{rid}.png')
        ann=im.convert('RGB');ImageDraw.Draw(ann).rectangle(bbox,outline='#ffbe50',width=2);ann.save(out/'annotated'/f'{rid}.png')
        rows.append({'id':rid,'image':f'images/{rid}.png','sha256':sha(out/'images'/f'{rid}.png'),'size':[440,440],'reference_id':r['id'],'reference_parent_index':index,
            'source_group':r['source_group'],'source_split':'train','generated_design_box_xyxy':bbox,'geometry':f'geometry/{rid}.npz',
            'training_eligible':False,'visual_acceptance':'pending user','centerline_status':'deformed visual hypothesis, not human centerline truth'})
        cards.append(f'<article><h2>{i+1:02d} · {r["filename"]}</h2><div class="panels"><figure><img src="references/{rid}.png"><figcaption>真实训练参考＋人工框</figcaption></figure><figure><img src="images/{rid}.png"><figcaption>按提示词修正 · 440×440 · 无框原图</figcaption><details><summary>查看局部设计框</summary><img src="annotated/{rid}.png"></details></figure></div></article>')
        tiles.append(im);print(f'Prompt repair CPU preview {i+1}/5',flush=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    sheet=Image.new('RGB',(1320,45+2*470),(17,24,32));d=ImageDraw.Draw(sheet)
    d.text((12,12),'按《涡旋.md》修正的5张预览：不均匀宽度、流场形变、弥散光幕；无训练',font=font,fill='white')
    for i,im in enumerate(tiles):
        x=i%3*440;y=45+i//3*470;sheet.paste(im,(x,y));d.text((x+8,y+444),f'{i+1:02d} 新修正版 · 视觉待审',font=font,fill='white')
    sheet.save(out/'修正预览.png')
    write(out/'manifest.json',{'prompt_path':str(PROMPT),'prompt_sha256':sha(PROMPT),'records':rows,'images':5,'new_model_forwards':0,'new_optimization':0,
        'previous_50_user_rejected':str(FAILED),'preview_only':True,'source_policy':'train references only; no validation/test source rendered'})
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>按涡旋提示词修正预览</title><style>body{background:#111820;color:#edf1f5;font:17px system-ui;max-width:1050px;margin:auto;padding:22px}p{line-height:1.7}article{padding:15px;margin:22px 0;background:#1c2937}.panels{display:grid;grid-template-columns:1fr 1fr;gap:15px}figure{margin:0}img{width:100%}figcaption{padding:9px}</style><h1>按《涡旋.md》重新修正的5张预览</h1><p>撤回上一批细线风格。修正版增加非均匀宽度、局部膨胀、暗尾、非对称光幕；对带状边界施加同一RK4流场形变。此轮先不加星点或明亮圆斑，集中检查主体是否接近真实参考。它仍是视觉几何模拟，不是经过验证的极光物理模型。</p><p>全部440×440，合成图未复制真实像素。仅使用训练参考；视觉质量待用户确认，未加入训练。</p>'+''.join(cards)+'</html>'
    (out/'修正预览.html').write_text(page,encoding='utf-8')
    write(FAILED/'user_rejection_receipt.json',{'status':'REJECTED_BY_USER','user_feedback':'你这次生成的极光好烂，我之前上传过一次生成极光的提示词','formal_training_eligible':False,'source_files_preserved':True,'new_optimization':0})
    write(out/'technical_receipt.json',{'status':'CPU_GENERATION_COMPLETE_VISUAL_PENDING','images':5,'size':[440,440],'new_model_forwards':0,'new_optimization':0,
        'elapsed_seconds':time.monotonic()-started,'prompt_sha256':sha(PROMPT),'generator_sha256':sha(__file__),
        'outputs_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
    write(BASE/'latest_synthesis_preview.json',{'output':str(out),'images':5,'status':'prompt_repair_visual_pending','previous_50_status':'rejected_by_user','new_optimization':0})
    print(out)

if __name__=='__main__':execute()
