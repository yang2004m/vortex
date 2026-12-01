"""Five human-box-informed geometry reconstructions; no real pixel copying or training.

Hand-estimated ridge control points encode observed folds. These are design derivatives,
not independent new observations, not automatically verified vortex masks.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,zipfile
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from glow_render import splat_curve,tube_mask

ROOT=Path(__file__).resolve().parent
PROTOTYPES=[
 {'index':1,'box_index':0,'name':'01_窄暗缝回折','points':[[105,399],[146,339],[180,282],[200,238],[220,195],[226,182],[229,199],[237,211],[250,193],[268,149],[285,99],[288,53]],'peak':205,'width':12},
 {'index':3,'box_index':0,'name':'02_暗弱横向折返','points':[[47,112],[85,148],[119,179],[151,199],[183,210],[197,220],[183,230],[166,237],[193,239],[221,250],[244,270],[265,300],[293,317],[332,320],[365,333],[389,324]],'peak':125,'width':10},
 {'index':6,'box_index':0,'name':'03_扁长双臂回钩','points':[[52,259],[109,252],[157,241],[201,219],[236,210],[229,218],[209,231],[194,240],[199,247],[218,246],[245,229],[269,206],[291,178],[328,163],[370,165],[402,162]],'peak':180,'width':8},
 {'index':7,'box_index':0,'name':'04_宽臂局部折入','points':[[34,211],[78,197],[121,185],[160,179],[185,183],[198,191],[190,196],[169,201],[153,209],[173,216],[206,217],[240,209],[274,200],[307,210],[348,219],[386,211]],'peak':220,'width':12},
 {'index':19,'box_index':0,'name':'05_斜向窄折带','points':[[48,318],[91,302],[131,277],[165,252],[196,227],[222,202],[242,177],[244,169],[243,190],[228,215],[211,238],[209,246],[226,232],[251,200],[266,170],[275,133]],'peak':140,'width':7.5}
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def smooth_curve(points,count=1150):
    points=np.asarray(points,dtype=float)
    s=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    t=np.linspace(0,s[-1],count)
    return CubicSpline(s,points,bc_type='natural')(t),t/s[-1]

def draw_band(q,u,rng,width,peak,asym=.6,width_knots=None,light_knots=None):
    values=gaussian_filter1d(rng.uniform(.35,1.5,28),1)
    strength=np.interp(u,np.linspace(0,1,len(values)),values)
    w=width*(.7+.4*np.sin(5*u+rng.uniform(0,6))+.3*np.exp(-((u-.68)/.16)**2))
    if width_knots is not None:
        w=np.interp(u,np.linspace(0,1,len(width_knots)),width_knots)
        w*=1+.08*np.sin(13*u)
    if light_knots is not None:
        strength*=np.interp(u,np.linspace(0,1,len(light_knots)),light_knots)
    strength*=.18+.82*np.sin(np.pi*u)**.25
    # Separate the sharp limb from a much wider displaced translucent curtain.
    # Nearest material ridge sampling avoids fold-caustic spikes from summing
    # large Gaussian normal stamps in areas where normal directions converge.
    yy,xx=np.mgrid[:440,:440];pixels=np.c_[xx.ravel(),yy.ravel()]
    distance,idx=cKDTree(q).query(pixels)
    tang=np.gradient(q,axis=0);tang/=np.maximum(np.linalg.norm(tang,axis=1,keepdims=True),1e-8)
    no=np.c_[-tang[:,1],tang[:,0]]
    sign=np.sign(np.sum((pixels-q[idx])*no[idx],axis=1))
    dn=distance*sign;sig=np.maximum(1,w[idx]/2.7)
    cross=.55*np.exp(-.5*(dn/sig)**2)+.45*np.exp(-.5*((dn-asym*sig)/(.64*sig))**2)
    core=(peak*strength[idx]*cross).reshape(440,440).astype('float32')
    broad=gaussian_filter(core,float(np.mean(w)*.62))*.37
    return core,broad,w,strength

def make_image(proto,ref,seed,return_layers=False):
    rng=np.random.default_rng(seed)
    points=np.array(proto['points'],dtype=float)
    box=np.array(ref['xyxy']);center=(box[:2]+box[2:])/2
    angle=float(rng.uniform(-.075,.075));scale=float(rng.uniform(.90,1.08))
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    offset=rng.uniform(-9,9,2)
    points=(points-center)@rot.T*scale+center+offset
    # Modest correlated shape deformation; preserve local topology and open dark slit.
    deformation=gaussian_filter1d(rng.normal(size=points.shape),1.25,axis=0)*2.2
    points+=deformation
    q,u=smooth_curve(points)
    tangent=np.gradient(q,axis=0);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
    n=np.c_[-tangent[:,1],tangent[:,0]]
    local=gaussian_filter1d(rng.normal(size=len(q)),30);local/=max(local.std(),1e-8)
    q+=n*local[:,None]*.15
    wk={1:[15,27,24,15,8,10,14,10],3:[13,16,9,15,8,20,21,11],
        6:[9,13,8,5,7,11,17,8],7:[13,25,26,17,13,12,12,8],19:[7,12,9,7,6,10,8,5]}[proto['index']]
    lk={1:[.5,1.4,1.5,1.0,.75,1.0,1.1,.4],3:[.4,1.0,.65,.5,.8,1.4,1.6,.8],
        6:[.6,1.6,1.3,1.0,1.0,.6,.5,.4],7:[.6,1.6,1.5,.8,.6,.5,.8,.3],19:[.8,1.4,.8,.65,.9,.7,.5,.2]}[proto['index']]
    core,broad,width,strength=draw_band(q,u,rng,proto['width'],proto['peak'],width_knots=wk,light_knots=lk)
    texture=gaussian_filter(rng.normal(size=(440,440)),(2,5));texture/=max(texture.std(),1e-8)
    core*=np.clip(1+.10*texture,.55,1.45)
    # Ray-like curtain is projected obliquely; it does not occlude the target band.
    tangent=points[-1]-points[0];tangent/=np.linalg.norm(tangent)
    normal=np.array([-tangent[1],tangent[0]])
    curtain=np.zeros_like(core)
    for distance in range(2,60,2):
        delta=(normal*.8+tangent*.45)*distance
        curtain+=shift(gaussian_filter(core,1.6),(delta[1],delta[0]),order=1,mode='constant')*.028*np.exp(-distance/32)
    emission=core+broad+curtain
    # Neighboring long arcs share the prevailing direction, but have distinct bends/intensity.
    for j,displacement in enumerate([-105,-75,-43,61,100,132]):
        v=np.linspace(0,1,750)
        qbg=(1-v[:,None])*points[0]+v[:,None]*points[-1]
        qbg+=normal[None,:]*(displacement+20*np.sin(v*3.2+j)+9*np.sin(v*6+j*2))[:,None]
        qbg+=tangent[None,:]*(7*np.sin(v*5+j))[:,None]
        c,b,_,_=draw_band(qbg,v,rng,float(rng.uniform(15,28)),float(rng.uniform(8,21)),asym=-.7)
        yy0,xx0=np.mgrid[:440,:440]
        proj=(np.stack([xx0,yy0],axis=-1)-points[0])@tangent/max(np.linalg.norm(points[-1]-points[0]),1)
        patch=np.zeros((440,440))
        for k in range(4):
            patch+=rng.uniform(.3,1)*np.exp(-((proj-rng.uniform(0,1))/rng.uniform(.025,.075))**2)
        emission+=(c+b)*np.minimum(patch,1.3)
    # Additional fragmented, elongated faint curtains, generated without source pixels.
    xx0,yy0=np.meshgrid(np.arange(440),np.arange(440))
    t0=(points[-1]-points[0]);t0/=np.linalg.norm(t0)
    for j in range(34):
        cx,cy=rng.uniform(20,420,2);a=np.arctan2(t0[1],t0[0])+rng.uniform(-.45,.45)
        along=(xx0-cx)*np.cos(a)+(yy0-cy)*np.sin(a)
        across=-(xx0-cx)*np.sin(a)+(yy0-cy)*np.cos(a)
        emission+=rng.uniform(1,10)*np.exp(-.5*((along/rng.uniform(12,35))**2+(across/rng.uniform(3,9))**2))
    emission=gaussian_filter(emission,1.3)
    emission+=.12*gaussian_filter(emission,4)+.07*gaussian_filter(emission,12)
    yy,xx=np.mgrid[:440,:440];radius=np.hypot(xx-219.5,yy-219.5)
    noise=rng.normal(size=(440,440));low=gaussian_filter(noise,21);low/=max(low.std(),1e-8)
    background=np.clip([7,10,19,15,12][proto['index']%5]+3*low+11*(yy/440)**2,2,43)
    result=background+(255-background)*(1-np.exp(-emission/130))
    result+=rng.normal(0,1.1,result.shape)
    result*=np.clip((220-radius)/1.2,0,1)
    image=np.uint8(np.clip(result,0,255))
    whole_mask=np.uint8((tube_mask(q,width,440)>.45)*(radius<220)*255)
    corners=np.array([[box[0],box[1]],[box[0],box[3]],[box[2],box[1]],[box[2],box[3]]])
    corners=(corners-center)@rot.T*scale+center+offset
    draft=np.r_[corners.min(0)-3,corners.max(0)+3].clip(0,440)
    result_params={'seed':seed,'prototype':proto,'rotation':angle,'scale':scale,'translation':offset.tolist(),
        'deformed_control_points_xy':points.tolist(),'core_width_pixels':width.tolist(),'ridge_strength_profile':strength.tolist(),
        'draft_local_design_region_xyxy':draft.tolist(),
        'region_status':'design envelope transformed from a human reference box; not a verified synthetic localization annotation',
        'real_pixels_copied':False,'mask_scope':'whole principal ribbon, not the local vortex instance'}
    if return_layers:
        return image,whole_mask,q,result_params,draft,{'background':background,'emission':emission,'principal':core+broad+curtain,'fov':np.clip((220-radius)/1.2,0,1),'noise':result-background-(255-background)*(1-np.exp(-emission/130))}
    return image,whole_mask,q,result_params,draft

def main():
    assert shutil.disk_usage(ROOT).free>20*1024**3
    analysis=Path(json.loads((ROOT/'latest_human_analysis.json').read_text(encoding='utf-8'))['output'])
    allrows=json.loads((analysis/'all_clear_boxes.json').read_text(encoding='utf-8'))
    out=ROOT/datetime.now().strftime('boxed_preview_%Y%m%d_%H%M%S');out.mkdir(exist_ok=False)
    for sub in ['images','masks','centerlines','params','references','source']:(out/sub).mkdir()
    for f in [Path(__file__),ROOT/'glow_render.py',ROOT/'flow_geometry.py']:shutil.copy2(f,out/'source'/f.name)
    refs=[];records=[]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    preview=Image.new('RGB',(1320,993),(23,25,30));pd=ImageDraw.Draw(preview)
    pd.text((12,10),'按人工框内局部折返重建 · 5张440×440 · 无框原图 · 训练暂停',font=font,fill='white')
    comparison=Image.new('RGB',(1100,5*246+40),(23,25,30));cd=ImageDraw.Draw(comparison)
    cd.text((10,8),'每行：人工框原图 / 新合成图 / 真实框内放大 / 合成设计区域放大',font=font,fill='white')
    for i,proto in enumerate(PROTOTYPES):
        ref=next(r for r in allrows if r['index']==proto['index'] and r['box_index']==proto['box_index'])
        assert sha(Path(ref['image_path']))==ref['source_sha256']
        im,mask,q,params,draft=make_image(proto,ref,260+i*10007)
        name=f'{i+1:04d}';ip=out/'images'/f'image_{name}.png';mp=out/'masks'/f'mask_{name}.png'
        Image.fromarray(im).save(ip);Image.fromarray(mask).save(mp)
        assert np.isfinite(q).all() and np.isfinite(im).all()
        write(out/'centerlines'/f'centerline_{name}.json',{'xy':q.tolist(),'scope':'whole principal ribbon; draft local region is separately recorded'})
        write(out/'params'/f'params_{name}.json',params)
        shutil.copy2(ref['review_path'],out/'references'/f"{name}_human_review.json")
        # Original crops are analysis evidence only, segregated from generated training candidates.
        with Image.open(ref['image_path']) as real:
            real=real.convert('RGB');rcrop=real.crop(tuple(ref['xyxy']));rcrop.save(out/'references'/f'{name}_real_crop.png')
            thumb=real.resize((220,220));td=ImageDraw.Draw(thumb);td.rectangle(tuple(v*.5 for v in ref['xyxy']),outline='#ff5555',width=1)
            y=40+i*246;comparison.paste(thumb,(0,y));comparison.paste(Image.fromarray(im).convert('RGB').resize((220,220)),(220,y))
            syntheticcrop=Image.fromarray(im).convert('RGB').crop(tuple(draft))
            for crop,x in [(rcrop,450),(syntheticcrop,780)]:
                crop.thumbnail((300,210));comparison.paste(crop,(x+(300-crop.width)//2,y+(220-crop.height)//2))
            cd.text((5,y+222),proto['name']+'；真实原序'+str(proto['index']),font=font,fill='white')
        px=(i%3)*440;py=45+(i//3)*474
        preview.paste(Image.fromarray(im).convert('RGB'),(px,py));pd.text((px+8,py+445),proto['name'],font=font,fill='white')
        refs.append(ref)
        records.append({'id':name,'image':str(ip.relative_to(out)),'sha256':sha(ip),'mask':str(mp.relative_to(out)),'mask_sha256':sha(mp),
            'reference_image_id':ref['image_id'],'reference_human_box':ref['xyxy'],'draft_design_region_xyxy':draft.tolist(),
            'visual_acceptance':'pending','annotation_status':'not verified, design envelope only',
            'parent_group_id':ref['image_id'],'independent_new_observation':False})
    preview.save(out/'preview_grid.png');comparison.save(out/'real_synthetic_comparison.png')
    write(out/'manifest.json',{'version':'human_box_informed_geometry_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'records':records,'references':refs,'analysis_directory':str(analysis),'size':[440,440],'mode':'L',
        'method':'manually estimated ridge control points from five visually inspected human-boxed cases; smooth perturbation, variable-width asymmetric core and curtain emission; procedural background arcs',
        'real_pixels_copied_into_synthetic_images':False,'new_model_forward':0,'new_optimization':0,'training_paused':True,
        'split_requirement':'reference-derived variants must stay with parent image in the same partition; design references cannot later be claimed as a blind test'})
    (out/'README.md').write_text('本批为人工框引导的形态重建预览，5张440×440灰度图。训练继续暂停。\n\n几何控制点来自对人工框选原图的人工视觉估计，再作小幅相关形变。没有复制真实图像像素；真实裁剪图仅在references和对照图中用作分析证据。该方法属于参考衍生重建，不是独立新观测，也不是已验证的物理模拟。不能声称已提高真实定位F1。\n\n主带掩膜覆盖整条带；局部设计区域只是参考框变换后的草案，不是经用户核准的新定位真值。尚未进入训练。后续若采纳，同一真实参考与其衍生图必须按parent_group_id在同一数据划分，避免泄漏。\n',encoding='utf-8')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,Path(out.name)/p.relative_to(out))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    write(ROOT/'latest_boxed_preview.json',{'output':str(out),'archive':str(archive),'archive_sha256':sha(archive)})
    print(json.dumps({'output':str(out),'images':5,'archive':str(archive)},ensure_ascii=False))
if __name__=='__main__':main()
