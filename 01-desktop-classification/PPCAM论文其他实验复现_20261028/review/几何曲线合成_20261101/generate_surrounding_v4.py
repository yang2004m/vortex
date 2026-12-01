"""CPU procedural pilot: intact S core with surrounding noncrossing auroral bands."""
from pathlib import Path
import importlib.util
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

BASE=Path(__file__).resolve().parent
SOURCE=BASE/'pilot_v2_seed26'
OUT=BASE/'surrounding_v4_seed26'
spec=importlib.util.spec_from_file_location('v2',BASE/'generate_pilot_v2.py')
v2=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
LEVELS=[('dim','主体偏暗',85),('medium','主体中等',180),('bright','主体偏亮',330)]
N=440

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def save(rel,a):
    p=OUT/rel
    Image.fromarray(np.clip(a,0,255).astype('uint8')).save(p)
    return {'path':rel,'sha256':sha(p)}

def proposal(rng):
    family=str(rng.choice(['open_arc','elliptic_arc','smooth_bend','straight_ribbon','hook']))
    t=np.linspace(-1,1,220)
    if family=='open_arc':
        q=np.c_[t,rng.uniform(.2,.9)*t*t]
    elif family in ['elliptic_arc','hook']:
        a=t*rng.uniform(.6,1.05 if family=='elliptic_arc' else 1.6)
        q=np.c_[np.cos(a),rng.uniform(.5,1.4)*np.sin(a)]
    elif family=='smooth_bend':
        q=np.c_[t,rng.uniform(.25,.8)*np.sqrt(t*t+rng.uniform(.06,.2))]
    else:
        q=np.c_[t,rng.uniform(-.1,.1)*t*t]
    q-=(q.min(0)+q.max(0))/2
    q*=rng.uniform(75,300)/max(np.ptp(q,axis=0))
    a=rng.uniform(-np.pi,np.pi)
    q=q@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).T
    q+=rng.uniform(15,425,2)
    w=rng.uniform(8,28)*(.78+.23*np.sin(np.linspace(0,np.pi,len(q))))
    return family,q,w

def render(bg,emission,fov,noise):
    return (bg+230*(-np.expm1(-np.maximum(emission,0)/230))+noise)*fov

def preview(records,answers=False):
    cell=300
    out=Image.new('RGB',(900,70+4*336),(22,25,31))
    d=ImageDraw.Draw(out)
    font=ImageFont.truetype(v2.FONT,17)
    d.text((14,12),'S形完整，极光带分布在四周；三列仅改变主体亮度' if not answers else '核对图：绿框与橙色中心线仅用于展示',font=font,fill='white')
    for row,gid in enumerate(['S_001','S_004','S_009','S_016']):
        for col,(level,label,gain) in enumerate(LEVELS):
            r=next(r for r in records if r['group_id']==gid and r['brightness_level']==level)
            im=Image.open(OUT/r['image']['path']).convert('RGB')
            if answers:
                dd=ImageDraw.Draw(im)
                dd.rectangle(tuple(r['bbox_xyxy_continuous']),outline=(65,255,126),width=2)
                dd.line([tuple(p) for p in r['centerline_xy']],fill=(255,172,60),width=2)
            y=70+row*336
            out.paste(im.resize((cell,cell),Image.Resampling.LANCZOS),(col*cell,y))
            d.text((col*cell+9,y+303),f'{gid} · {label}',font=font,fill='white')
    out.save(OUT/'previews'/('答案核对.png' if answers else '四周极光带_主体明暗变化.png'))

def main():
    assert shutil.disk_usage(BASE).free>=20*1024**3
    OUT.mkdir(exist_ok=False)
    for sub in ['images','masks','background_only','previews','source']:
        (OUT/sub).mkdir()
    src=json.loads((SOURCE/'geometry_manifest.json').read_text(encoding='utf-8'))
    originals=[r for r in src['records'] if r['curve_family']=='s_curve']
    records=[]
    scenes=[]
    checks=[]
    coco={'images':[],'annotations':[],'categories':[{'id':1,'name':'designated_s_core'}]}
    for original in originals:
        gid=original['id']
        seed=26040000+int(gid.split('_')[1])
        rng=np.random.default_rng(seed)
        p=np.array(original['centerline_xy'])
        w=np.array(original['width_profile_pixels'])
        mask=np.asarray(Image.open(SOURCE/original['target_mask']),dtype=np.float32)/255
        assert v2.continuous_bbox(mask)==original['bbox_xyxy_continuous']
        distance=distance_transform_edt(mask<.01)
        _,target=v2.luminosity(p,w,rng)
        bg,fov=v2.background(rng)
        noise=rng.normal(0,1.0,(N,N))
        emission=np.zeros((N,N),dtype=np.float32)
        union=np.zeros_like(emission)
        lines=[]
        attempts=0
        wanted=int(rng.integers(10,15))
        while len(lines)<wanted and attempts<2000:
            attempts+=1
            family,q,widths=proposal(rng)
            alpha=v2.tube_mask(q,widths)
            support=(alpha>.01)&(fov>.5)
            if support.sum()<130 or np.any(distance[support]<rng.uniform(7,17)):
                continue
            # Reject an entire proposed band, never erase its middle to make a target-shaped hole.
            body,light=v2.luminosity(q,widths,rng)
            gain=float(rng.uniform(90,330))
            emission+=light*gain
            union=np.maximum(union,body*fov)
            lines.append({'family':family,'centerline_xy':q.round(3).tolist(),
                'width_profile_pixels':widths.round(3).tolist(),'emission_gain':gain,
                'minimum_visible_core_distance_pixels':float(distance[support].min())})
        assert len(lines)==wanted
        assert not np.any((mask>=.5)&(union>=.01))
        bg_image=save(f'background_only/{gid}.png',render(bg,emission,fov,noise))
        target_mask=save(f'masks/{gid}_target.png',mask*255)
        band_mask=save(f'masks/{gid}_surrounding.png',union*255)
        assert target_mask['sha256']==sha(SOURCE/original['target_mask'])
        scenes.append({'group_id':gid,'seed':seed,'band_count':len(lines),'proposal_attempts':attempts,
            'bands':lines,'background_only':bg_image,'target_mask':target_mask,'surrounding_mask':band_mask,
            'no_designated_target_is_certified_semantic_negative':False})
        for level,label,gain in LEVELS:
            image=save(f'images/{gid}_{level}.png',render(bg,emission+target*gain,fov,noise))
            r={'id':f'{gid}_{level}','group_id':gid,'brightness_level':level,'target_emission_gain':gain,
                'image':image,'background_only':bg_image,'target_mask':target_mask,'surrounding_mask':band_mask,
                'bbox_xyxy_continuous':original['bbox_xyxy_continuous'],'centerline_xy':original['centerline_xy'],
                'width_profile_pixels':original['width_profile_pixels'],'source_geometry_seed':original['geometry_seed'],
                'target_core_overlap_pixels':0,'split':'UNASSIGNED_DESIGN_PILOT','human_visibility_review':'pending'}
            records.append(r)
            i=len(records)
            x1,y1,x2,y2=r['bbox_xyxy_continuous']
            coco['images'].append({'id':i,'file_name':image['path'],'width':N,'height':N,'group_id':gid})
            coco['annotations'].append({'id':i,'image_id':i,'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],
                'area':int((mask>=.5).sum()),'iscrowd':0,'mask_file':target_mask['path']})
            checks.append({'id':r['id'],'source_mask_sha_match':True,'target_core_overlap_pixels':0})
        print(f'{gid}: {wanted} surrounding bands; intact core; 3 brightness views',flush=True)
    manifest={'schema':'surrounding_auroral_bands_v4','geometry_count':24,'target_images':72,'background_only_images':24,
        'source_manifest_sha256':sha(SOURCE/'geometry_manifest.json'),'records':records,'scenes':scenes,
        'split_rule':'all render and target-absent views of a geometry stay in the same split',
        'label_scope':'designated mathematical S core, not physical vortex truth or exhaustive semantic S labeling',
        'coordinate_system':'continuous xyxy; upper bounds are outer edges',
        'noncrossing_scope':'surrounding core alpha>.01 never overlaps original S core alpha>=.5; diffuse glow can mix',
        'brightness_policy':'surrounding scene held fixed; target emission gain 85/180/330; band gains independently 90..330',
        'caveat':'this enforces user-requested pilot morphology, not a claim all real aurora follow this constraint'}
    write(OUT/'manifest.json',manifest)
    write(OUT/'annotations_designated_S_coco.json',coco)
    write(OUT/'checks.json',{'all_pass':True,'checks':checks})
    preview(records)
    preview(records,True)
    (OUT/'README.md').write_text('''# 四周极光带 + 完整S形主体 v4

根据用户修正：S形主体连续完整，其他形态的极光带分布在四周，不横穿主体。主体有时亮、有时暗。本试样保留v2的24种S形、原始目标掩膜与框，生成72张有主体图及24张共享背景图。

每组有10—14条普通弧、椭圆弧、平滑弯折带、近直带或钩形带。每条提出后整条检查位置，冲突则整条拒绝重采样，不擦除局部来制造断口；目标连续完整。带宽8—28像素，与主体宽度部分重叠。主体和其他带使用同一发光渲染程序。

同一场景主体发光增益分别为85、180、330，四周带的增益独立采样90—330，不能用“最亮就是主体”的规则区分。只改变主体增益，其余背景、极光带和噪声保持一致。正式输入无框、无中心线；预览答案单独保存。

完整性保证针对核心带：周围带alpha>.01与原主体alpha>=.5不交叉，最小间距随位置采样；漫散射辉光仍可自然混合。这是按用户描述约束的程序化试样，不代表对所有真实极光结构的物理断言。

精确标注指指定的程序S主体，背景带组合可能产生其他类S形态，未宣称全图语义穷尽标注。背景图不是自动认证的负例。同源所有亮度和背景变体须归入同一数据划分，当前没有划分，没有训练或模型前向。此数据合成有几何监督，不应把合成阶段称作无框弱监督；后续真实极光适配的监督方式另行界定。

需继续审查暗主体是否仍可辨认，以及主体附近留空是否形成位置捷径；当前仅用于校正样本形态与亮度分布，不声称改善了真实定位F1。v3作为历史保存，不混入本次非交叉试样。
''',encoding='utf-8')
    for file in [Path(__file__),BASE/'generate_pilot_v2.py']:
        shutil.copy2(file,OUT/'source'/file.name)
    total=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert total<256*1024**2
    write(OUT/'generation_receipt.json',{'utc':datetime.now(timezone.utc).isoformat(),'new_gpu_forward':0,
        'new_model_forward':0,'new_optimization':0,'bytes_before_receipt':total,'max_bytes':256*1024**2,
        'source_sha256':sha(Path(__file__)),'all_original_masks_preserved':True,'all_core_overlap_pixels':0,
        'source_manifest_sha256':sha(SOURCE/'geometry_manifest.json')})
    archive=BASE/'完整S形与四周极光带_v4_seed26.zip'
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,Path(OUT.name)/p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    write(BASE/'四周极光带v4_交付校验.json',{'archive':str(archive),'sha256':sha(archive),'zip_crc_pass':True,
        'bytes':archive.stat().st_size,'manifest_sha256':sha(OUT/'manifest.json')})
    print('DONE',flush=True)

if __name__=='__main__':
    main()
