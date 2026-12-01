"""Bounded CPU-only paired clutter pilot; preserves accepted v2 S geometry."""
from pathlib import Path
import importlib.util
import json
import hashlib
import shutil
import zipfile
from datetime import datetime, timezone
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

BASE = Path(__file__).resolve().parent
OUT = BASE / 'clutter_v3_seed26'
SOURCE = BASE / 'pilot_v2_seed26'
spec = importlib.util.spec_from_file_location('v2_render', BASE / 'generate_pilot_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
N = 440
TIERS = [('light', '轻度干扰', 12), ('medium', '中度干扰', 26), ('dense', '密集干扰', 44)]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def save(rel, pixels):
    p = OUT / rel
    Image.fromarray(np.clip(pixels, 0, 255).astype('uint8')).save(p)
    return {'path': rel, 'sha256': sha(p)}

def line_geometry(rng, index, target_center):
    family = ['arc', 'elliptic_arc', 'angular', 'straight', 'broken_arc', 'hook'][index % 6]
    t = np.linspace(-1, 1, 140)
    keep = np.ones(len(t), dtype=bool)
    if family in ('arc', 'broken_arc'):
        q = np.c_[t, rng.uniform(.18, .95)*t*t]
        if family == 'broken_arc':
            keep = ~((t > rng.uniform(-.5, -.1)) & (t < rng.uniform(.15, .5)))
    elif family in ('elliptic_arc', 'hook'):
        a = np.linspace(-1, 1, len(t))*rng.uniform(.7, 1.6 if family == 'hook' else 1.1)
        q = np.c_[np.cos(a), rng.uniform(.4, 1.3)*np.sin(a)]
    elif family == 'angular':
        # One corner, so a deliberately constructed distractor is not a full S.
        q = np.c_[t, rng.uniform(.15, .85)*np.abs(t-rng.uniform(-.3,.3))]
    else:
        q = np.c_[t, rng.uniform(-.2,.2)*t]
    q -= (q.max(0)+q.min(0))/2
    q *= rng.uniform(65, 255)/max(np.ptp(q,axis=0))
    angle = rng.uniform(-np.pi, np.pi)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = target_center+rng.normal(0, 83, 2) if index % 3 else rng.uniform(65,375,2)
    q = q@rot.T+center
    width = rng.uniform(2.0, 13.5)
    widths = width*(.8+.22*np.sin(np.linspace(0, np.pi, len(q))))
    alpha = v2.tube_mask(q, widths, keep)
    ridge = v2.tube_mask(q, widths*.25, keep)
    gain = float(rng.uniform(65,220))
    light = gain*(.56*gaussian_filter(alpha,.8)+.25*ridge+.25*gaussian_filter(alpha,4))
    return alpha, light, {'family':family,'centerline_xy':q.round(3).tolist(),
        'width_profile_pixels':widths.round(3).tolist(), 'keep':keep.tolist(), 'emission_gain':gain}

def render(bg, emission, fov, noise):
    # Smooth compression reduces clipping at crossings; target and clutter share this law.
    return (bg+230*(-np.expm1(-np.maximum(emission,0)/230))+noise)*fov

def preview(records, answers=False):
    chosen = ['S_001','S_004','S_009','S_016']
    cell=300
    sheet=Image.new('RGB',(3*cell,70+4*(cell+36)),(22,25,31))
    d=ImageDraw.Draw(sheet)
    font=ImageFont.truetype(v2.FONT,17)
    d.text((16,12),'杂线中的S形：同一主体，逐步增加干扰' if not answers else '答案核对：绿色框与橙色中心线仅用于展示',font=font,fill='white')
    for row,gid in enumerate(chosen):
        for col,(tier,label,count) in enumerate(TIERS):
            rec=next(r for r in records if r['group_id']==gid and r['tier']==tier)
            im=Image.open(OUT/rec['target_present_image']['path']).convert('RGB')
            if answers:
                draw=ImageDraw.Draw(im)
                box=rec['bbox_xyxy_continuous']
                draw.rectangle(tuple(box),outline=(65,255,126),width=2)
                pts=[tuple(p) for p in rec['centerline_xy']]
                draw.line(pts,fill=(255,172,60),width=2)
            im=im.resize((cell,cell),Image.Resampling.LANCZOS)
            y=70+row*(cell+36)
            sheet.paste(im,(col*cell,y))
            d.text((col*cell+10,y+cell+4),f'{gid} · {label} · {count}条',font=font,fill='white')
    rel='previews/答案核对.png' if answers else 'previews/S形藏在杂线中.png'
    sheet.save(OUT/rel)

def main():
    assert shutil.disk_usage(BASE).free >= 20*1024**3, '20 GiB free disk guard'
    OUT.mkdir(exist_ok=False)
    for sub in ['images','masks','layers','previews','source']:
        (OUT/sub).mkdir()
    originals=json.loads((SOURCE/'geometry_manifest.json').read_text(encoding='utf-8'))
    sources=[r for r in originals['records'] if r['curve_family']=='s_curve']
    records=[]
    coco={'images':[],'annotations':[],'categories':[{'id':1,'name':'designated_procedural_s_curve'}]}
    image_id=0
    checks=[]
    for r in sources:
        gid=r['id']
        seed=26030000+int(gid.split('_')[1])
        rng=np.random.default_rng(seed)
        points=np.array(r['centerline_xy'])
        widths=np.array(r['width_profile_pixels'])
        mask=np.asarray(Image.open(SOURCE/r['target_mask']),dtype=np.float32)/255
        box=v2.continuous_bbox(mask)
        assert box==r['bbox_xyxy_continuous']
        _, target_light=v2.luminosity(points,widths,rng)
        target_gain=float(rng.uniform(175,250))
        target_light*=target_gain
        bg,fov=v2.background(rng)
        noise=rng.normal(0,1.2,(N,N))
        assert np.all(fov[mask>=.5]>.99)
        target_mask=save(f'masks/{gid}_target.png',mask*255)
        target_layer=save(f'layers/{gid}_target_only.png',render(bg,target_light,fov,noise))
        clutter=np.zeros((N,N),dtype=np.float32)
        union=np.zeros_like(clutter)
        lines=[]
        for index in range(44):
            alpha,light,params=line_geometry(rng,index,points.mean(0))
            clutter+=light
            union=np.maximum(union,alpha)
            lines.append(params)
            for tier,label,count in TIERS:
                if index+1 != count:
                    continue
                present=save(f'images/{gid}_{tier}_S.png',render(bg,clutter+target_light,fov,noise))
                absent=save(f'images/{gid}_{tier}_no_designated_S.png',render(bg,clutter,fov,noise))
                clutter_mask=save(f'masks/{gid}_{tier}_clutter.png',union*fov*255)
                rec={'id':f'{gid}_{tier}','group_id':gid,'source_geometry_seed':r['geometry_seed'],
                    'render_seed':seed,'tier':tier,'line_count':count,'target_emission_gain':target_gain,
                    'target_present_image':present,'no_designated_target_image':absent,
                    'target_only_layer':target_layer,'target_mask':target_mask,'clutter_union_mask':clutter_mask,
                    'bbox_xyxy_continuous':box,'centerline_xy':r['centerline_xy'],
                    'width_profile_pixels':r['width_profile_pixels'],'distractors':list(lines),
                    'target_core_overlap_fraction':float(np.mean(union[mask>=.5]>=.5)),
                    'background_semantic_negative_certified':False,'split':'UNASSIGNED_DESIGN_PILOT',
                    'label_scope':'designated source S core layer; overlap is emission mixing, not opaque occlusion',
                    'human_visibility_review':'pending'}
                records.append(rec)
                image_id+=1
                coco['images'].append({'id':image_id,'file_name':present['path'],'width':N,'height':N,'group_id':gid,'annotation_scope':'designated S only'})
                x1,y1,x2,y2=box
                coco['annotations'].append({'id':image_id,'image_id':image_id,'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],
                    'area':int(np.sum(mask>=.5)),'iscrowd':0,'mask_file':target_mask['path']})
                checks.append({'id':rec['id'],'bbox_matches_v2':True,'mask_matches_v2':target_mask['sha256']==sha(SOURCE/r['target_mask'])})
        print(f'{gid}: 3 tiers / 6 paired inputs',flush=True)
    manifest={'schema':'paired_clutter_v3','geometry_count':len(sources),'input_image_count':len(records)*2,
        'seed':26,'source_manifest_sha256':sha(SOURCE/'geometry_manifest.json'),
        'grouping_rule':'all tiers and paired target-absent variants of a source geometry must stay in one split',
        'coordinate_rule':'continuous original xyxy; upper limits are outer pixel edges',
        'target_absent_caveat':'no designated S layer; random combinations may resemble an S, not certified semantic negatives',
        'records':records}
    write(OUT/'manifest.json',manifest)
    write(OUT/'annotations_designated_S_coco.json',coco)
    write(OUT/'checks.json',{'checks':checks,'all_pass':all(c['mask_matches_v2'] for c in checks)})
    preview(records)
    preview(records,True)
    shutil.copy2(__file__,OUT/'source'/Path(__file__).name)
    shutil.copy2(BASE/'generate_pilot_v2.py',OUT/'source/generate_pilot_v2.py')
    (OUT/'README.md').write_text('''# 杂线背景中的S形曲线试样 v3

保留v2的24个S形主体，原坐标、宽度、目标掩膜与框不变。每个主体生成轻/中/密三档（12/26/44条）干扰，以及相同背景、噪声与杂线的“移除指定S主体”配对图，共144张440×440灰度输入。

干扰包含普通弧、椭圆弧、单折角线、直线、断弧、钩形线；方向、长度、宽度和亮度变化，部分杂线可以比主体更亮。主体不附加独有的长尾。输入没有彩色框或中心线；答案在独立预览中。

images为输入，layers为主体单独显示，masks为指定S的核心区域与杂线并集，manifest保留逐条中心线和渲染参数。交叉采用发光叠加和统一压缩，不是不透明遮挡；目标框指指定主体核心，不包含辉光和背景线。所有同源变体必须归入同一数据划分，目前没有划分或训练。

随机杂线交汇可能形成额外类似S的视觉组合。因此移除主体图仅代表“无指定生成主体”，不自动当作严格分类负例；COCO也仅标指定主体，不能用于声称整图所有视觉S均标完。进一步训练前需审查这些歧义图，或补充目标并调整任务定义。

这是程序化形态数据，不是物理极光模拟，也不是经过确认的真实涡旋标签。没有复制真实图像像素；没有模型前向、GPU调用或训练。该批用于选择背景难度与检查目标可辨识性。
''',encoding='utf-8')
    total=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert total<256*1024**2
    write(OUT/'generation_receipt.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'source_manifest_sha256':manifest['source_manifest_sha256'],'geometry_count':24,'paired_inputs':144,
        'new_gpu_forward':0,'new_model_forward':0,'new_optimization':0,'bytes_before_receipt':total,
        'max_bytes':256*1024**2,'original_v2_unchanged':sha(SOURCE/'geometry_manifest.json')==manifest['source_manifest_sha256'],
        'source_sha256':sha(Path(__file__)),'clutter_family_counts_dense':dict(Counter(p['family'] for r in records if r['tier']=='dense' for p in r['distractors']))})
    archive=BASE/'S形藏在杂线中_v3_seed26.zip'
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                z.write(p,Path(OUT.name)/p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    write(BASE/'杂线v3_交付校验.json',{'archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,
        'zip_crc_pass':True,'manifest_sha256':sha(OUT/'manifest.json')})
    print(json.dumps({'output':str(OUT),'archive_bytes':archive.stat().st_size,'mask_checks_pass':True},ensure_ascii=False))

if __name__=='__main__':
    main()
