"""Deterministic CPU data augmentation: bright filled disks around intact S cores."""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import shutil
import zipfile
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont

BASE=Path(__file__).resolve().parent
SOURCE=BASE/'surrounding_v4_seed26'
OUT=BASE/'surrounding_disks_v5_seed26'
FONT='C:/Windows/Fonts/msyh.ttc'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def save(rel,a):
    p=OUT/rel
    Image.fromarray(np.clip(a,0,255).astype('uint8')).save(p)
    return {'path':rel,'sha256':sha(p)}

def checked_source(entry):
    p=SOURCE/entry['path']
    assert sha(p)==entry['sha256']
    return np.array(Image.open(p))

def sheet(records,answers=False):
    out=Image.new('RGB',(900,1414),(22,25,31))
    d=ImageDraw.Draw(out)
    font=ImageFont.truetype(FONT,17)
    d.text((14,12),'加入明亮实心圆斑：S形主体由暗到亮，四周背景保持一致',font=font,fill='white')
    for row,gid in enumerate(['S_001','S_004','S_009','S_016']):
        for col,(level,label) in enumerate([('dim','主体偏暗'),('medium','主体中等'),('bright','主体偏亮')]):
            r=next(r for r in records if r['group_id']==gid and r['brightness_level']==level)
            im=Image.open(OUT/r['image']['path']).convert('RGB')
            if answers:
                dd=ImageDraw.Draw(im)
                dd.rectangle(tuple(r['bbox_xyxy_continuous']),outline=(65,255,126),width=2)
                dd.line([tuple(p) for p in r['centerline_xy']],fill=(255,172,60),width=2)
            y=70+row*336
            out.paste(im.resize((300,300),Image.Resampling.LANCZOS),(300*col,y))
            d.text((300*col+9,y+303),f'{gid} · {label}',font=font,fill='white')
    out.save(OUT/'previews'/('答案核对.png' if answers else '明亮实心圆斑_主体明暗变化.png'))

def main():
    assert shutil.disk_usage(BASE).free>=20*1024**3
    OUT.mkdir(exist_ok=False)
    for sub in ['images','background_only','masks','previews','source']:
        (OUT/sub).mkdir()
    m=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
    yy,xx=np.mgrid[:440,:440]
    checks=[]
    total_circles=0
    for scene in m['scenes']:
        gid=scene['group_id']
        rng=np.random.default_rng(26050000+int(gid.split('_')[1]))
        target=checked_source(scene['target_mask'])>=128
        ty,tx=np.where(target)
        circles=[]
        support=np.zeros((440,440),dtype=bool)
        overlays=[]
        count=int(rng.integers(3,7))
        for _ in range(count):
            for attempt in range(1000):
                radius=float(rng.uniform(9,26))
                cx,cy=rng.uniform(35,405,2)
                if np.hypot(cx-219.5,cy-219.5)+radius+10>217:
                    continue
                if np.min(np.hypot(tx-cx,ty-cy))<radius+15:
                    continue
                if any(np.hypot(cx-c['cx'],cy-c['cy'])<radius+c['radius']+5 for c in circles):
                    continue
                break
            else:
                raise RuntimeError('bounded disk placement exhausted')
            disk=(np.hypot(xx-cx,yy-cy)<=radius).astype('float32')
            alpha=.92*gaussian_filter(disk,.7,truncate=3)+.08*gaussian_filter(disk,3,truncate=3)
            assert not np.any(alpha[target]>0)
            brightness=float(rng.uniform(220,253))
            overlays.append((alpha,brightness))
            support|=disk>.5
            circles.append({'cx':cx,'cy':cy,'radius':radius,'core_brightness':brightness,
                'shape':'filled disk, soft edge with weak halo','semantic_target':False})
        def augment(a):
            result=a.astype('float32')
            for alpha,brightness in overlays:
                # Bright distractor disk, identical in all target-brightness views.
                result=result*(1-alpha)+brightness*alpha
            result=np.clip(result,0,255).astype('uint8')
            assert np.array_equal(result[target],a[target])
            return result
        original_bg=scene['background_only'].copy()
        scene['background_only']=save(original_bg['path'],augment(checked_source(original_bg)))
        scene['source_background_only']=original_bg
        scene['bright_disks']=circles
        scene['disk_mask']=save(f'masks/{gid}_disks.png',support.astype('uint8')*255)
        for key in ['target_mask','surrounding_mask']:
            entry=scene[key]
            checked_source(entry)
            shutil.copy2(SOURCE/entry['path'],OUT/entry['path'])
        for r in m['records']:
            if r['group_id']!=gid:
                continue
            original_image=r['image'].copy()
            r['source_image']=original_image
            r['image']=save(original_image['path'],augment(checked_source(original_image)))
            r['background_only']=scene['background_only']
            r['disk_mask']=scene['disk_mask']
            r['disk_count']=count
            checks.append({'id':r['id'],'S_core_pixels_unchanged':True,'disk_overlap_with_S_core_pixels':0})
        total_circles+=count
        print(f'{gid}: {count} bright filled disks; S core unchanged',flush=True)
    m['schema']='surrounding_bands_and_bright_disks_v5'
    m['parent_manifest_sha256']=sha(SOURCE/'manifest.json')
    m['disk_total_across_24_unique_scenes']=total_circles
    m['augmentation_scope']='3..6 bright synthetic filled disks per scene; target core pixels unchanged; not physical auroral claims'
    write(OUT/'manifest.json',m)
    write(OUT/'checks.json',{'all_pass':True,'checks':checks})
    shutil.copy2(SOURCE/'annotations_designated_S_coco.json',OUT/'annotations_designated_S_coco.json')
    sheet(m['records'])
    sheet(m['records'],True)
    shutil.copy2(__file__,OUT/'source'/Path(__file__).name)
    (OUT/'README.md').write_text('''# 明亮实心圆斑试样 v5

在v4的四周极光带场景中，每组增加3—6个明亮实心圆斑，半径9—26像素，核心灰度220—253，边缘轻微软化并带少量辉光。圆斑位置、大小和亮度在同组暗/中/亮S主体三张图中相同。24组共72张含S主体图、24张去掉指定主体的配对背景图。

圆斑不穿过或遮住S核心，逐图核验核心像素与v4完全一致；其他极光带、主体框与掩膜保持原状。圆斑掩膜和参数另存，它们是人工加入的干扰，不是涡旋目标，也不据此宣称真实极光一定含有这些形态。实际输入无框，核对框仅在独立预览。

指定主体标注不保证穷尽背景组合中所有视觉S，背景配对图不是已认证的负例。同源变体须保持同一划分，当前未划分、未训练、无模型前向。可复现增广脚本需要相邻的原v4数据，来源SHA保存在manifest中；旧版本保留不覆盖。
''',encoding='utf-8')
    write(OUT/'generation_receipt.json',{'utc':datetime.now(timezone.utc).isoformat(),'new_gpu_forward':0,
        'new_model_forward':0,'new_optimization':0,'all_72_S_core_pixel_checks_pass':True,
        'parent_manifest_sha256':sha(SOURCE/'manifest.json'),'source_sha256':sha(Path(__file__)),
        'unique_scenes':24,'target_images':72,'background_images':24,'disk_instances':total_circles})
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<256*1024**2
    archive=BASE/'四周极光带与明亮实心圆_v5_seed26.zip'
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,Path(OUT.name)/p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    write(BASE/'实心圆v5_交付校验.json',{'archive':str(archive),'sha256':sha(archive),
        'zip_crc_pass':True,'bytes':archive.stat().st_size,'manifest_sha256':sha(OUT/'manifest.json')})
    print('DONE')

if __name__=='__main__':
    main()
