"""Generate only a requested bounded preview. Default is five 440x440 PNGs, never training."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import hashlib
import shutil
import zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from flow_geometry import sample_parameters,build_geometry
from glow_render import render

ROOT=Path(__file__).resolve().parent
PROMPT=Path('C:/Users/DeepLearningGroup/Desktop/涡旋.md')
REF=ROOT.parent.parent/'Qwen轻量形态定位_一键实验_20261102/real_previews/20261102_105028'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def quality(geom,image):
    return {'continuous':geom['max_adjacent_centerline_step_pixels']<3,
        'localized_turning':2.<geom['absolute_turn_radians']<22.,
        'nonuniform_width':geom['width_coefficient_of_variation']>.12,
        'inside_frame':geom['centerline_inside_frame'] and image['core_inside_observation_window'],
        'not_large_saturation':image['saturated_fraction']<.03,
        'visible_not_all_white':image['inside_p10_p50_p90_p99'][3]>75 and image['core_area_fraction']<.30}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--count',type=int,default=5)
    ap.add_argument('--size',type=int,default=440)
    ap.add_argument('--seed',type=int,default=26)
    ap.add_argument('--output')
    args=ap.parse_args()
    assert 1<=args.count<=1000 and 128<=args.size<=880
    assert shutil.disk_usage(ROOT).free>=20*1024**3
    out=Path(args.output) if args.output else ROOT/datetime.now().strftime('preview_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    for sub in ['images','masks','centerlines','params','source']:
        (out/sub).mkdir()
    if PROMPT.exists(): shutil.copy2(PROMPT,out/'source/用户提示词_涡旋.md')
    for name in ['flow_geometry.py','glow_render.py','generate.py']:
        shutil.copy2(ROOT/name,out/'source'/name)
    reference_records=[]
    refs=json.loads((REF/'selection_manifest.json').read_text(encoding='utf-8'))['records']
    for rec in refs:
        if rec['preview_index'] in [1,6,10,14]:
            p=REF/rec['input_copy']
            with Image.open(p) as im: size=im.size
            assert size==(440,440)
            reference_records.append({'path':str(p),'sha256':sha(p),'size':size,
                'role':'morphology and emission reference; no pixels copied into generated images',
                'now_design_exposed':True})
    records=[]
    for i in range(args.count):
        seed=args.seed+i*10007
        params=sample_parameters(seed,i)
        geometry=build_geometry(params,args.size)
        image,mask,render_params,im_metrics=render(geometry,params,i,args.size)
        checks=quality(geometry['metrics'],im_metrics)
        if not all(checks.values()):
            write(out/f'rejected_{i+1:04d}.json',{'params':params,'geometry':geometry['metrics'],'image':im_metrics,'checks':checks})
            raise RuntimeError(f'numerical quality check failed for {i+1}: {checks}; no silent replay')
        name=f'{i+1:04d}'
        image_path=out/'images'/f'image_{name}.png'
        mask_path=out/'masks'/f'mask_{name}.png'
        Image.fromarray(image).save(image_path)
        Image.fromarray(mask).save(mask_path)
        centerline={'centerline_xy':geometry['centerline'].round(4).tolist(),
            'material_coordinate':geometry['material_u'].round(6).tolist(),
            'core_width_pixels':geometry['widths'].round(4).tolist(),
            'advected_filaments':[{'xy':s.round(4).tolist(),'material_coordinate':u.round(6).tolist()} for s,u in geometry['strands']],
            'mask_scope':'generated full emitting ribbon core and filaments; not a verified local auroral-vortex instance mask',
            'coordinate_system':'original pixel xy, top-left origin'}
        write(out/'centerlines'/f'centerline_{name}.json',centerline)
        write(out/'params'/f'params_{name}.json',{'geometry':params,'rendering':render_params,
            'geometry_metrics':geometry['metrics'],'image_metrics':im_metrics,'numerical_checks':checks})
        records.append({'id':name,'profile':params['profile'],'seed':seed,'image':str(image_path.relative_to(out)),
            'image_sha256':sha(image_path),'mask':str(mask_path.relative_to(out)),'mask_sha256':sha(mask_path),
            'size':[args.size,args.size],'mode':'L','geometry_metrics':geometry['metrics'],'image_metrics':im_metrics,
            'human_morphology_acceptance':'pending','physical_vortex_label':None})
        print(json.dumps({'id':name,'profile':params['profile'],'checks':checks,'geometry':geometry['metrics'],'image':im_metrics},ensure_ascii=False),flush=True)
    cell=args.size
    columns=min(3,len(records))
    rows=(len(records)+columns-1)//columns
    preview=Image.new('RGB',(columns*cell,rows*(cell+34)+45),(22,25,31))
    draw=ImageDraw.Draw(preview)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    draw.text((12,10),f'流场平流涡旋试样 · {args.size}×{args.size}原始灰度图 · 形态待核查',font=font,fill='white')
    for i,r in enumerate(records):
        x=(i%columns)*cell; y=45+(i//columns)*(cell+34)
        preview.paste(Image.open(out/r['image']).convert('RGB'),(x,y))
        draw.text((x+8,y+cell+5),r['profile'],font=font,fill='white')
    preview.save(out/'preview_grid.png')
    write(out/'manifest.json',{'schema':'flow_advected_material_ribbon_preview_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'requested_count':args.count,'records':records,'references':reference_records,
        'prompt_source_sha256':sha(PROMPT),'real_reference_size':[440,440],
        'user_latest_overrides':'five previews at real-image size; do not execute document requests for 36 or1000 images now',
        'method':'RK4 material advection in local elliptic vortices + shear + strain + smooth divergence-free perturbations; asymmetric arc-integrated core and advected filament emission',
        'new_model_forward':0,'new_optimization':0,'new_training_started':False,
        'mask_not_for_automatic_vortex_box_supervision':True,'physics_claim':'visual geometry surrogate, not validated auroral plasma/MHD simulation'})
    (out/'README.md').write_text('''# 流场涡旋：5张预览

按照用户最新要求，先输出5张，与真实图相同为440×440灰度PNG。文档中的256像素、36张和1000张本轮不执行。没有启动或继续训练，也没有调整模型或再次进行真实图推理。

中心线从一条平缓材料带出发，在非对称局部旋转涡、剪切、拉伸及光滑相关场中用RK4平流。附着在材料带上的多条细丝一起形变，带宽从材料横向拉伸得到。渲染通过沿弧长累积的非对称横向发光、局部亮节点、多条非均匀细丝和多尺度辉光组成，不是直接对规则S线做一次模糊。背景仅少量相关传感器纹理，几何不由随机噪声冒充。

images为无字原图；masks为程序发光带核心和细丝范围；centerlines为平流后中心线、材料坐标、宽度和细丝；params为可复现参数和数值检查。这里的整条带掩膜不是经核实的局部涡旋实例真值，未自动转换成定位训练框，需先核对主体边界与局部卷曲定义。

数值检查只剔除断裂、直线化、过度绕卷、过于恒宽、越界及严重饱和等明显情况，不能证明极光语义或物理真实性。5张形态都需要用户查看确认。参考真实图仅用于分析形态与明暗，没有复制其像素；本批不加星空、地面、文字、装饰边框或实心圆干扰，保留全景观测的圆形视场。

二维流场只提供几何形成机制，不代表求解了真实极光的磁流体或粒子沉降过程，也没有证明能改善真实定位F1。确认这5张后再讨论扩充数量和如何定义局部目标标注。
''',encoding='utf-8')
    archive=out.with_suffix('.zip')
    assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,Path(out.name)/p.relative_to(out))
    with zipfile.ZipFile(archive) as z: assert z.testzip() is None
    write(ROOT/'latest_preview.json',{'output':str(out),'archive':str(archive),'archive_sha256':sha(archive),
        'images':len(records),'resolution':[args.size,args.size],'training_paused':True})
    print(json.dumps({'output':str(out),'archive':str(archive),'images':len(records)},ensure_ascii=False))

if __name__=='__main__':main()
