"""Bounded five-image morphology preview. No model inference or training."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,zipfile
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scene_geometry import parameters,geometry,consistency
from sheet_render import render

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    assert shutil.disk_usage(ROOT).free>20*1024**3
    out=ROOT/datetime.now().strftime('sheet_preview_%Y%m%d_%H%M%S');out.mkdir(exist_ok=False)
    for sub in ['images','masks','centerlines','params','source']:(out/sub).mkdir()
    for name in ['flow_geometry.py','scene_geometry.py','sheet_render.py','generate_scene.py']:shutil.copy2(ROOT/name,out/'source'/name)
    shutil.copy2('C:/Users/DeepLearningGroup/Desktop/涡旋.md',out/'source/用户提示词_涡旋.md')
    records=[]
    for i in range(5):
        p=parameters(26+i*10007,i);g=geometry(p,440)
        im,mask,rp,metrics=render(g,p,i,440)
        error=consistency(g,p)
        assert error<.002 and np.isfinite(g['centerline']).all()
        assert metrics['saturated_fraction']<.05
        n=f'{i+1:04d}';ip=out/'images'/f'image_{n}.png';mp=out/'masks'/f'mask_{n}.png'
        Image.fromarray(im).save(ip);Image.fromarray(mask).save(mp)
        write(out/'centerlines'/f'centerline_{n}.json',{'xy':g['centerline'].tolist(),'material_u':g['material_u'].tolist(),'scope':'whole principal emitting band; not local vortex-instance truth'})
        write(out/'params'/f'params_{n}.json',{'geometry':p,'rendering':rp,'metrics':metrics,'forward_backward_flow_max_error':error,
            'transform':{k:g[k].tolist() if isinstance(g[k],np.ndarray) else g[k] for k in ['flow_center','rotation','scale','viewport']}})
        records.append({'id':n,'profile':p['profile'],'image':str(ip.relative_to(out)),'sha256':sha(ip),'mask':str(mp.relative_to(out)),
            'mask_sha256':sha(mp),'metrics':metrics,'semantic_acceptance':'pending'})
        print(json.dumps({'finished':i+1,'metrics':metrics,'roundtrip_error':error}),flush=True)
    preview=Image.new('RGB',(1320,993),(22,25,31));draw=ImageDraw.Draw(preview)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    draw.text((12,10),'整片发光带形变 · 5张440×440灰度试样 · 尚待形态确认',font=font,fill='white')
    for i,r in enumerate(records):
        x=(i%3)*440;y=45+(i//3)*474
        with Image.open(out/r['image']) as im:preview.paste(im.convert('RGB'),(x,y))
        draw.text((x+8,y+445),r['profile'],font=font,fill='white')
    preview.save(out/'preview_grid.png')
    write(out/'manifest.json',{'version':'material_emission_sheet_v2','created_utc':datetime.now(timezone.utc).isoformat(),'records':records,
        'size':[440,440],'mode':'L','training_started':False,'model_forwards':0,'optimization_steps':0,
        'claims':'visual flow surrogate only; no physical validation or real localization F1 claim',
        'real_pixels_copied':False,'vortex_instance_annotations_available':False})
    (out/'README.md').write_text('5张440×440灰度预览，训练保持暂停。\n\n本轮将中心线发光改为整片材料发光场的反向流场采样，加入不对称宽翼和同场平流的邻近发光带。圆形视场内包含相邻带背景，主卷曲完整留在视场内；弱背景带可自然延伸至视场边缘。没有复制真实图像像素。二维流场仅是几何替代，不能宣称真实等离子体模拟或已改善真实F1。\n\n掩膜范围为主发光带，排除邻近背景带，并非局部涡旋实例的人工真值；不能直接冒充定位训练框。图像明暗分布及流场正反一致检查只用于数值检查，用户视觉验收尚未通过。旧批次保留。\n',encoding='utf-8')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,6) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():z.write(f,Path(out.name)/f.relative_to(out))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    write(ROOT/'latest_preview.json',{'output':str(out),'archive':str(archive),'sha256':sha(archive),'images':5,'training_paused':True})
    print(str(out),flush=True)
if __name__=='__main__':main()
