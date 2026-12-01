"""Deterministic CPU reference-guided morphology preview; no real pixel compositing."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,html,importlib.util,json,math,shutil,time,zipfile
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
POOL=Path(json.loads((BASE/'latest_pool.json').read_text(encoding='utf-8-sig'))['output'])
OLD_STYLE=ROOT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/training_source/generator/boxed_morphology_preview.py'

# Assistant-estimated visible ridge hypotheses from the 25 TRAIN crops, in crop-relative xy.
# These are not automatic or human-approved centerline annotations. No held-out crop viewed.
TRACE_POINTS=[
 [[.02,.95],[.22,.65],[.38,.40],[.54,.16],[.46,.58],[.55,.68],[.78,.48],[.98,.17]],
 [[.04,.90],[.29,.66],[.52,.44],[.43,.58],[.43,.71],[.64,.48],[.91,.04]],
 [[.02,.72],[.25,.44],[.48,.30],[.67,.36],[.48,.58],[.49,.73],[.78,.76],[.99,.61]],
 [[.01,.69],[.21,.48],[.35,.30],[.25,.65],[.12,.75],[.29,.79],[.49,.60],[.74,.22],[.80,.16],[.68,.59],[.82,.50],[.99,.07]],
 [[.04,.94],[.20,.50],[.30,.40],[.38,.70],[.50,.65],[.65,.30],[.72,.02]],
 [[.02,.73],[.32,.24],[.54,.32],[.33,.66],[.18,.79],[.47,.80],[.98,.63]],
 [[.02,.72],[.40,.52],[.55,.20],[.57,.63],[.98,.48]],
 [[.02,.18],[.40,.30],[.55,.42],[.35,.51],[.24,.67],[.60,.76],[.99,.90]],
 [[.02,.30],[.29,.42],[.42,.74],[.55,.52],[.70,.31],[.77,.66],[.99,.52]],
 [[.04,.05],[.47,.20],[.66,.39],[.45,.51],[.39,.69],[.64,.88],[.96,.98]],
 [[.02,.22],[.48,.13],[.61,.29],[.40,.56],[.25,.79],[.63,.62],[.99,.48]],
 [[.48,.08],[.75,.36],[.87,.58],[.61,.47],[.27,.20],[.09,.28],[.17,.69],[.55,.91],[.98,.99]],
 [[.02,.55],[.48,.25],[.83,.14],[.87,.38],[.80,.70],[.58,.83],[.31,.73],[.35,.59],[.58,.54],[.70,.66],[.60,.73],[.50,.68]],
 [[.81,.07],[.66,.39],[.32,.71],[.34,.86],[.52,.82]],
 [[.02,.98],[.44,.42],[.68,.23],[.51,.60],[.31,.85],[.54,.69],[.99,.04]],
 [[.02,.12],[.51,.25],[.69,.35],[.44,.43],[.19,.41],[.49,.60],[.72,.71],[.98,.98]],
 [[.02,.98],[.34,.53],[.51,.20],[.57,.26],[.40,.60],[.53,.71],[.79,.46],[.99,.03]],
 [[.02,.98],[.36,.17],[.46,.12],[.40,.58],[.36,.73],[.50,.80],[.99,.02]],
 [[.07,.09],[.35,.34],[.45,.54],[.55,.61],[.72,.69],[.96,.96]],
 [[.02,.97],[.37,.46],[.57,.10],[.47,.62],[.48,.79],[.72,.51],[.99,.03]],
 [[.02,.36],[.54,.12],[.61,.21],[.35,.53],[.20,.66],[.55,.73],[.99,.62]],
 [[.02,.13],[.38,.35],[.55,.50],[.50,.62],[.64,.69],[.98,.76]],
 [[.02,.03],[.51,.24],[.61,.38],[.33,.49],[.38,.64],[.62,.76],[.99,.98]],
 [[.02,.95],[.21,.65],[.50,.41],[.60,.46],[.60,.61],[.82,.55],[.99,.26]],
 [[.02,.09],[.39,.25],[.55,.49],[.43,.65],[.60,.75],[.98,.85]]]
WEAK={2,3,7,14,19,24}
TERMINAL={13,14}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def curve(points,count):
    points=np.asarray(points,dtype=float)
    s=np.r_[0,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    assert np.all(np.diff(s)>0)
    t=np.linspace(0,s[-1],count)
    return CubicSpline(s,points,bc_type='natural')(t)

def make_geometry(ref,index):
    box=np.array(ref['xyxy']);points=np.asarray(TRACE_POINTS[index-1])* (box[2:]-box[:2])+box[:2]
    center=(box[:2]+box[2:])/2
    # Keep the reference layout for a readable pilot, rather than rotating all morphologies.
    local=curve(points,650)
    radius=np.max(np.linalg.norm(local-219.5,axis=1))
    if radius>202:
        delta=(219.5-center)*min(.25,(radius-202)/max(np.linalg.norm(center-219.5),1))
        points+=delta;local+=delta
    before=(points[1]-points[0]);before/=np.linalg.norm(before)
    after=(points[-1]-points[-2]);after/=np.linalg.norm(after)
    # Extension blends into the same ribbon; a spiral end tapers instead of inventing an exit.
    start=np.array([points[0]-before*150,points[0]-before*80,points[0]-before*25,points[0]])
    first=curve(start,250)[:-1]
    if index in TERMINAL:last=np.empty((0,2))
    else:last=curve(np.array([points[-1],points[-1]+after*25,points[-1]+after*80,points[-1]+after*150]),250)[1:]
    full=np.concatenate([first,local,last])
    return points,local,full,len(first),len(local)

def scene(ref,index,render_band):
    rng=np.random.default_rng(260000+index*1009)
    points,local,full,local_start,local_len=make_geometry(ref,index)
    u=np.linspace(0,1,len(full));width=float(np.clip(.07*np.sqrt((ref['xyxy'][2]-ref['xyxy'][0])*(ref['xyxy'][3]-ref['xyxy'][1])),4,11))
    widthknots=(width*rng.uniform(.75,1.3,10)).tolist()
    lightknots=rng.uniform(.7,1.3,10).tolist()
    peak=float(np.clip(130+.4*ref['statistics']['crop_p90'],140,230))
    core,broad,widths,strength=render_band(full,u,rng,width,peak,width_knots=widthknots,light_knots=lightknots)
    if index in TERMINAL:
        yy,xx=np.mgrid[:440,:440];distance,near=cKDTree(full).query(np.c_[xx.ravel(),yy.ravel()])
        taper=np.clip((len(full)-1-near)/70,0,1).reshape(440,440)
        core*=taper;broad*=taper
    texture=gaussian_filter(rng.normal(size=(440,440)),(2,5));texture/=max(texture.std(),1e-6)
    core*=np.clip(1+.08*texture,.6,1.4)
    principal=core+broad
    centered=local-local.mean(0);_,_,axes=np.linalg.svd(centered,full_matrices=False);tangent=axes[0]
    normal=np.array([-tangent[1],tangent[0]])
    curtain=np.zeros((440,440),dtype=float)
    for distance in range(3,48,3):
        delta=(normal*.8+tangent*.35)*distance
        curtain+=shift(gaussian_filter(core,1.5),(delta[1],delta[0]),order=1,mode='constant')*.026*np.exp(-distance/25)
    principal+=curtain
    yy,xx=np.mgrid[:440,:440];pixels=np.c_[xx.ravel(),yy.ravel()];rad=np.hypot(xx-219.5,yy-219.5)
    d,idx=cKDTree(local).query(pixels)
    local_widths=widths[local_start:local_start+local_len]
    mask=(d.reshape(440,440)<=local_widths[idx].reshape(440,440)*.5)&(rad<215)
    ys,xs=np.where(mask);assert len(xs)>50
    bbox=[float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)]
    protection=gaussian_filter(np.float64(d.reshape(440,440)<22),8)
    background_bands=np.zeros((440,440),dtype=float)
    center=np.mean(local,axis=0)
    for j,offset in enumerate([-145,-100,-63,65,100,145]):
        v=np.linspace(-230,230,700)
        q=center+tangent[None,:]*v[:,None]+normal[None,:]*(offset+12*np.sin(v/70+j)+6*np.sin(v/31+j))[:,None]
        c,b,_,_=render_band(q,np.linspace(0,1,len(q)),rng,float(rng.uniform(8,19)),float(rng.uniform(15,55)))
        patch=.45+.55*np.sin((xx*tangent[0]+yy*tangent[1])/rng.uniform(18,45)+j)**2
        background_bands+=(c+b)*patch*(1-.92*protection)
    # Fragmented elongated curtains add clutter without covering the local target.
    for j in range(30):
        cx,cy=rng.uniform(30,410,2);angle=np.arctan2(tangent[1],tangent[0])+rng.uniform(-.5,.5)
        along=(xx-cx)*np.cos(angle)+(yy-cy)*np.sin(angle);across=-(xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle)
        background_bands+=rng.uniform(2,12)*np.exp(-.5*((along/rng.uniform(12,40))**2+(across/rng.uniform(3,10))**2))*(1-.8*protection)
    disks=[];point_emission=np.zeros((440,440))
    for j in range(4):
        for attempt in range(200):
            cx,cy=rng.uniform(35,405,2);radius=float(rng.uniform(2.5,5.5))
            inside=np.linalg.norm(np.array([cx,cy])-219.5)<194
            far=np.min(np.linalg.norm(local-np.array([cx,cy]),axis=1))>28+radius
            if inside and far:break
        else:raise RuntimeError('Bounded bright-disk placement failed')
        rr=np.hypot(xx-cx,yy-cy)
        point_emission+=(rr<radius)*1800+250*np.exp(-.5*(rr/(radius*2))**2)
        disks.append({'cx':float(cx),'cy':float(cy),'radius':radius})
    low=gaussian_filter(rng.normal(size=(440,440)),20);low/=max(low.std(),1e-6)
    bg=np.clip(rng.uniform(6,16)+2.5*low+6*(yy/440)**2,2,37)
    fov=np.clip((219.5-rad)/1.5,0,1)
    return {'principal':principal,'neighbors':background_bands,'disks':point_emission,'background':bg,'fov':fov,'mask':mask,'bbox':bbox,
        'full':full,'local':local,'points':points,'widths':widths,'strength':strength,'disk_params':disks,'seed':260000+index*1009,
        'local_start':local_start,'local_len':local_len,'peak':peak,'nominal_width':width}

def execute():
    started=time.monotonic();assert shutil.disk_usage(BASE).free>20*1024**3
    out=BASE/datetime.now().strftime('synthesis_preview_%Y%m%d_%H%M%S_%f');out.mkdir(exist_ok=False)
    for name in ['images','masks','geometry','references','source','contact_sheets','annotated']:(out/name).mkdir()
    shutil.copy2(__file__,out/'source'/Path(__file__).name)
    manifest_path=POOL/'expanded_parent_manifest.json';allrefs=json.loads(manifest_path.read_text(encoding='utf-8'))['records']
    refs=[r for r in allrefs if r['proposed_split']=='train'];assert len(refs)==25==len(TRACE_POINTS)
    assert len({r['source_group'] for r in refs})==25
    snapshot=json.loads((POOL/'integrity_receipt.json').read_text(encoding='utf-8'))
    for p,digest in snapshot['source_binding'].items():assert sha(p)==digest
    assert sha(manifest_path)==snapshot['output_sha256']['expanded_parent_manifest.json']
    write(out/'source/parent_manifest.json',{'parent_pool_sha256':sha(manifest_path),'records':refs,'heldout_parents_read_for_rendering':False})
    text=OLD_STYLE.read_text(encoding='utf-8');node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='draw_band')
    helper='import numpy as np\nfrom scipy.ndimage import gaussian_filter,gaussian_filter1d\nfrom scipy.spatial import cKDTree\n'+ast.get_source_segment(text,node)+'\n'
    helper_path=out/'source/render_style.py';helper_path.write_text(helper,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('preview_render_style',helper_path);style=importlib.util.module_from_spec(spec);spec.loader.exec_module(style)
    source={'parent_manifest':sha(manifest_path),'old_style_file':str(OLD_STYLE),'old_style_sha256':sha(OLD_STYLE),'render_function_sha256':sha(helper_path),'script_sha256':sha(__file__)}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    records=[];cards=[];tiles=[];reference_bindings=[]
    for index,ref in enumerate(refs,1):
        if time.monotonic()-started>15*60:raise RuntimeError('15-minute CPU preview budget exceeded')
        assert sha(ref['image_path'])==ref['image_sha256'] and sha(ref['review_source'])==ref['review_sha256']
        s=scene(ref,index,style.draw_band)
        Image.fromarray(np.uint8(s['mask'])*255).save(out/'masks'/f'parent_{index:02d}.png')
        np.savez_compressed(out/'geometry'/f'parent_{index:02d}.npz',local_centerline=s['local'],full_centerline=s['full'],width=s['widths'],strength=s['strength'])
        evidence='weak_reference_trace_hypothesis' if index in WEAK else 'visually_guided_trace_hypothesis'
        write(out/'geometry'/f'parent_{index:02d}.json',{'parent_index':index,'source_id':ref['id'],'source_group':ref['source_group'],
            'reference_box':ref['xyxy'],'crop_relative_control_points':TRACE_POINTS[index-1],'control_points_original_xy':s['points'].tolist(),
            'trace_origin':'assistant visual estimate from latest human-box training reference; not human centerline truth',
            'evidence':evidence,'terminal_curl_hypothesis':index in TERMINAL,'generated_local_envelope_xyxy':s['bbox'],
            'mask_semantics':'designed local ridge support at half nominal ribbon width; not physical segmentation truth',
            'nominal_width':s['nominal_width'],'seed':s['seed'],'bright_disks':s['disk_params']})
        reference=Image.open(ref['image_path']).convert('RGB');d=ImageDraw.Draw(reference);d.rectangle(ref['xyxy'],outline='#00e5ff',width=3)
        refrel=f'references/parent_{index:02d}.png';reference.save(out/refrel)
        reference_bindings.append({'id':ref['id'],'image_sha256':ref['image_sha256'],'review_sha256':ref['review_sha256']})
        figures=[f'<figure><img loading="lazy" src="{refrel}"><figcaption>训练参考＋已有人工框（真实图，仅作对照）</figcaption></figure>']
        row_images=[]
        for variant,gain in [('dim',.55),('bright',1.25)]:
            rng=np.random.default_rng(s['seed']+(0 if variant=='dim' else 1))
            emission=s['principal']*gain+s['neighbors']+s['disks']
            emission=gaussian_filter(emission,.65)+.05*gaussian_filter(emission,5)
            pixels=s['background']+(255-s['background'])*(1-np.exp(-emission/130))
            pixels+=rng.normal(0,1.2,pixels.shape)
            pixels=np.uint8(np.clip(pixels*s['fov'],0,255));im=Image.fromarray(pixels)
            rid=f'parent_{index:02d}_{variant}';rel=f'images/{rid}.png';im.save(out/rel)
            ann=im.convert('RGB');ad=ImageDraw.Draw(ann);ad.rectangle(s['bbox'],outline='#ffbe50',width=2);annrel=f'annotated/{rid}.png';ann.save(out/annrel)
            records.append({'id':rid,'image':rel,'sha256':sha(out/rel),'width':440,'height':440,'parent_id':ref['id'],'source_group':ref['source_group'],
                'source_split':'train','brightness_variant':variant,'target_gain':gain,'reference_filename':ref['filename'],'reference_image_sha256':ref['image_sha256'],
                'boxes':[s['bbox']],'box_status':'procedural local design envelope, not human-approved synthetic ground truth',
                'mask':f'masks/parent_{index:02d}.png','geometry':f'geometry/parent_{index:02d}.npz','trace_evidence':evidence,
                'new_independent_source':False,'real_pixels_copied_into_synthetic_image':False,'training_eligible':False,'purpose':'visual pilot pending quality review'})
            figures.append(f'<figure><a href="{rel}" target="_blank"><img loading="lazy" src="{rel}"></a><figcaption>新程序合成 · {"暗" if variant=="dim" else "亮"}版本 · 440×440</figcaption><details><summary>查看局部设计框</summary><img loading="lazy" src="{annrel}"></details></figure>')
            row_images.append(im)
            tile=Image.new('RGB',(300,330),(20,28,37));tile.paste(im.resize((300,300)),(0,0));td=ImageDraw.Draw(tile)
            td.text((5,303),f'{index:02d} {"暗" if variant=="dim" else "亮"} '+('弱结构候选' if index in WEAK else '形态重建候选'),font=font,fill='white');tiles.append(tile)
        cards.append(f'<article><h2>{index:02d} · {html.escape(ref["filename"])} · {"弱结构走向仍有不确定性" if index in WEAK else "参考形态重建候选"}</h2><div class="panels">'+''.join(figures)+'</div></article>')
        print(f'CPU synthesis {index}/25 parents; {len(records)}/50 images',flush=True)
    assert len(records)==50 and len({r['parent_id'] for r in records})==25
    for page in range(math.ceil(len(tiles)/12)):
        subset=tiles[page*12:(page+1)*12];sheet=Image.new('RGB',(1200,45+math.ceil(len(subset)/4)*330),(17,24,32));d=ImageDraw.Draw(sheet)
        d.text((10,12),f'新形态合成预览 {page+1}/5页 · 相邻两张同来源暗/亮版本 · 无训练',font=font,fill='white')
        for i,tile in enumerate(subset):sheet.paste(tile,((i%4)*300,45+(i//4)*330))
        sheet.save(out/'contact_sheets'/f'preview_{page+1:02d}.png')
    write(out/'manifest.json',{'scope':'50-image deterministic CPU visual pilot from 25 training reference parents; no held-out sources rendered',
        'records':records,'source_binding':source,'reference_bindings':reference_bindings,'unique_training_parents':25,'independent_new_real_observations':0,
        'same_parent_brightness_variants_not_independent':True,'weak_reference_parent_indices':sorted(WEAK),'new_gpu_forwards':0,'new_optimization':0,
        'automatic_semantic_labeling':False,'new_synthetic_images':50,'formal_training_eligible':False})
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新形态合成50张预览</title><style>body{background:#111820;color:#edf1f5;font:17px system-ui;max-width:1450px;margin:auto;padding:22px}p{line-height:1.7}article{background:#1c2937;padding:14px;margin:24px 0}.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;height:auto}a{color:#a5d9ff}figcaption{padding:8px;line-height:1.6}h2{font-size:20px}@media(max-width:600px){.panels{grid-template-columns:1fr}}</style><h1>新形态合成：25个训练参考 × 暗/亮版本＝50张</h1><p>每行依次是真实训练参考、新合成暗图、新合成亮图。合成图均为440×440灰度图、无框原图；亮点不覆盖目标，保留周围碎带与不同形状的极光带。几何为参考人工框内结构的候选重建，没有复制真实像素。</p><p>25个参考仍属原来源组；暗/亮版本不增加独立来源数。验证/测试参考未用于本批渲染或人工调参。部分参考弱且模糊，曲线走向不能视为已确认真值。</p><p>程序保存了曲线、局部设计支持mask及连续xyxy设计框；它们不是人工验收后的真实物理标注。本批只作外观预览，未自动加入训练。新增模型前向0、优化0。</p><p><a href="manifest.json">逐图清单与来源</a> · <a href="新合成50张_原图与参数.zip">下载50张原图和参数</a></p>'+''.join(cards)+'</html>'
    (out/'全部新合成图.html').write_text(page,encoding='utf-8')
    with zipfile.ZipFile(out/'新合成50张_原图与参数.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['images','masks','geometry','source']:
            for p in (out/folder).rglob('*'):
                if p.is_file():z.write(p,str(p.relative_to(out)))
        z.write(out/'manifest.json','manifest.json')
    # No synthetic file may be identical to a real reference; recheck original SHA binding.
    assert not {r['sha256'] for r in records}&{r['image_sha256'] for r in refs}
    assert all(sha(r['image_path'])==r['image_sha256'] and sha(r['review_source'])==r['review_sha256'] for r in refs)
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file());assert size<256*1024**2
    write(out/'integrity_receipt.json',{'status':'PASS','images':50,'unique_reference_parents':25,'all_image_dimensions':[440,440],
        'train_sources_only':True,'heldout_parents_rendered':0,'real_pixels_composited':False,'new_model_forwards':0,'new_optimization':0,
        'elapsed_seconds':time.monotonic()-started,'output_bytes':size,'source_binding':source,
        'semantic_and_visual_acceptance':'pending; not an independent physical realism pass',
        'output_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
    write(BASE/'latest_synthesis_preview.json',{'output':str(out),'images':50,'parents':25,'new_optimization':0})
    print(json.dumps({'output':str(out),'images':50,'parents':25,'seconds':time.monotonic()-started},ensure_ascii=False))

if __name__=='__main__':execute()
