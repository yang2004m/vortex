from pathlib import Path
import hashlib, json, shutil, html, math
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
P = ROOT / 'PPCAM论文其他实验复现_20261028'
OUT = ROOT / '真实图片与人工框_150张_20261111'
SOURCES = [
    ('original100', P/'Qwen视觉解冻加速_20261105/review/100张人工确认框_F1评估_20261106_082553_355922/annotation_snapshot', 100),
    ('new50', P/'新正类50图全模型审查_20261106_0936/review/state/current', 50),
]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if OUT.exists():
        raise RuntimeError('Output exists; refusing overwrite')
    records = []
    lookup = {}
    for folder in [ROOT/'000/1', ROOT/'000/11', ROOT/'1', P/'review/354图_105模型综合评估_20261106/run_20261106_153704_008732/data/images']:
        if folder.exists():
            for path in folder.rglob('*'):
                if path.is_file() and path.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
                    lookup.setdefault(sha(path), path)
    for batch, folder, expected in SOURCES:
        files = sorted(folder.glob('*.json'))
        assert len(files) == expected, (batch, len(files))
        for annotation in files:
            r = json.loads(annotation.read_text(encoding='utf-8'))
            assert r.get('human_confirmed') is True and r['status']=='accepted' and r['label']==1, annotation
            source = Path(r['original_image_path'])
            if not source.is_file() or sha(source) != r['image_sha256']:
                source = lookup.get(r['image_sha256'])
            assert source is not None and source.is_file(), ('Missing SHA-matched image', annotation)
            with Image.open(source) as im:
                w,h = im.size
            assert (w,h)==(r['width'],r['height'])
            x1,y1,x2,y2 = r['box']
            assert all(math.isfinite(v) for v in r['box']) and 0<=x1<x2<=w and 0<=y1<y2<=h
            records.append((batch,annotation,r,source))
    for folder in ['images','boxed','annotations_original']:
        (OUT/folder).mkdir(parents=True, exist_ok=False)
    normalized=[]
    for batch,annotation,r,source in records:
        key = batch+'_'+r['image_key']
        name = key+source.suffix.lower()
        dest = OUT/'images'/name
        shutil.copy2(source,dest)
        assert sha(dest)==r['image_sha256']
        raw_dest=OUT/'annotations_original'/(key+'.json')
        shutil.copy2(annotation,raw_dest)
        assert sha(raw_dest)==sha(annotation)
        with Image.open(dest) as im:
            im=im.convert('RGB'); draw=ImageDraw.Draw(im)
            draw.rectangle(tuple(r['box']),outline=(255,45,45),width=2)
            im.save(OUT/'boxed'/(key+'.png'))
        normalized.append(dict(image_id=key,batch=batch,image='images/'+name,boxed='boxed/'+key+'.png',
            original_annotation='annotations_original/'+key+'.json',image_sha256=r['image_sha256'],
            annotation_sha256=sha(annotation),width=r['width'],height=r['height'],label=r['label'],
            box_xyxy=r['box'],human_confirmed=True,source_image_used=str(source),
            recorded_original_path=r['original_image_path'],source_annotation=str(annotation),
            morphology_label=None,annotation_complete=None,
            provenance=r.get('annotation_provenance'),reviewed_china=r.get('reviewed_china')))
    (OUT/'annotations.json').write_text(json.dumps(dict(coordinate_convention='continuous original-image xyxy',
        note='Human-confirmed model-assisted boxes; morphology and exhaustive annotation completeness not inferred.',
        images=normalized),ensure_ascii=False,indent=2),encoding='utf-8')
    cards=''.join('<article><h3>'+html.escape(r['image_id'])+'</h3><a href="'+r['image']+'"><img loading="lazy" src="'+r['boxed']+'"></a><p>'+html.escape(str(r['box_xyxy']))+'</p></article>' for r in normalized)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>150张真实图与人工确认框</title><style>body{font-family:Arial;margin:24px;background:#f5f6f8}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}article{background:white;padding:12px}img{width:100%}p{font-size:12px;overflow-wrap:anywhere}</style><h1>150张真实图与人工确认框</h1><p>100张原正类＋50张新增正类。红框为已保存的人工确认框；点击查看原图。尚未逐张确认S形类别及是否标全。</p><main>'+cards+'</main>',encoding='utf-8')
    (OUT/'说明.md').write_text('# 真实图片与人工框\n\n共150条人工确认记录，原100张与新增50张分批保留。\n\n- images：原始图片，逐文件SHA核对，未修改。\n- boxed：按人工确认坐标绘制的红框PNG预览。\n- annotations_original：原人工记录逐字节副本。\n- annotations.json：统一清单、原图坐标xyxy、来源和SHA。\n- index.html：全部带框预览，点击可看原图。\n\n保留原记录；未重新推理、未训练、未改变标注。模型辅助选框来源保留。人工确认目标框不自动表示S形，也不自动表示整图目标均已标全。缺失旧路径时仅使用SHA完全相同的图片副本。\n',encoding='utf-8')
    receipt=dict(status='PASS',images=len(normalized),original100=100,new50=50,
        unique_image_sha=len({r['image_sha256'] for r in normalized}),image_copy_sha='PASS',annotation_copy_sha='PASS',
        box_bounds='PASS',model_forwards=0,optimizer_updates=0,
        files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    (OUT/'copy_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'},ensure_ascii=False))
    print(str(OUT))

if __name__=='__main__':main()
