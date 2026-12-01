"""Independently select and describe one region in each source JPG."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import os
import re

import numpy as np
from PIL import Image
from ridge import find_candidate
from localization import locate_emission


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE = ROOT / 'image'
STAMP = re.compile(r'N(\d{8}G\d{6})\.jpg$', re.I)
TYPES = {
    'V01': '螺旋状', 'V02': '紧凑卷曲状', 'V03': '拉长卷曲状', 'N00': '非涡旋',
}
LEVELS = {
    'winding': '目视回卷证据', 'supported': '自动回卷判据通过',
    'non_vortex': '未检出内卷', 'uncertain': '待复核',
}


def load_rows(path):
    with path.open(encoding='utf-8-sig') as source:
        return [json.loads(line) for line in source if line.strip()]


def write_rows(path, rows):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    temp.replace(path)


def relative(path):
    return Path(os.path.relpath(path, HERE)).as_posix()


def old_cards():
    parent = HERE.parent
    additions = parent / 'image_vortex_additions' / 'image_cards.jsonl'
    added = {r['filename']: r for r in load_rows(additions)}
    labels = {
        'I0072': 'V02', 'I0117': 'V03', 'I0173': 'V01', 'I0208': 'V03',
        'I0418': 'V03', 'I0480': 'V02', 'I0624': 'V03', 'I0740': 'V03',
        'I0774': 'V02', 'I0848': 'V03', 'I0902': 'V02', 'I0937': 'V01',
    }
    records = {}
    for r in added.values():
        records[r['filename']] = dict(box=r['tight_xyxy_px'], trace=r['trace_xy_px'],
            center=r['apparent_core_xy_px'], crop=(additions.parent / r['files']['tight']).resolve(),
            label=labels[r['id']] if r['grade']=='strong' else 'N00',
            level='winding' if r['grade']=='strong' else 'uncertain',
            evidence=r['evidence'], limit=r['counterevidence'], origin=relative(additions), reference=r['id'])
    manual = parent / 'image_evidence.jsonl'
    old_explanations = {(r['source_filename'], tuple(r['bbox_xyxy_px'])):r for r in load_rows(manual)}
    for path in sorted((ROOT / 'vortex_samples').glob('*/annotation.json')):
        r=json.loads(path.read_text(encoding='utf-8-sig'))
        filename=r['source_filename']
        if not STAMP.search(filename) or not r['regions']:
            continue
        valid=[]
        for region in r['regions']:
            box=region['bbox_xyxy_px']
            notes=old_explanations.get((filename,tuple(box)),{})
            status=notes.get('review_status','pending')
            crop=(path.parent / region['crop_path']).resolve()
            if crop.is_file():
                valid.append((status=='winding', box, notes, crop, status))
        if not valid:
            continue
        _,box,notes,crop,status=max(valid,key=lambda item:item[0])
        obs=notes.get('observation_zh','')
        limit=notes.get('limitation_zh','')
        label,level=visual_type(status,obs,box)
        records[filename]=dict(box=box, crop=crop, label=label, level=level,
            evidence=obs, limit=limit, trace=[], center=None,
            origin=relative(manual if notes else path), reference=notes.get('review_id',r['image_id']))
    for folder in ('expansion_03','reference_pack_v1','train1_image_kb'):
        source=parent/folder/'image_cards.jsonl'
        for r in load_rows(source):
            filename=r['filename']
            if not STAMP.search(filename) or filename in records:
                continue
            files=r.get('files') or r.get('images')
            box=r.get('tight_xyxy_px') or r.get('bbox_xyxy_px')
            crop=(source.parent/files['tight']).resolve()
            if not crop.is_file():
                continue
            label,level=visual_type(r['grade'],r['evidence'],box,r.get('subtype',''))
            if r['id']=='T01':
                label='V01'
            if r['id']=='T03':
                label='V03'
            records[filename]=dict(box=box, crop=crop, label=label, level=level,
                evidence=r['evidence'], limit=r.get('counterevidence',''), trace=r.get('trace_xy_px') or [],
                center=None, origin=relative(source), reference=r['id'])
    return matched_visual_reviews(records)


def matched_visual_reviews(records):
    """Carry a reviewed inward return only to pixel-identical regions of its variants."""
    for filename,review in list(records.items()):
        if review['level']!='winding':
            continue
        stamp=STAMP.search(filename).group(1)
        source_mirror=filename.startswith('h_')
        a,b,c,d=review['box']
        with Image.open(review['crop']) as f:
            reference_pixels=np.array(f)
        if source_mirror:
            native_box=[440-c,b,440-a,d]
        else:
            native_box=review['box']
        for target in sorted(IMAGE.glob('*N'+stamp+'.jpg')):
            if target.name==filename or records.get(target.name,{}).get('level')=='winding':
                continue
            mirrored=target.name.startswith('h_')
            x,y,right,bottom=native_box
            box=[440-right,y,440-x,bottom] if mirrored else list(native_box)
            with Image.open(target) as im:
                crop=np.array(im.crop(box))
            flip=mirrored!=source_mirror
            expected=reference_pixels[:,::-1] if flip else reference_pixels
            if not np.array_equal(crop,expected):
                continue
            duplicate=dict(review,box=box,crop=review['crop'],pixel_matched=True)
            duplicate['trace']=[[439-x,y] if flip else [x,y] for x,y in review['trace']]
            if review['center']:
                x,y=review['center']
                duplicate['center']=[439-x,y] if flip else [x,y]
            if flip:
                duplicate['evidence']=review['evidence'].translate(str.maketrans('左右','右左'))
                duplicate['limit']=review['limit'].translate(str.maketrans('左右','右左'))
                duplicate['mirror_crop']=True
            records[target.name]=duplicate
    return records


def visual_type(status, evidence, box, tag=''):
    if status in {'winding','strong'}:
        a,b,c,d=box
        if 'elongated' in tag or max(c-a,d-b)/min(c-a,d-b)>=1.65:
            return 'V03','winding'
        if '同一小暗区' in evidence or '同一小' in evidence and '回卷' in evidence:
            return 'V01','winding'
        return 'V02','winding'
    if status in {'fold_like','contrast'}:
        if status=='fold_like' or any(s in evidence for s in ('折返','折叠','发夹','波峰','褶皱')):
            return 'N00','non_vortex'
        return 'N00','uncertain'
    return 'N00','uncertain'


def classify(features):
    if features is None:
        return 'N00','uncertain'
    if features['supports_inward_return']:
        if features['elongation_ratio']>=2.15:
            return 'V03','supported'
        if features['turn_deg']>=270 and features['around_inner_deg']>=260:
            return 'V01','supported'
        return 'V02','supported'
    clear_s=(features['reverse_turn_deg']>=100 and features['parent_same_turn_fraction']<.65)
    ambiguous_return=(features['turn_deg']>=145 and features['around_inner_deg']>=180 and not clear_s)
    poor=(features['saturated_fraction']>=.5 or features['ridge_response']<4
          or features['radial_fraction']>.8 or ambiguous_return)
    return 'N00','uncertain' if poor else 'non_vortex'


def class_fields(code,level):
    vortex=code!='N00'
    return dict(is_vortex=vortex,class_label='涡旋极光' if vortex else '非涡旋',
                type_code=code,type_name=TYPES[code],subtype=TYPES[code] if vortex else None,
                needs_review=level=='uncertain',evidence_level=level,
                classification_scope='single_frame_image',classification_version=2)


def where(x,y,w=440,h=440):
    horizontal=('左', '中', '右')[min(2, max(0,int(x*3/w)))]
    vertical=('上', '中', '下')[min(2, max(0,int(y*3/h)))]
    return {('中','中'):'中部',('中','上'):'上部',('中','下'):'下部',
            ('左','中'):'左侧',('右','中'):'右侧'}.get((horizontal,vertical),horizontal+vertical+'部')


def direction(dx,dy):
    if abs(dx)>2.25*abs(dy):
        return '右' if dx>0 else '左'
    if abs(dy)>2.25*abs(dx):
        return '下' if dy>0 else '上'
    return ('右' if dx>0 else '左')+('下' if dy>0 else '上')


def describe(box, trace, features, label):
    x1,y1,x2,y2=box
    loc=where((x1+x2)/2,(y1+y2)/2)
    if features is None:
        return f'框位于图像{loc}。本图未提取到连续内卷亮脊，当前记为非涡旋并标为待复核。'
    a=np.asarray(trace)
    q=max(2,len(a)//4)
    d1=direction(*(a[q]-a[0]))
    d2=direction(*(a[-1]-a[-q-1]))
    direction_text=f'走向由{d1}转为{d2}' if d1 != d2 else f'亮脊两端均指向{d1}，中间仍有弯折'
    geometry=f'图像{loc}的局部亮脊约 {features["length_px"]} 像素，{direction_text}，净转角约 {features["turn_deg"]}°。'
    gap=features['inner_gray_difference']
    dark=f'折回内侧的采样点比脊线平均低约 {gap:.0f} 级灰度。' if gap>=6 else '折回内侧的亮暗分隔较弱。'
    endings={
        'V01':'亮脊绕同一内侧暗区持续转向，末端到中心的半径缩小，符合螺旋状内卷的筛查判据。',
        'V02':'亮脊在紧凑局部发生回头，随后向同一内侧暗区收拢，符合紧凑卷曲的筛查判据。',
        'V03':'回头段与来弧沿狭长暗区重叠，末段进一步向暗区内收，符合拉长卷曲的筛查判据。',
        'N00':non_vortex_reason(features),
    }
    notes='亮脊高灰度区域较多，需留意白亮处掩盖细节。' if features['saturated_fraction']>=.35 else ''
    if features['radial_fraction']>=.75:
        notes += '局部靠视场边缘，图像形状可能受投影影响。'
    return geometry+dark+endings[label]+notes


def non_vortex_reason(features):
    if not features:
        return '亮脊连续性不足，未检出可辨认的内卷。'
    if features['reverse_turn_deg']>=100 and features['parent_same_turn_fraction']<.65:
        return '结合周边亮脊可见方向相反的连续弯折，呈 S/Z 形或重复褶皱，未通过绕同一中心内卷的判据。'
    if features['turn_deg']>=150 and features['endpoint_radius_ratio']>.68:
        return '能追到一次回头，但两端距内侧取样点的距离接近，缺少继续向内收的末段，按 U 形折返处理。'
    if features['turn_deg']>=80:
        return '可见单钩或局部转弯，连贯绕卷和进一步内收的证据不足。'
    return '亮脊主要沿主弧延伸，局部起伏未构成绕同一中心的内卷。'


def inside(box, size):
    a,b,c,d=box
    return 0<=a<c<=size[0] and 0<=b<d<=size[1]


def automatic_record(image):
    result=find_candidate(np.asarray(image))
    code,level=classify(result['features'])
    return dict(box_xyxy=result['box'], trace_xy=result['trace'], inner_sample_xy=result['center'],
                **class_fields(code,level),
                why=describe(result['box'],result['trace'],result['features'],code), limit='',
                review_source='automatic', features=result['features'])


def read_inventory():
    entries=[]
    for path in IMAGE.iterdir():
        if path.is_file() and path.suffix.lower() in {'.jpg','.jpeg'}:
            stamp=STAMP.search(path.name)
            if not stamp:
                raise ValueError(f'无法读取时刻: {path}')
            entries.append((path,stamp.group(1)))
    return sorted(entries,key=lambda e:(e[1],'_' in e[0].name,e[0].name))


def process_file(path, stamp, old):
    with Image.open(path) as file:
        image=file.convert('L')
    auto=automatic_record(image)
    row=dict(filename=path.name, timestamp_key=stamp, source=relative(path),
             file_sha256=sha256(path.read_bytes()).hexdigest(),
             width=image.width, height=image.height, analysis_basis='independent_source_pixels',
             reference=None, **auto)
    asset=None
    if old and inside(old['box'], image.size):
        with Image.open(old['crop']) as f:
            if old.get('mirror_crop'):
                f=f.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            exact=image.crop(old['box'])
            if f.mode==image.mode and f.size==exact.size and f.tobytes()==exact.tobytes():
                if not old.get('mirror_crop'):
                    asset=relative(old['crop'])
                else:
                    dst=HERE/'crops'/'reviewed'/stamp[:4]/f'{path.stem}.png'
                    asset=save_pixels(dst,f.size,f.tobytes())
        if asset:
            # A negative review of one old box cannot overrule a new inward return elsewhere.
            if old['level']=='winding' or not auto['is_vortex']:
                fields=class_fields(old['label'],old['level'])
                evidence=old['evidence'] or '沿用已有框选，内卷关系待复核。'
                verdict=('该局部有围绕同一中心的内卷，归为涡旋极光。' if fields['is_vortex'] else
                         '全图候选筛查未找到满足内卷条件的区域，归为非涡旋。')
                if fields['needs_review']:
                    verdict+='当前图像或连接关系有歧义，已加待复核标记。'
                row.update(box_xyxy=old['box'], trace_xy=old['trace'], inner_sample_xy=old['center'],
                           **fields, why=evidence+verdict, limit=old['limit'], features=None,
                           review_source=('pixel_matched_visual_review' if old.get('pixel_matched') else
                                          'existing_visual_review' if old['evidence'] else 'existing_box'),
                           reference=dict(index=old['origin'],id=old['reference']),automatic_candidate=auto)
            else:
                asset=None
    crop=image.crop(row['box_xyxy'])
    raw=crop.tobytes()
    row['crop_pixel_sha256']=sha256(raw).hexdigest()
    return row,crop.size,raw,asset


def old_generated_assets(catalog):
    if not catalog.is_file():
        return set()
    references=(entry.get('saved_crop') for row in load_rows(catalog) for entry in record_views(row))
    return {p for p in references if p and p.startswith('crops/')}


def save_pixels(dst, size, raw):
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp=dst.with_suffix('.tmp')
    Image.frombytes('L',size,raw).save(temp,format='PNG')
    temp.replace(dst)
    return relative(dst)


def record_views(row):
    return [row,row.get('automatic_candidate',{}),row.get('classification_region',{})]+row.get('inspection_regions',[])


def save_assets(results):
    assets={}
    for row,size,_,existing in results:
        if existing:
            assets.setdefault((size,row['crop_pixel_sha256']),existing)
    for row,size,raw,_ in results:
        key=(size,row['crop_pixel_sha256'])
        if key not in assets:
            dst=HERE/'crops'/row['timestamp_key'][:4]/f"{Path(row['filename']).stem}.png"
            assets[key]=save_pixels(dst,size,raw)
        row['saved_crop']=assets[key]


def attach_independent_review_crops(files):
    assets={}
    for row in files:
        for view in record_views(row):
            if view.get('saved_crop'):
                a,b,c,d=view['box_xyxy']
                assets[((c-a,d-b),view['crop_pixel_sha256'])]=view['saved_crop']
    for row in files:
        if not (auto:=row.get('automatic_candidate')):
            continue
        with Image.open(HERE/row['source']) as src:
            image=src.convert('L').crop(auto['box_xyxy'])
        raw=image.tobytes()
        digest=sha256(raw).hexdigest()
        key=(image.size,digest)
        if key not in assets:
            dst=HERE/'crops'/'independent'/row['timestamp_key'][:4]/f"{Path(row['filename']).stem}.png"
            assets[key]=save_pixels(dst,image.size,raw)
        auto['saved_crop']=assets[key]
        auto['crop_pixel_sha256']=digest


def summary_by_timestamp(files):
    groups=defaultdict(list)
    for row in files:
        groups[row['timestamp_key']].append(row['filename'])
    return [dict(id='N'+stamp,timestamp_key=stamp,versions=names,analysed_files=len(names))
            for stamp,names in groups.items()]


def apply_candidate_reviews(files):
    path=HERE/'candidate_visual_review.jsonl'
    reviews={r['filename']:r for r in load_rows(path)} if path.is_file() else {}
    for row in files:
        review=reviews.get(row['filename'])
        if not review or review['file_sha256']!=row['file_sha256']:
            continue
        views=[row.get('classification_region',row)]
        if row.get('automatic_candidate'):
            views.append(row['automatic_candidate'])
        for view in views:
            if (view['crop_pixel_sha256']!=review['crop_pixel_sha256']
                    or view['box_xyxy']!=review['box_xyxy']):
                continue
            level='uncertain' if review['needs_review'] else ('winding' if review['type_code']!='N00' else 'non_vortex')
            view.setdefault('detector_type_code',view['type_code'])
            view.update(class_fields(review['type_code'],level))
            view['why']=review['observation_zh']
            if review['needs_review']:
                view['why']+='当前按未确认内卷记为非涡旋，保留待复核标记。'
            view['review_source']='visual_candidate_review'
            view['review_scope']=review['review_scope']
            if view is row:
                row['reference']=dict(index=relative(path),id=row['filename'])


def attach_negative_localizations(files,workers=8):
    pending=[r for r in files if not r['is_vortex'] and r.get('localization_version')!=3]
    if not pending:
        return
    assets={}
    for row in files:
        for view in record_views(row):
            if view.get('saved_crop'):
                a,b,c,d=view['box_xyxy']
                assets[((c-a,d-b),view['crop_pixel_sha256'])]=view['saved_crop']
    def locate(row):
        with Image.open(HERE/row['source']) as im:
            image=im.convert('L')
        return row,image,locate_emission(np.array(image))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n,(row,image,result) in enumerate(pool.map(locate,pending),1):
            overview=dict(kind='overview',title='发光区总览',box_xyxy=result['overview'],trace_xy=[],
                          why=f"保留本图主要发光区域及周边背景，共覆盖 {result['components']} 片候选发光结构。可逐一切换下方候选，查看各处弧段的完整转向。")
            regions=[overview]+result['regions']
            for region in regions:
                crop=image.crop(region['box_xyxy'])
                raw=crop.tobytes()
                digest=sha256(raw).hexdigest()
                key=(crop.size,digest)
                if key not in assets:
                    assets[key]=save_pixels(HERE/'crops'/'localization'/digest[:2]/f'{digest}.png',crop.size,raw)
                region.update(saved_crop=assets[key],crop_pixel_sha256=digest)
            fields=('box_xyxy','trace_xy','inner_sample_xy','why','limit','features','saved_crop','crop_pixel_sha256',
                    'is_vortex','class_label','type_code','type_name','subtype','needs_review','review_source','evidence_level')
            row['classification_region']={field:row.get(field) for field in fields}
            previous=row['box_xyxy']
            additional=any(r['kind']=='bend' and overlap_box(previous,r['box_xyxy'])<.35 for r in regions)
            row.update(box_xyxy=overview['box_xyxy'],trace_xy=[],inner_sample_xy=None,features=None,
                       why=overview['why'],limit='原局部分类依据可在「原判读局部」查看。新增弯折候选尚需复核内卷关系。',
                       saved_crop=overview['saved_crop'],crop_pixel_sha256=overview['crop_pixel_sha256'],
                       inspection_regions=regions,localization_version=3,
                       localization_mask_coverage=result['coverage'],
                       localization_additional_bends=additional)
            if additional:
                row.update(needs_review=True,evidence_level='uncertain')
            if n%500==0 or n==len(pending):
                print(f'重新定位 {n}/{len(pending)}',flush=True)


def overlap_box(a,b):
    left,top=max(a[0],b[0]),max(a[1],b[1])
    right,bottom=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,right-left)*max(0,bottom-top)
    return intersection/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def write_outputs(files, previous_assets):
    attach_independent_review_crops(files)
    apply_candidate_reviews(files)
    attach_negative_localizations(files)
    groups=summary_by_timestamp(files)
    write_rows(HERE/'file_cards.jsonl',files)
    write_rows(HERE/'image_cards.jsonl',groups)
    main_paths={row['saved_crop'] for row in files}
    auto_paths={row.get('automatic_candidate',row)['saved_crop'] for row in files}
    paths={view['saved_crop'] for row in files for view in record_views(row) if view.get('saved_crop')}
    stats=dict(files=len(files), independently_analysed=len(files), observations=len(groups),
               classification_version=2,
               localization_version=3,
               relocalized_files=sum(r.get('localization_version')==3 for r in files),
               inspection_regions=sum(len(r.get('inspection_regions',[])) for r in files),
               additional_bends_for_review=sum(r.get('localization_additional_bends',False) for r in files),
               classes=dict(Counter(r['class_label'] for r in files)),
               needs_review=sum(r['needs_review'] for r in files),
               auto_classified=sum(r['review_source']=='automatic' for r in files),
               candidate_visual_reviews=sum(r['review_source']=='visual_candidate_review' for r in files),
               reused_review=sum('automatic_candidate' in row for row in files),
               main_pngs=len(main_paths), automatic_pngs=len(auto_paths),
               distinct_pngs=len(paths), catalog_pngs=sum(p.startswith('crops/') for p in paths),
               exact_pixel_reuse=len(files)-len(main_paths),
               types=dict(Counter(r['type_code'] for r in files)),
               levels=dict(Counter(r['evidence_level'] for r in files)))
    compact=dict(files=files,stats=stats,types=TYPES,levels=LEVELS)
    (HERE/'atlas_data.js').write_text('window.AURORA_KB='+json.dumps(compact,ensure_ascii=False,
        separators=(',',':'))+';\n',encoding='utf-8')
    (HERE/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    crop_root=(HERE/'crops').resolve()
    for stale in previous_assets-paths:
        target=(HERE/stale).resolve()
        if target.is_relative_to(crop_root) and target.suffix=='.png':
            target.unlink(missing_ok=True)
    print(json.dumps(stats,ensure_ascii=False),flush=True)


def build(workers):
    existing=old_cards()
    entries=read_inventory()
    previous_assets=old_generated_assets(HERE/'file_cards.jsonl')
    first,stamp=entries[0]
    results=[process_file(first,stamp,existing.get(first.name))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue=pool.map(lambda item:process_file(*item,existing.get(item[0].name)),entries[1:])
        for n,result in enumerate(queue,2):
            results.append(result)
            if n%250==0 or n==len(entries):
                print(f'{n}/{len(entries)}',flush=True)
    save_assets(results)
    write_outputs([entry[0] for entry in results],previous_assets)


def export_crop(filename, destination):
    row=next((r for r in load_rows(HERE/'file_cards.jsonl') if r['filename']==filename),None)
    if row is None:
        raise ValueError(f'未在图鉴找到：{filename}')
    if destination.exists():
        raise FileExistsError(destination)
    with Image.open(HERE/row['source']) as f:
        f.crop(row['box_xyxy']).save(destination,format='PNG')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--export',nargs=2,metavar=('源文件名','输出.png'))
    args=parser.parse_args()
    if args.export:
        export_crop(args.export[0],Path(args.export[1]))
    else:
        build(args.workers)
