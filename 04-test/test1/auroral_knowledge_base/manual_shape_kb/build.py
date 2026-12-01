"""Classify and describe every user-selected vortex rectangle."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from shape_features import measure,geometric_type,evidence

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'vortex_samples'
TYPES={'V01':'螺旋状','V02':'紧凑卷曲状','V03':'拉长卷曲状'}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def jsonl(path,records):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf8',newline='\n') as f:
        for record in records:
            f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
    temp.replace(path)


def local(path):
    return Path(os.path.relpath(path,HERE)).as_posix()


def checked_path(base,name):
    result=(base/name).resolve()
    if not result.is_relative_to(base.resolve()):
        raise ValueError(f'标注路径越界：{base/name}')
    return result


def source_inventory():
    frames=[]
    regions=[]
    for annotation in sorted(SOURCE.glob('*/annotation.json')):
        data=annotation.read_bytes()
        record=json.loads(data.decode('utf-8-sig'))
        original=checked_path(annotation.parent,record['original_path'])
        frame=dict(filename=record['source_filename'],image_id=record['image_id'],
                   annotation=local(annotation),annotation_sha256=sha256(data).hexdigest(),
                   original=local(original),source_sha256=record['source_sha256'],
                   size=[record['width'],record['height']],
                   user_is_vortex=bool(record['regions']),region_count=len(record['regions']),
                   user_complete=record.get('complete',True))
        frames.append(frame)
        for n,region in enumerate(record['regions'],1):
            crop=checked_path(annotation.parent,region['crop_path'])
            if not crop.is_file():
                raise FileNotFoundError(crop)
            regions.append(dict(filename=frame['filename'],image_id=frame['image_id'],
                                sha256=frame['source_sha256'],annotation=frame['annotation'],
                                original=frame['original'],crop=local(crop),region_index=n,
                                source_size=frame['size'],box=region['bbox_xyxy_px'],
                                crop_sha256=sha256(crop.read_bytes()).hexdigest()))
    regions.sort(key=lambda r:(r['filename'],r['region_index']))
    for i,region in enumerate(regions,1):
        region['case_id']=f'M{i:05d}'
    return frames,regions


def measured(record):
    path=HERE/record['original']
    original_data=path.read_bytes()
    if sha256(original_data).hexdigest()!=record['sha256']:
        raise ValueError(f'原图哈希不符：{record["filename"]}')
    with Image.open(path) as original,Image.open(HERE/record['crop']) as crop:
        a,b,c,d=record['box']
        if not (0<=a<c<=original.width and 0<=b<d<=original.height):
            raise ValueError(f'框越界：{record["case_id"]}')
        expected=original.crop((a,b,c,d))
        if crop.mode!=expected.mode or crop.size!=expected.size or crop.tobytes()!=expected.tobytes():
            raise ValueError(f'裁图与人工框原像素不符：{record["case_id"]}')
        features=measure(crop)
    return dict(case_id=record['case_id'],crop_sha256=record['crop_sha256'],measurement_version=2,features=features)


def feature_cache(inventory,workers):
    path=HERE/'measurements.jsonl'
    cache={r['case_id']:r for r in rows(path)} if path.is_file() else {}
    missing=[r for r in inventory if cache.get(r['case_id'],{}).get('crop_sha256')!=r['crop_sha256']
             or cache.get(r['case_id'],{}).get('measurement_version')!=2]
    if missing:
        measured(missing[0])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n,record in enumerate(pool.map(measured,missing),1):
                cache[record['case_id']]=record
                if n%250==0 or n==len(missing):
                    print(f'量测人工裁图 {n}/{len(missing)}',flush=True)
        jsonl(path,[cache[r['case_id']] for r in inventory])
    return cache


def choose_type(features,similarity,reference_labels):
    scores={label:float(np.sort(similarity[reference_labels==label])[-4:].mean()) for label in TYPES}
    ranked=sorted(scores,key=scores.get,reverse=True)
    visual=ranked[0]
    margin=scores[ranked[0]]-scores[ranked[1]]
    geometry=geometric_type(features)
    if geometry=='V01' and visual!='V03':
        code='V01'
    elif visual=='V01' and margin>=.012 and features['turn_deg']>=190 and features['inner_contrast']>=10:
        code='V01'
    elif visual=='V03' and features['foreground_elongation']>=1.45:
        code='V03'
    elif features['foreground_elongation']>=2.4 and visual!='V01':
        code='V03'
    else:
        code='V02'
    return code,dict(geometry_type=geometry,visual_reference_type=visual,
                     reference_scores={k:round(v,4) for k,v in scores.items()},
                     reference_margin=round(margin,4),agreement=visual==geometry)


def context_box(box,size):
    a,b,c,d=box
    border=round(max(c-a,d-b)*.45)
    return [max(0,a-border),max(0,b-border),min(size[0],c+border),min(size[1],d+border)]


def wrap(text,font,width):
    lines=[]
    current=''
    for character in text:
        if character=='\n':
            lines.append(current)
            current=''
        elif current and font.getlength(current+character)>width:
            lines.append(current)
            current=character
        else:
            current+=character
    if current:
        lines.append(current)
    return lines


def annotated_card(record,folder='cards'):
    regular=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',23)
    small=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',19)
    bold=ImageFont.truetype(r'C:\Windows\Fonts\msyhbd.ttc',29)
    lines=wrap(record['evidence_zh'],regular,900)
    limits=wrap(record['limitation_zh'],small,900)
    height=max(680,476+len(lines)*34+len(limits)*28+42)
    image=Image.new('RGB',(960,height),'#111c26')
    draw=ImageDraw.Draw(image)
    verdict='形态待复核' if record['needs_review'] else '形态初分类'
    draw.text((28,18),f'{record["case_id"]}  {record["type_name"]} · {verdict}',font=bold,fill='#b5efdb')
    draw.text((28,61),f'{record["filename"]}  第 {record["region_index"]} 个人工框',font=small,fill='#c7d8e7')
    draw.text((28,90),f'原图坐标 {record["box"]}   截图 {record["features"]["width"]}×{record["features"]["height"]} 像素',font=small,fill='#aabacb')
    with Image.open(HERE/record['crop']) as f:
        crop=f.convert('RGB')
    with Image.open(HERE/record['original']) as f:
        context=f.convert('RGB').crop(record['context_box'])
    for panel,x in ((crop,28),(context,506)):
        panel.thumbnail((426,280),Image.Resampling.LANCZOS)
        factor=min(426/panel.width,280/panel.height)
        panel=panel.resize((round(panel.width*factor),round(panel.height*factor)),Image.Resampling.NEAREST)
        draw.rectangle((x-1,129,x+427,411),outline='#354b5e')
        image.paste(panel,(x+(426-panel.width)//2,130+(280-panel.height)//2))
        if x==506:
            a,b,c,d=record['box'];cx,cy,cr,cb=record['context_box']
            sx,sy=panel.width/(cr-cx),panel.height/(cb-cy)
            left=x+(426-panel.width)//2
            top=130+(280-panel.height)//2
            draw.rectangle((left+(a-cx)*sx,top+(b-cy)*sy,left+(c-cx)*sx,top+(d-cy)*sy),outline='#ffe094',width=2)
    draw.text((28,421),'人工涡旋截图',font=small,fill='#aabacb')
    draw.text((506,421),'周边图 · 黄框为人工选区',font=small,fill='#aabacb')
    y=467
    for line in lines:
        draw.text((28,y),line,font=regular,fill='#edf4fa');y+=34
    y+=14
    for line in limits:
        draw.text((28,y),line,font=small,fill='#dbb98e');y+=28
    path=HERE/folder/record['type_code']/f'{record["case_id"]}_{Path(record["filename"]).stem}_R{record["region_index"]:02d}.png'
    path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path,format='PNG',compress_level=4)
    return local(path)


def build(workers,only_measure=False):
    prior=rows(HERE/'regions.jsonl') if (HERE/'regions.jsonl').is_file() else []
    frames,inventory=source_inventory()
    if not inventory:
        raise ValueError('人工标注中没有涡旋框。')
    snapshot=HERE/'inventory.json'
    data=json.dumps(inventory,ensure_ascii=False)
    if snapshot.is_file():
        expected=json.loads(snapshot.read_text(encoding='utf8'))
        if [(r['case_id'],r['crop_sha256']) for r in expected]!=[(r['case_id'],r['crop_sha256']) for r in inventory]:
            raise ValueError('人工框发生变化，请重新生成 inventory 和视觉表示。')
    snapshot.write_text(data,encoding='utf8')
    jsonl(HERE/'frames.jsonl',frames)
    measured_records=feature_cache(inventory,workers)
    if only_measure:
        return
    fingerprint=sha256(json.dumps([(r['case_id'],r['crop_sha256']) for r in inventory]).encode()).hexdigest()
    with np.load(HERE/'embeddings.npz',allow_pickle=False) as cache:
        if str(cache['fingerprint'].item())!=fingerprint:
            raise ValueError('视觉表示与人工裁图指纹不匹配。')
        similarity=cache['vectors']@cache['reference_vectors'].T
        reference_labels=cache['reference_labels'].copy()
    records=[]
    reviews={r['case_id']:r for r in rows(HERE/'visual_review.jsonl')} if (HERE/'visual_review.jsonl').is_file() else {}
    for index,record in enumerate(inventory):
        features=measured_records[record['case_id']]['features']
        code,votes=choose_type(features,similarity[index],reference_labels)
        description,limitation,weak_winding=evidence(features,code)
        pending=(features['contrast']<25 or features['saturation']>=.45
                 or min(features['width'],features['height'])<28
                 or (not votes['agreement'] and votes['reference_margin']<.008)
                 or features['turn_deg']>360
                 or (code=='V01' and features['same_turn_fraction']<.7))
        if not votes['agreement'] and votes['reference_margin']<.008:
            limitation+='几何形状与实图参照的类别不一致，建议复核形态。'
        review=reviews.get(record['case_id'])
        if review:
            if review['crop_sha256']!=record['crop_sha256'] or review['box']!=record['box']:
                raise ValueError(f'目视抽查记录与当前裁图不符：{record["case_id"]}')
            code=review['type_code']
            description=review['evidence_zh']
            limitation=review['limitation_zh']
            pending=review['needs_review']
            weak_winding=review['winding_evidence_needs_review']
        a,b,c,d=record['box']
        row=dict(**record,type_code=code,type_name=TYPES[code],
                 user_label='auroral_vortex',classification_source='manual_roi_geometry_and_visual_reference',
                 evidence_zh=description,limitation_zh=limitation,needs_review=pending,
                 winding_evidence_needs_review=weak_winding,
                 sampled_visual_review=bool(review),
                 context_box=context_box(record['box'],record['source_size']),features=features,reference_comparison=votes)
        records.append(row)
    with ThreadPoolExecutor(max_workers=min(workers,8)) as pool:
        for n,(row,card) in enumerate(zip(records,pool.map(annotated_card,records)),1):
            row['annotated_card']=card
            if n%250==0 or n==len(records):
                print(f'生成带文字说明图 {n}/{len(records)}',flush=True)
    jsonl(HERE/'regions.jsonl',records)
    stats=dict(source_images=len(frames),user_positive_images=sum(f['user_is_vortex'] for f in frames),
               user_negative_images=sum(not f['user_is_vortex'] for f in frames),manual_regions=len(records),
               type_counts=dict(Counter(r['type_code'] for r in records)),
               type_names=TYPES,needs_review=sum(r['needs_review'] for r in records),annotated_cards=len(records),
               winding_connection_needs_review=sum(r['winding_evidence_needs_review'] for r in records),
               sampled_visual_reviews=sum(r['sampled_visual_review'] for r in records),
               source='user_manual_rectangles',model='local_Qwen3-VL-Embedding-2B_int8',
               snapshot_sha256=sha256(''.join(f['annotation_sha256'] for f in frames).encode()).hexdigest())
    (HERE/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (HERE/'data.js').write_text('window.MANUAL_SHAPES='+json.dumps(dict(records=records,stats=stats,types=TYPES),
        ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
    current_cards={r['annotated_card'] for r in records}
    card_root=(HERE/'cards').resolve()
    for old in prior:
        if old['annotated_card'] not in current_cards:
            path=(HERE/old['annotated_card']).resolve()
            if path.is_relative_to(card_root) and path.suffix=='.png':
                path.unlink(missing_ok=True)
    print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--measure-only',action='store_true')
    parser.add_argument('--legacy-three-types',action='store_true')
    args=parser.parse_args()
    if args.legacy_three_types:
        build(args.workers,args.measure_only)
    else:
        from build_morphology import build as build_morphology
        build_morphology(args.workers,args.measure_only)
