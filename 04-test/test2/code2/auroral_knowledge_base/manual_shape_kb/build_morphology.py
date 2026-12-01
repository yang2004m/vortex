"""Build a multi-attribute morphology catalogue from every manual rectangle."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from html import escape

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import build as common
from morphology_taxonomy import VERSION,TAXONOMY,TYPES,EXTENTS,attributes

HERE=Path(__file__).resolve().parent


def extra_measure(record):
    with Image.open(HERE/record['crop']) as image:
        gray=np.array(image.convert('L'),dtype=np.float32)
    smooth=ndi.gaussian_filter(gray,1)
    lo,hi=np.quantile(smooth,[.15,.95])
    mask=smooth>lo+(hi-lo)*.48
    distance=ndi.distance_transform_edt(mask)
    f=record['features'];h,w=gray.shape
    path=np.rint(np.asarray(f['trace_xy'])).astype(int)
    if len(path):
        path[:,0]=np.clip(path[:,0],0,w-1);path[:,1]=np.clip(path[:,1],0,h-1)
        samples=distance[path[:,1],path[:,0]]
        samples=samples[samples>0]
    else:
        samples=np.array([])
    width=float(2*np.median(samples)) if len(samples) else 0.
    cx,cy=f['inner_xy'];radius=min(w,h)*.24
    angles=np.arange(8)*np.pi/4
    values=[]
    for angle in angles:
        coords=[(cx+radius*scale*np.cos(angle),cy+radius*scale*np.sin(angle)) for scale in (.8,1,1.2)]
        points=[smooth[round(y),round(x)] for x,y in coords if 0<=round(x)<w and 0<=round(y)<h]
        values.append(float(np.median(points)) if len(points)==3 else np.nan)
    opening=None;name=None
    if np.isfinite(values).all() and max(values)-min(values)>max(15.,float(hi-lo)*.18):
        index=int(np.argmin(values))
        opening=['right','down_right','down','down_left','left','up_left','up','up_right'][index]
        name=['右侧','右下','下侧','左下','左侧','左上','上侧','右上'][index]
    return dict(ridge_width_relative=round(width/max(1,min(w,h)),3),
                ridge_width_px=round(width,1),opening_gap=opening,opening_name=name)


def observation_key(record):
    return re.search(r'N\d+G\d+',record['filename']).group()


def tag_vectors(records):
    weights={}
    for r in records:
        for t in r['shape_tags']:
            weight={'主形态':3.,'形态家族':2.,'伸展程度':1.,'亮脊宽度':.6}.get(t['group'],0.)
            if weight:weights[t['code']]=weight
    codes=sorted(weights)
    matrix=np.zeros((len(records),len(codes)),np.float32)
    for i,r in enumerate(records):
        active={t['code'] for t in r['shape_tags']}
        for j,code in enumerate(codes):
            if code in active:matrix[i,j]=np.sqrt(weights[code])
    return matrix


def neighbors(records,vectors):
    visual=np.clip(vectors@vectors.T,-1,1)
    tags=tag_vectors(records)
    intersection=tags@tags.T
    total=(tags*tags).sum(axis=1)
    jaccard=intersection/np.maximum(total[:,None]+total[None,:]-intersection,1e-6)
    scores=.85*visual+.15*jaccard
    keys=np.array([observation_key(r) for r in records])
    for i,row in enumerate(records):
        score=scores[i].copy()
        score[keys==keys[i]]=-np.inf
        ranked=np.argsort(score)[::-1]
        selected=[];seen=set()
        for j in ranked:
            if not np.isfinite(score[j]):continue
            if keys[j] in seen:continue
            seen.add(keys[j])
            selected.append(dict(case_id=records[j]['case_id'],score=round(float(score[j]),4),
                                 visual_cosine=round(float(visual[i,j]),4),tag_jaccard=round(float(jaccard[i,j]),4)))
            if len(selected)==6:break
        row['similar_cases']=selected


def winding_text(code):
    return {
      'F01':'螺旋外观的依据是外弧和内收段围绕同一局部暗隙组织。',
      'F02':'局部钩回与短返回段给出卷曲外观，完整同中心内卷连接仍需核对。',
      'F03':'弯头与两侧亮段形成回折外观，是否进一步向同一中心卷入仍需核对。',
      'F04':'反向双弯给出扭曲外观；S 形标签记录弯折形状，同中心内卷证据需另行核对。',
      'F05':'反向折点给出折返外观；Z 形标签记录弯折形状，同中心内卷证据需另行核对。',
      'F06':'多个局部弯头给出重复卷曲或波褶外观，各弯头是否有独立内卷需分别核对。',
      'F07':'邻近亮脊形成复杂弯折外观，来弧、返回段和卷心的对应连接需核对。',
      'F08':'当前主要可见团块或宽亮片，稳定的亮脊回卷连接尚难分辨。',
      'F09':'当前主要可见近直或平行亮脊，同中心回卷连接尚未清楚显现。',
      'F00':'当前像素难以支持稳定的形态判断，需要结合周边图或更清楚的图像核对。',
    }[code]


def guide(records,reviews):
    by_id={r['case_id']:r for r in records}
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>形态标签与实图参照</title>',
           '<style>body{margin:0;background:#101820;color:#edf4fa;font:16px/1.7 Microsoft YaHei,sans-serif}main{max-width:1100px;margin:auto;padding:28px}a{color:#a2e5d2}section{border:1px solid #45606a;border-radius:8px;padding:20px;margin:20px 0;background:#17242e}h2{margin:0}.examples{display:flex;flex-wrap:wrap;gap:18px}figure{margin:0;width:220px}img{width:220px;height:185px;object-fit:contain;background:#0b131b}figcaption{font-size:14px}.muted{color:#b6c7d3}</style>',
           '<main><a href="index.html#M00035">返回多标签图鉴 · M00035</a><h1>10 个主形态＋可组合属性</h1>',
           '<p>主形态描述人工框内的可见外观。紧凑/拉长、方向、亮脊宽度和图像质量分别保留为属性。S/Z、C/U 等标签不自动证明同中心内卷；涡旋位置保留你的人工标注。</p>',
           '<p class="muted">实图参照经过目视抽查，其他截图依据参照进行自动初分类。相邻形态有过渡，检索时可同时考虑候选标签和共同形态家族。</p>']
    for code,spec in TAXONOMY.items():
        examples=[by_id[r['case_id']] for r in reviews if r['type_code']==code][:3]
        count=sum(r['type_code']==code for r in records)
        parts.append(f'<section><h2>{code} · {escape(spec["name"])} · {count} 处</h2><p>{escape(spec["definition"])}</p><div class="examples">')
        for r in examples:
            parts.append(f'<figure><a href="index.html#{r["case_id"]}"><img src="{escape(r["crop"],quote=True)}" alt="{r["case_id"]}"></a><figcaption><a href="index.html#{r["case_id"]}">{r["case_id"]}</a> · {escape(r["type_name"])}</figcaption></figure>')
        parts.append('</div></section>')
    parts.append('</main></html>')
    (HERE/'taxonomy.html').write_text(''.join(parts),encoding='utf8')


def build(workers=10,only_measure=False):
    frames,inventory=common.source_inventory()
    measured=common.feature_cache(inventory,workers)
    if only_measure:return
    legacy_path=HERE/'classification_v1.jsonl'
    if not legacy_path.exists():
        shutil.copy2(HERE/'regions.jsonl',legacy_path)
        shutil.copy2(HERE/'summary.json',HERE/'summary_v1.json')
    legacy={r['case_id']:r for r in common.rows(legacy_path)}
    fingerprint=sha256(json.dumps([(r['case_id'],r['crop_sha256']) for r in inventory]).encode()).hexdigest()
    with np.load(HERE/'embeddings.npz',allow_pickle=False) as cache:
        if str(cache['fingerprint'].item())!=fingerprint:raise ValueError('输入裁图指纹不符')
        assert list(cache['ids'])==[r['case_id'] for r in inventory]
        vectors=cache['vectors'].copy()
    reviews=common.rows(HERE/'morphology_references.jsonl')
    lookup={r['case_id']:i for i,r in enumerate(inventory)}
    for ref in reviews:
        source=inventory[lookup[ref['case_id']]]
        if source['crop_sha256']!=ref['crop_sha256'] or source['box']!=ref['box']:
            raise ValueError(f'参照裁图不符：{ref["case_id"]}')
    review_by_id={r['case_id']:r for r in reviews}
    seed_indices=[lookup[r['case_id']] for r in reviews]
    similarity=vectors@vectors[seed_indices].T
    seed_labels=np.array([r['type_code'] for r in reviews])
    class_scores=np.stack([similarity[:,seed_labels==code].max(axis=1) for code in TYPES],axis=1)
    codes=list(TYPES)
    for r in inventory:r['features']=measured[r['case_id']]['features']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        extras=list(pool.map(extra_measure,inventory))
    records=[]
    for i,(source,extra) in enumerate(zip(inventory,extras)):
        f=source['features'];review=review_by_id.get(source['case_id'])
        ranked=np.argsort(class_scores[i])[::-1]
        suggested=codes[ranked[0]]
        if f['contrast']<15:suggested='F00'
        code=review['type_code'] if review else suggested
        margin=float(class_scores[i,ranked[0]]-class_scores[i,ranked[1]])
        nearest=sorted(np.flatnonzero(seed_labels==code),key=lambda k:similarity[i,k],reverse=True)
        reference=reviews[nearest[0]]
        candidates=[dict(code=codes[j],name=TYPES[codes[j]],reference_cosine=round(float(class_scores[i,j]),4)) for j in ranked[:3]]
        if review:
            candidates=sorted(candidates,key=lambda c:c['code']!=code)
        tags,attrs=attributes(f,code,extra)
        pending=(margin<.004 or float(class_scores[i,ranked[0]])<.94 or min(f['width'],f['height'])<28
                 or f['contrast']<30 or code in ('F00','F08')) and not bool(review)
        weak_winding=code!='F01' or (not review and (pending or float(class_scores[i,ranked[0]])<.98))
        observation=(review['observation_zh'] if review else
            f"形态初分类为{TYPES[code]}，与已审参照 {reference['case_id']} 的外观最接近。该类判读重点为：{TAXONOMY[code]['definition']}")
        geometry=f"亮区长短轴比约 {f['foreground_elongation']:.1f}，总体沿{f['orientation']}展开。"
        explanation='标签：'+'、'.join(t['name'] for t in tags if t['group'] in ('伸展程度','主轴方向','亮脊宽度'))+'。\n'+observation+geometry+'\n'+winding_text(code)
        limitations=[]
        if not review:limitations.append('自动实图参照初分类。')
        if pending:limitations.append('相邻类别接近或图像细节不足，建议复核主形态。')
        if f['saturation']>=.22:limitations.append('白亮区域覆盖部分细节。')
        if f['contrast']<35:limitations.append('灰度对比较弱。')
        if min(f['width'],f['height'])<30:limitations.append('原始截图较小。')
        if weak_winding:limitations.append('保留人工涡旋选区；同中心内卷证据需另行核对。')
        limitations.append('标签描述单帧外观。')
        old=legacy[source['case_id']]
        row=dict(**source,type_code=code,type_name=TYPES[code],taxonomy_version=VERSION,
                 legacy_type_code=old['type_code'],legacy_type_name=old['type_name'],
                 user_label='auroral_vortex',classification_source='reviewed_shape_references_with_visual_embedding',
                 shape_tags=tags,morphology_attributes=attrs,extra_features=extra,
                 primary_candidates=candidates,reference_case_id=reference['case_id'],
                 reference_margin=round(margin,5),reference_cosine=round(float(similarity[i,nearest[0]]),5),
                 needs_review=bool(pending),winding_evidence_needs_review=bool(weak_winding),
                 sampled_visual_review=bool(review),
                 evidence_zh=explanation,limitation_zh=''.join(limitations),
                 context_box=common.context_box(source['box'],source['source_size']),
                 retrieval_labels=[t['code'] for t in tags],observation_key=observation_key(source))
        records.append(row)
    print('Initial morphology counts: '+str(dict(Counter(r['type_code'] for r in records))),flush=True)
    print('Building similarity neighbours...',flush=True)
    neighbors(records,vectors)
    with ThreadPoolExecutor(max_workers=min(workers,8)) as pool:
        render=partial(common.annotated_card,folder='cards_v2')
        for n,(row,card) in enumerate(zip(records,pool.map(render,records)),1):
            row['annotated_card']=card
            if n%250==0 or n==len(records):print(f'Annotated morphology cards {n}/{len(records)}',flush=True)
    common.jsonl(HERE/'regions.jsonl',records)
    common.jsonl(HERE/'frames.jsonl',frames)
    common.jsonl(HERE/'retrieval_labels.jsonl',[{k:r[k] for k in (
        'case_id','filename','crop','crop_sha256','box','taxonomy_version','type_code','type_name',
        'shape_tags','retrieval_labels','morphology_attributes','primary_candidates','needs_review',
        'winding_evidence_needs_review','observation_key','similar_cases')} for r in records])
    stats=dict(taxonomy_version=VERSION,source_images=len(frames),
               user_positive_images=sum(f['user_is_vortex'] for f in frames),
               user_negative_images=sum(not f['user_is_vortex'] for f in frames),manual_regions=len(records),
               type_counts={code:sum(r['type_code']==code for r in records) for code in TYPES},type_names=TYPES,
               needs_review=sum(r['needs_review'] for r in records),annotated_cards=len(records),card_folder='cards_v2',
               winding_connection_needs_review=sum(r['winding_evidence_needs_review'] for r in records),
               sampled_visual_reviews=len(reviews),attribute_groups=8,
               unique_retrieval_labels=len({x for r in records for x in r['retrieval_labels']}),
               source='user_manual_rectangles',model='local_Qwen3-VL-Embedding-2B_int8',
               similarity_score='0.85*cosine+0.15*weighted_tag_jaccard',
               snapshot_sha256=sha256(''.join(f['annotation_sha256'] for f in frames).encode()).hexdigest())
    (HERE/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (HERE/'taxonomy.json').write_text(json.dumps(dict(version=VERSION,primary_shapes=TAXONOMY,
        extent_bins=EXTENTS,attribute_groups=['主形态','形态家族','伸展程度','主轴方向','弯折方式','亮脊宽度','灰度对比','白亮覆盖','开口方向估计']),
        ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (HERE/'data.js').write_text('window.MANUAL_SHAPES='+json.dumps(dict(records=records,stats=stats,types=TYPES,taxonomy=TAXONOMY),
        ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
    guide(records,reviews)
    current_cards={r['annotated_card'] for r in records}
    card_root=(HERE/'cards_v2').resolve()
    for card in card_root.rglob('*.png'):
        if card.resolve().is_relative_to(card_root) and common.local(card) not in current_cards:
            card.unlink()
    print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    build(args.workers)
