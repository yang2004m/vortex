"""Prepare an annotation pilot from training images only; no model execution."""
import collections
import hashlib
import json
import math
import pathlib
import shutil
import datetime
from PIL import Image, ImageStat

ROOT=pathlib.Path(__file__).resolve().parents[1]
SOURCE=pathlib.Path('D:/classification/知识选择性利用可行性实验_20261025/attempt1')
NS='aurora-local-evidence-wording-pilot-v1'


def digest(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def rank(value):return hashlib.sha256((NS+'|'+value).encode()).hexdigest()


def write(rel,obj):
    p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def focus_box(b,w,h):
    side=min(w,h,max(96,1.6*max(b[2]-b[0],b[3]-b[1])+32))
    x=min(max((b[0]+b[2]-side)/2,0),w-side);y=min(max((b[1]+b[3]-side)/2,0),h-side)
    return [round(x,2),round(y,2),round(x+side,2),round(y+side,2)]


def bright_region(rec):
    im=Image.open(rec['path']).convert('L');w,h=im.size;side=96;options=[]
    for y in range(0,h-side+1,16):
        for x in range(0,w-side+1,16):
            b=[x,y,x+side,y+side]
            if any((xx-w/2)**2+(yy-h/2)**2>(min(w,h)*.49)**2 for xx,yy in [(x,y),(x+side,y),(x,y+side),(x+side,y+side)]):continue
            if any(min(b[2],g[2])>max(b[0],g[0]) and min(b[3],g[3])>max(b[1],g[1]) for g in rec['boxes']):continue
            score=ImageStat.Stat(im.crop(b)).mean[0]
            options.append((score,rank(str(b)),b))
    if not options:return None
    score,_,box=max(options)
    return box,score


def main():
    for d in ['data','review','state','logs']: (ROOT/d).mkdir(parents=True,exist_ok=True)
    train=json.loads((SOURCE/'data/train_full.json').read_text(encoding='utf-8'))['records']
    dev=json.loads((SOURCE/'data/development_labels.json').read_text(encoding='utf-8'))['records']
    used=set();selected=[]
    def add(rec,category,box,detail):
        assert rec['group_id'] not in used
        used.add(rec['group_id'])
        selected.append(dict(source=rec,selection_stratum=category,focus_box=box,selection_detail=detail))
    # Eight whole-image negative dates, fourteen single-target dates, six multi-target dates,
    # and twelve bright candidates outside existing human boxes. No model result is used.
    neg=collections.defaultdict(list)
    for r in train:
        if not r['boxes']:neg[r['group_id']].append(r)
    assert len(neg)>=8
    for g in sorted(neg,key=rank)[:8]:
        rec=min(neg[g],key=lambda r:rank(r['id']));b,score=bright_region(rec)
        add(rec,'whole_image_negative_source',b,dict(mean_gray=score,negative_status=rec['status'],not_region_morphology_truth=True))
    for count,condition,stratum in [(6,lambda r:len(r['boxes'])>1,'target_from_multi_image'),(14,lambda r:len(r['boxes'])==1,'target_from_single_image')]:
        eligible=collections.defaultdict(list)
        for r in train:
            if condition(r) and r['group_id'] not in used:eligible[r['group_id']].append(r)
        assert len(eligible)>=count
        for g in sorted(eligible,key=lambda g:rank(stratum+'|'+g))[:count]:
            rec=min(eligible[g],key=lambda r:rank(r['id']));i=int(rank(rec['id']+'|target')[:8],16)%len(rec['boxes'])
            add(rec,stratum,focus_box(rec['boxes'][i],rec['width'],rec['height']),dict(human_box_index=i,prior_box_is_not_new_evidence_label=True))
    for rec in sorted([r for r in train if r['boxes'] and r['group_id'] not in used],key=lambda r:rank('bright|'+r['id'])):
        if sum(s['selection_stratum']=='bright_candidate_outside_human_boxes' for s in selected)>=12:break
        if rec['group_id'] in used:continue
        found=bright_region(rec)
        if found:
            b,score=found;add(rec,'bright_candidate_outside_human_boxes',b,dict(mean_gray=score,not_confirmed_negative=True))
    assert len(selected)==40 and len(used)==40
    for s in selected:assert digest(s['source']['path'])==s['source']['sha256']
    assert not {s['source']['sha256'] for s in selected}&{r['sha256'] for r in dev}
    assert not {d for s in selected for d in s['source']['dates']}&{d for r in dev for d in r['dates']}
    # The first twelve are a wording pilot; all remaining cases stay available, with a clear pause suggestion.
    buckets=[sorted([s for s in selected if s['selection_stratum'].startswith('target_')],key=lambda s:rank(s['source']['id'])),
             sorted([s for s in selected if s['selection_stratum']=='bright_candidate_outside_human_boxes'],key=lambda s:rank(s['source']['id'])),
             sorted([s for s in selected if s['selection_stratum']=='whole_image_negative_source'],key=lambda s:rank(s['source']['id']))]
    first=sum([b[:4] for b in buckets],[]);first=sorted(first,key=lambda s:rank('first|'+s['source']['id']))
    remaining=[s for s in selected if s not in first];remaining.sort(key=lambda s:rank('rest|'+s['source']['id']))
    ordered=first+remaining
    repeats=sorted([s for s in first if s['selection_stratum'].startswith('target_')],key=lambda s:rank('repeat|'+s['source']['id']))[:2]
    repeats += [min([s for s in first if s['selection_stratum']==category],key=lambda s:rank('repeat|'+s['source']['id'])) for category in ['bright_candidate_outside_human_boxes','whole_image_negative_source']]
    repeats.sort(key=lambda s:rank('repeat-order|'+s['source']['id']))
    cases=[]
    for i,s in enumerate(ordered+repeats):
        rec=s['source'];original_index=ordered.index(s)
        cases.append(dict(case_id=f'C{i+1:03}',index=i+1,source_id=rec['id'],filename=rec['filename'],
                          path=rec['path'],sha256=rec['sha256'],width=rec['width'],height=rec['height'],
                          group_id=rec['group_id'],dates=rec['dates'],focus_box=s['focus_box'],
                          selection_stratum=s['selection_stratum'],selection_detail=s['selection_detail'],
                          prior_human_boxes=rec['boxes'],repeat_of=f'C{original_index+1:03}' if i>=40 else None))
    schema=dict(version='wording-pilot-v1',status='PROVISIONAL_NEEDS_HUMAN_WORDING_CONFIRMATION',
      scope='Descriptions of visible single-frame appearance inside the blue region, not universal physical definitions.',
      labels={'supports':'支持','refutes':'反驳','unclear':'看不清 / 证据不足','wording_issue':'这句话不合适'},
      claims=[
        dict(id='bend',zh='蓝框内的亮带在局部出现了明显弯折或回勾。',en='Inside the marked region, a bright band shows a clear local bend or hook.',help='只看这一局部的走向变化；不要求S形、闭环或旋转。若只是普通缓弯、难分辨，可选证据不足。'),
        dict(id='trace',zh='蓝框内能看出一段连续延伸的带状轮廓。',en='Inside the marked region, a band-like contour can be visually followed over a continuous segment.',help='只说可见的轮廓，不要求整个目标完整；过曝、模糊、断开的地方不要靠想象补齐。'),
        dict(id='blob',zh='蓝框内主要是一个孤立亮团，看不出连贯的带状轮廓。',en='The marked region is dominated by an isolated bright patch without a discernible coherent band-like contour.',help='亮不亮本身不决定目标类别；这句话可能被支持，也可能被反驳。无法确定就保留不确定。')],
      evidence=dict(box='Draw an explicit visible evidence rectangle in original coordinates.',entire_focus='Explicitly choose the whole blue region as the scope of the judgment; not a positive pixel mask.'),
      not_allowed=['Infer physical rotation, vorticity, current, lifetime, or winding dynamics from a single frame.',
                   'Treat an existing target box, bright candidate, or model opinion as a new morphology label.',
                   'Treat uncertain or wording-issue labels as negative examples.'],
      no_default_answers=True,no_automatic_training=True)
    write('data/cases_private.json',dict(namespace=NS,source_role='275 previously used training images only',cases=cases))
    write('data/claim_schema.json',schema)
    pool=pathlib.Path('D:/classification/涡旋极光知识证据对齐验证_20261025/data/unseen_date_candidate_pool.json')
    raw=json.loads(pool.read_text(encoding='utf-8'))['records']
    train_sha={r['sha256'] for r in train+dev};known_dates={d for r in train+dev for d in r['dates']}
    remaining_pool=[x for x in raw if x['sha256'] not in train_sha and not set(x['dates'])&known_dates]
    write('review/independent_data_candidates.json',dict(source=str(pool),source_sha256=digest(pool),metadata_candidates=len(remaining_pool),dates=len({d for x in remaining_pool for d in x['dates']}),not_ground_truth=True,not_locked_test=True,near_duplicate_screening_pending=True,no_images_shown_or_labeled=True,no_test_set_automatically_created=True))
    write('review/preparation_receipt.json',dict(state='READY_FOR_HUMAN_WORDING_PILOT_NO_TRAINING',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          source_training_binding=digest(SOURCE/'binding.json'),source_inputs_sha256=digest(SOURCE/'data/train_full.json'),
          unique_regions=40,unique_images=40,unique_date_groups=40,repeat_tasks=4,total_tasks=44,first_wording_pilot_tasks=12,
          strata=dict(collections.Counter(s['selection_stratum'] for s in selected)),source_images_verified=True,development_46_excluded_by_SHA_and_date=True,
          annotations_created_by_agent=0,model_forwards=0,optimizer_updates=0,language_generations=0,old_sources_untouched=True))
    print(json.dumps({'state':'READY_FOR_HUMAN_WORDING_PILOT','regions':40,'repeat_tasks':4,'claims':3,'old_sources_untouched':True}))


if __name__=='__main__':main()
