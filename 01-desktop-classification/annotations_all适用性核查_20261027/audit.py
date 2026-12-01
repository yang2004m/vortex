"""Read-only local suitability audit. Does not run supplied scripts or train models."""
from pathlib import Path
import json,hashlib,csv,re,base64,collections,xml.etree.ElementTree as ET,datetime,sys
sys.stdout.reconfigure(encoding='utf-8')
SRC=Path('D:/classification/annotations_all')
OUT=Path(__file__).resolve().parent
B=Path('D:/classification/MD知识单组B1200步实验_20261026')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,rr):
    if not rr:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
data=read(SRC/'annotations.json');rr=data['images']
oldtr=read(B/'data/train.json')['records'];olddv=read(B/'data/development_labels.json')['records']
oldsha={r['sha256']:('old_train' if r in oldtr else 'old_development',r['id']) for r in oldtr+olddv}
oldname={r['filename']:('old_train' if r in oldtr else 'old_development',r['id']) for r in oldtr+olddv}
old_dates={s:{d for r in rs for d in r['dates']} for s,rs in [('old_train',oldtr),('old_development',olddv)]}
groups=collections.defaultdict(list);hashgroups=collections.defaultdict(list);dategroups=collections.defaultdict(list)
by_status=collections.Counter();methods=collections.Counter();manual=[];issues=[];embedded_pass=0;missing_raw=0;negative_visibility=0
index=[];sourcefiles=[SRC/n for n in ['annotations.json','summary.json','validation.json','manual_reviews.json','batch_annotate.py','create_manual_reviews.py','add_positive_reviews.py','分析流程与使用说明.md','使用说明.txt']]
for r in rr:
    name=re.sub(r'^(?:[chmr]_)+','',Path(r['source']).name)
    base=Path(name).stem
    date=re.search(r'N(\d{8})G',name);date=date.group(1) if date else ''
    groups[base].append(r);hashgroups[r['source_sha256']].append(r)
    if date:dategroups[date].append(r)
    by_status[r['review_status']]+=1
    for b in r['boxes']:
        methods[b.get('method','missing')]+=1
        v=b.get('xyxy',[])
        if len(v)!=4 or not(0<=v[0]<v[2]<=r['width'] and 0<=v[1]<v[3]<=r['height']):
            issues.append(dict(source=r['source'],kind='invalid_box',box=v))
    if r['manual']:manual.append(r)
    sv=Path(r['svg_file'])
    assert not sv.is_absolute() and '..' not in sv.parts
    p=SRC/sv;tree=ET.fromstring(p.read_text(encoding='utf-8'))
    im=tree.find('{http://www.w3.org/2000/svg}image')
    href=im.attrib.get('href',im.attrib.get('{http://www.w3.org/1999/xlink}href',''))
    assert href.startswith('data:image/jpeg;base64,')
    raw=base64.b64decode(href.split(',',1)[1],validate=True)
    embedded_sha=hashlib.sha256(raw).hexdigest()
    if embedded_sha==r['source_sha256']:embedded_pass+=1
    else:issues.append(dict(source=r['source'],kind='embedded_hash_mismatch'))
    missing_raw+=not (SRC.parent/r['source']).is_file()
    boxbad=sum(b.get('visible_fraction',1)<.65 for b in r['boxes'])
    negative_visibility+=boxbad
    exact=oldsha.get(r['source_sha256']);nm=oldname.get(name)
    tier='expert_full_resolution' if r['manual'] and r.get('full_resolution',False) else 'expert_thumbnail' if r['manual'] else 'inherited_not_reviewed' if r.get('inherited_visual_review',False) else 'automatic_unreviewed'
    index.append(dict(source=r['source'],image_sha256=r['source_sha256'],original_group=base,date=date,current_split=r['source'].split('/')[0],
        variant=r['variant'],input_image_label=r['input_label'],tier=tier,box_count=len(r['boxes']),verdict=r['analysis_verdict'],
        reason=r.get('reason',''),old_exact_sha_role=exact[0] if exact else '',old_filename_role=nm[0] if nm else '',
        same_date_as_old_development=date in old_dates['old_development'],same_date_as_old_train=date in old_dates['old_train'],
        embedded_original_sha_match=embedded_sha==r['source_sha256'],source_JPEG_available=(SRC.parent/r['source']).is_file(),
        source_svg=r['svg_file']))
    if len(index)%1000==0:print('Audited',len(index),flush=True)
cross=[dict(base_id=k,variants=len(v),current_splits='|'.join(sorted({r['source'].split('/')[0] for r in v})),
       class_labels='|'.join(map(str,sorted({r['input_label'] for r in v}))),sources='|'.join(r['source'] for r in v))
       for k,v in groups.items() if len({r['source'].split('/')[0] for r in v})>1]
crossdates=[d for d,v in dategroups.items() if len({r['source'].split('/')[0] for r in v})>1]
conflicts=[dict(base_id=k,labels=sorted({r['input_label'] for r in v})) for k,v in groups.items() if len({r['input_label'] for r in v})>1]
originals=[r for r in rr if r['variant']=='original']
manual_schema=collections.Counter(k for r in manual for k in r)
manual_full=[r for r in manual if r.get('full_resolution',False)]
samehashcross=[k for k,v in hashgroups.items() if len({r['source'].split('/')[0] for r in v})>1]
csvout(OUT/'逐图来源与可用层级.csv',index)
csvout(OUT/'同源跨划分组.csv',cross)
csvout(OUT/'专家复核候选清单.csv',[r for r in index if r['tier'].startswith('expert')])
# Deterministic stratified real examples. These are display checks, not new expert labels.
chosen=[];used=set()
for tier,lab in [('expert_full_resolution',1),('expert_full_resolution',0),('expert_thumbnail',1),('expert_thumbnail',0),
                 ('automatic_unreviewed',1),('inherited_not_reviewed',1)]:
    candidates=sorted([r for r in index if r['tier']==tier and r['input_image_label']==lab],key=lambda r:r['image_sha256'])
    pick=next((r for r in candidates if r['original_group'] not in used),None)
    if pick:chosen.append(pick);used.add(pick['original_group'])
sampledir=OUT/'inspection_samples';sampledir.mkdir(exist_ok=True)
for r in chosen:
    tree=ET.fromstring((SRC/r['source_svg']).read_text(encoding='utf-8'));im=tree.find('{http://www.w3.org/2000/svg}image')
    href=im.attrib.get('href',im.attrib.get('{http://www.w3.org/1999/xlink}href',''))
    target=sampledir/(r['tier']+'_'+r['original_group']+'.jpg');target.write_bytes(base64.b64decode(href.split(',',1)[1],validate=True))
    r['extracted_preview']=str(target)
dump(OUT/'inspection_samples.json',chosen)
out=dict(state='READ_ONLY_AUDIT_COMPLETE',time_local=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    original_source=str(SRC),user_confirmation='User explicitly confirmed116 reviewed images/boxes/reasons were actually reviewed by them or domain personnel in this chat',
    total_records=len(rr),original_records=len(originals),source_frame_groups=len(groups),unique_image_byte_hashes=len(hashgroups),
    input_image_classes=dict(collections.Counter(r['input_label'] for r in rr)),original_image_classes=dict(collections.Counter(r['input_label'] for r in originals)),
    expert_review_records=len(manual),expert_full_resolution=len(manual_full),expert_thumbnail=len(manual)-len(manual_full),
    expert_image_classes=dict(collections.Counter(r['input_label'] for r in manual)),
    expert_full_resolution_classes=dict(collections.Counter(r['input_label'] for r in manual_full)),
    expert_verdict_counts=dict(collections.Counter(r['analysis_verdict'] for r in manual)),
    expert_thumbnail_verdict_counts=dict(collections.Counter(r['analysis_verdict'] for r in manual if not r.get('full_resolution',False))),
    tier_counts=dict(collections.Counter(r['tier'] for r in index)),review_status_counts=dict(by_status),box_methods=dict(methods),
    boxes_total=sum(len(r['boxes']) for r in rr),expert_boxes=sum(len(r['boxes']) for r in manual),
    variant_counts=dict(collections.Counter(r['variant'] for r in rr)),
    cross_train_val_frame_groups=len(cross),cross_train_val_date_groups=len(crossdates),all_date_groups=len(dategroups),
    exact_hash_cross_split_groups=len(samehashcross),same_base_label_conflicts=conflicts,
    embedded_original_hash_pass=embedded_pass,SVG_count=len(list((SRC/'boxed_svg').glob('*.svg'))),
    raw_JPEG_paths_missing=missing_raw,boxes_visibility_proxy_below065=negative_visibility,issues=issues,
    old321_exact_original_matches={s:sum(r['variant']=='original' and r['source_sha256'] in oldsha and oldsha[r['source_sha256']][0]==s for r in rr) for s in ['old_train','old_development']},
    old321_filename_original_matches={s:sum(r['variant']=='original' and Path(r['source']).name in oldname and oldname[Path(r['source']).name][0]==s for r in rr) for s in ['old_train','old_development']},
    expert_old_exact_matches={s:sum(r['source_sha256'] in oldsha and oldsha[r['source_sha256']][0]==s for r in manual) for s in ['old_train','old_development']},
    expert_same_old_development_dates=sum(bool(re.search(r'N(\d{8})G',Path(r['source']).name)) and re.search(r'N(\d{8})G',Path(r['source']).name).group(1) in old_dates['old_development'] for r in manual),
    expert_fields_present_counts=dict(manual_schema),
    explicit_rule_id_fields=sum(any('knowledge' in k.lower() or 'rule_id' in k.lower() for k in r) for r in manual),
    explicit_evidence_position_fields=sum(any('evidence_box' in k.lower() or 'evidence_point' in k.lower() for k in r) for r in manual),
    explicit_annotator_identity_fields=sum(any(k.lower() in ['annotator','reviewer','annotator_id','reviewer_id'] for k in r) for r in manual),
    missing_expert_reasons=sum(not r.get('reason','').strip() for r in manual),
    model_updates=0,GPU_forwards=0,F1_computed=False,original_files_modified=False,provided_scripts_executed=False,
    sample_count=len(chosen),sample_selection='SHA-order within declared tiers/classes; display only',
    evidence_of_truth='File manual flags plus direct user confirmation; this audit is not a new independent expert reannotation',
    source_manifest=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sourcefiles])
dump(OUT/'核查结果.json',out)
print(json.dumps(out,ensure_ascii=False,indent=2))
