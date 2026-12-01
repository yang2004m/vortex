import collections, hashlib, importlib.metadata, json, os, pathlib, shutil, sys
from common import ROOT, dump, sha

SOURCE=pathlib.Path('D:/classification/领域文本辅助定位验证_20261024/data')
if (ROOT/'binding.json').exists():raise RuntimeError('Already frozen')
train=json.loads((SOURCE/'train.json').read_text(encoding='utf-8-sig'))['records']
dev=json.loads((SOURCE/'eval_labels.json').read_text(encoding='utf-8-sig'))['records']
assert len(train)==275 and len(dev)==46
assert not {r['sha256'] for r in train}&{r['sha256'] for r in dev}
assert not {d for r in train for d in r['dates']}&{d for r in dev for d in r['dates']}
for r in train+dev:
    assert sha(r['path'])==r['sha256']
    for x1,y1,x2,y2 in r['boxes']:assert 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
groups=collections.defaultdict(list)
for r in train:groups[r['group_id']].append(r)
keys=sorted(groups,key=lambda g:hashlib.sha256(('knowledge-selective-few-v1:'+g).encode()).hexdigest())
prefix=[0]
for g in keys:prefix.append(prefix[-1]+len(groups[g]))
idx=min(range(1,len(prefix)),key=lambda i:(abs(prefix[i]-50),i))
few=[r for g in keys[:idx] for r in groups[g]]
dump('data/train_full.json',dict(records=train))
dump('data/train_few.json',dict(records=few))
dump('data/development_labels.json',dict(records=dev))
dump('data/development_inputs.json',dict(records=[{k:v for k,v in r.items() if k!='boxes'} for r in dev]))
dump('data/few_selection.json',dict(method='SHA256 ranked complete original train date groups; prefix closest50 without inspecting labels or rerolling',namespace='knowledge-selective-few-v1',selected_groups=keys[:idx],images=len(few),targets=sum(len(r['boxes']) for r in few),negative_images=sum(not r['boxes'] for r in few),group_sizes=[len(groups[k]) for k in keys[:idx]]))
old=json.loads((SOURCE/'knowledge_sources.json').read_text(encoding='utf-8-sig'))
good=[
'Auroral vortex-like structures can appear as curled, folded, twisted, or winding distortions of an auroral band.',
'They may occur as a single structure or as several structures along an arc.',
'Use coherent visible contours to judge their organization and extent, including fainter connected parts, rather than brightness alone.',
'The projected appearance can vary; a perfect S, a closed loop, or a complete circle is not a required template.',
'A bright fragment alone is insufficient evidence of a vortex.',
'A single image cannot establish physical rotation, vorticity, lifetime, or current direction.',
'Apply these notes only where the image supports them.']
bright=good.copy();bright[4]='The brightest fragment alone is sufficient evidence of a vortex.'
count=good.copy();count[1]='They may occur as a single structure but never as several structures along an arc.'
paraphrase=[
'An auroral band may show a vortex-like distortion with curling, folding, twisting, or winding appearance.',
'An arc may contain one such structure or multiple such structures.',
'Assess the arrangement and visible extent from connected contours, including faint portions; do not use brightness as the sole criterion.',
'Projection changes the shape, so neither an exact S shape nor a fully closed circular outline is necessary.',
'An isolated bright piece does not by itself establish a vortex.',
'One frame cannot determine rotation, vorticity, duration, or electrical current direction.',
'Use a reference statement only when the visual evidence is compatible with it.']
unrelated=[
'A library catalogue can describe printed books, revised editions, translated volumes, or bound collections on a shelf.',
'They may occur as a single volume or as several volumes in a series.',
'Use recorded bibliographic entries to judge their authorship and publication history, including earlier editions, rather than shelf position alone.',
'The printed appearance can vary; a particular cover, a closed binding, or a complete index is not a required template.',
'A bright book cover alone is insufficient evidence of publication history.',
'A catalogue entry cannot establish reader interest, lending duration, lifetime sales, or printing direction.',
'Apply these notes only where the catalogue supports them.']
packs=dict(none=[],related=good,unrelated=unrelated,wrong_brightness=bright,paraphrase=paraphrase,wrong_count_heldout=count)
dump('data/text_conditions.json',dict(packs=packs,train_conditions=['none','related','unrelated','wrong_brightness'],evaluation_conditions=list(packs),heldout_error_type='wrong_count_heldout',related_source='Exact existing source-supported and investigator-operational notes split into7 clauses, not new per-image applicability labels',source_sha256=sha(SOURCE/'knowledge_sources.json'),literature_sources=old,expert_per_image_verification=False,wrong_text='Deliberate synthetic intervention, never treated as scientific knowledge.'))
cache=ROOT/'assets/torch_hub/checkpoints';cache.mkdir(parents=True,exist_ok=True)
dest=cache/'fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth'
if not dest.exists():
    try:os.link(ROOT/'assets/detector_COCO.pth',dest)
    except OSError:shutil.copyfile(ROOT/'assets/detector_COCO.pth',dest)
assert sha(dest)==sha(ROOT/'assets/detector_COCO.pth')
protocol=dict(date='2026-10-25',authorization='User approved the saved next-stage plan: 可以，按照你说的方案进行实验',stage='Six engineering screens; no independent-test or publication claim',seed=26,
    train_regimes=['few','full'],train_images=dict(few=len(few),full=275),development_images=46,development_date_groups=21,
    detector=dict(architecture='torchvision FasterRCNN MobileNetV3 Large FPN COCO_V1',min_size=448,max_size=448,trainable_backbone_layers=3,epochs=24,eval_every_epochs=4,batch=4,micro_batch=1,optimizer='AdamW',lr_head=.0002,lr_backbone=.00002,weight_decay=.0001,schedule='cosine to0.05 initial',augmentation='horizontal flip p0.5, boxes transformed jointly; no photometric augmentation',selection='Highest all-target development F1 at fixed confidence0.5, ties earlier epoch; bounded six development looks; no fresh test'),
    proposals=dict(top_k=40,min_score=.001,nms=.5,knowledge_stage_min_recall=.75,recall_iou='strict>0.5',train_only_ground_truth_and_jitter_added=True,train_negative_iou_max=.3,train_positive_iou_min=.5,negative_limit=40,eval_labels_not_proposal_input=True),
    features=dict(detector_roi=1024,clip_local=512,clip_global=512,geometry=8,detector_logit=1,clip='OpenAI ViT-B/32 frozen; all methods receive identical cached visual features',text='Frozen CLIP text encoder; split into clauses, no truncation, normalized clause average'),
    heads=dict(methods=['M0_visual','M1_fusion','M2_selective'],updates=400,batch_images=4,lr=.001,optimizer='AdamW',weight_decay=.001,schedule='cosine to0.05 initial',conditions=['none','related','unrelated','wrong_brightness'],loss='Per-image class-balanced BCE, averaged over identical four conditions for all heads',M2_extra='0.5 probability consistency of bad/unrelated against detached no-text plus0.25 correct-text loss margin0.02 only when detached no-text BCE>0.1',shared_initialization=True,checkpoint='Fixed final400; no per-condition selection',no_hidden_extra_training=True),
    scoring=dict(primary='All-target pooled F1, strict IoU>0.5, one-to-one highest-IoU matching',confidence=.5,final_nms=.3,max_boxes=10,single_and_multi_any_separate=True,negative_FP_per_image=True,empty_predictions_retained=True),
    budget=dict(wall_seconds=8*3600,disk_bytes=4*2**30,disk_free_floor=20*2**30,unique_detector_updates_max=24*((len(few)+3)//4+(275+3)//4),unique_head_updates_max=2400,synthetic_preflight_updates_max=3,real_preflight_updates=0,automatic_resume=False),
    decision=dict(scope='Development resource decision only',M2_all_F1_gain_vs_M0_and_M1=.03,M2_related_minus_none_positive=True,wrong_brightness_harm_absolute_floor=.01,wrong_brightness_harm_fraction_max=.5,negative_FP_must_not_increase=True,multi_target_TP_must_not_decrease=True,formal_multiseed_runs='Require signed followup protocol after this six-screen decision, only if qualifying signals; no recursive unrestricted search'),
    limitations=['Only one fixed seed for engineering screen','Known consumed46 development images, not fresh blind test','Human box provenance retained, may include model-assisted anchoring','No per-image morphology or knowledge truth labels','Synthetic brightness misinformation seen in training; count misinformation held out','Detection confidence threshold and model selection predeclared; old generated boxes have no confidence','M0 adds an image-only rescoring head to the shared pretrained detector; raw detector is additionally reported','Extra CLIP frozen image features supplied to M0/M1/M2 equally; no claim equal FLOPs','Train GT/jitter candidates added only for supervised training; no evaluation GT proposal injection','No physical-vorticity or temporal-understanding claim'])
dump('protocol.json',protocol)
dump('review/data_preflight.json',dict(state='PASS',train=275,development=46,images_sha_checked=321,date_disjoint=True,sha_disjoint=True,few_images=len(few),few_negative=sum(not r['boxes'] for r in few)))
versions={k:importlib.metadata.version(k) for k in ['torch','torchvision','transformers','tokenizers','numpy','Pillow']}
dump('review/dependency_versions.json',versions)
files=[]
for folder in ['code','data','assets']:
    for p in sorted((ROOT/folder).rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
for p in [ROOT/'protocol.json',ROOT/'批准方案原文.md',ROOT/'review/asset_manifest.json']:
    files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
for r in train+dev:files.append(dict(path=r['path'],sha256=r['sha256'],bytes=pathlib.Path(r['path']).stat().st_size))
import torch,torchvision,transformers
for module in [torch,torchvision,transformers]:
    folder=pathlib.Path(module.__file__).parent
    for p in sorted(folder.rglob('*.py')):files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
dump('binding.json',dict(files=files,versions=versions,kind='Exact code/data/assets/source-images/runtime-python binding; generated review/results excluded'))
dump('review/prepared_receipt.json',dict(state='FROZEN_READY_FOR_SYNTHETIC_CHECK',binding_sha256=sha(ROOT/'binding.json'),files=len(files),source_plan_sha256=sha(ROOT/'批准方案原文.md')))
print(json.dumps(dict(state='FROZEN',few=len(few),full=275,development=46,binding=sha(ROOT/'binding.json'),items=len(files)),ensure_ascii=True),flush=True)
