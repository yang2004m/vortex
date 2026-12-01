from pathlib import Path
from datetime import datetime, timezone
import collections, hashlib, json, shutil
from PIL import Image

P = Path(__file__).resolve().parent
SOURCE = P.parent / '000/0'
OUT = P / '负类204图全模型评估_20261106_0836'
OUT.mkdir(exist_ok=False)
(OUT / 'images').mkdir()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def save(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
prior=P/'Qwen视觉解冻加速_20261105/review/100图冻结解冻对照_20261106_0600/review_data.json'
base=P/'B方案_云端完整消融_20261104/aurora_b_cloud/data/manifest.json'
old=json.loads(base.read_text(encoding='utf-8'))
bysha=collections.defaultdict(list)
for r in old: bysha[r['image_sha256']].append({k:r.get(k) for k in ('id','domain','split','label','image')})
rows=[]
for i,p in enumerate(sorted(SOURCE.rglob('*.jpg')),1):
    with Image.open(p) as im: im.verify()
    with Image.open(p) as im: w,h=im.size
    key=f'negative_N{i:04d}';digest=sha(p);dest=OUT/'images'/(key+'.jpg');shutil.copyfile(p,dest)
    assert sha(dest)==digest
    rows.append(dict(key=key,filename=p.name,original_path=str(p),image='images/'+dest.name,
                     image_sha256=digest,width=w,height=h,label=0,ground_truth_box=None,
                     label_provenance='User explicitly confirmed every image in this directory is negative',
                     exact_sha_matches_existing_data=bysha.get(digest,[])))
assert len(rows)==204
save(OUT/'negative_manifest.json',rows)
shutil.copyfile(prior,OUT/'prior_positive_predictions.json')
backup_manifest=P/'云端完整取回_20261106/SNAPSHOT_MANIFEST.json'
# Manifest is held in the backup destination while transfers continue.
if not backup_manifest.exists(): backup_manifest=Path('D:/Aurora_Cloud_Backup_20261106/SNAPSHOT_MANIFEST.json')
snapshot=json.loads(backup_manifest.read_text(encoding='utf-8'))
save(OUT/'weight_reference_manifest.json',{r['path']:r['sha256'] for r in snapshot['entries'] if r['kind']=='file' and r['path'].endswith('/final.pt')})
policy=dict(scope='All 105 fixed final models: old96 + core9, all204 user-confirmed negatives',
            classification_threshold_logit=0, objectness_threshold=.3,decode='original stable descending first-valid, max1',
            classification_does_not_gate_localization=True,positive_evaluation='Reuse immutable 100-positive evaluation snapshot; no new positive inference except fixed16 parity rows per model',
            interpolation='RGB resize448 bicubic; original signed Qwen processor',
            old96_execution='Shared original FP16 official features, cast FP16 then head FP32, batch16',
            new9_execution='Own fixed-final encoder_delta; exact original Online for U0_seed26, FastOnline for other8; original microbatch',
            parity_reference_images=16,parity_logit_atol=.001,parity_logit_rtol=.0001,parity_box_atol_original_px=.05,
            new_optimizer_updates=0,automatic_retry=False,all_empty_outputs_preserved=True,
            localization_match_iou=.5,negative_localization_rule='Every saved box on a confirmed negative is one FP; absence is no FP',
            no_threshold_tuning=True,created_utc=datetime.now(timezone.utc).isoformat())
save(OUT/'frozen_evaluation_policy.json',policy)
save(OUT/'preparation_receipt.json',dict(status='PASS',negative_images=204,unique_image_sha=len({r['image_sha256'] for r in rows}),
     original_image_bytes=sum((OUT/r['image']).stat().st_size for r in rows),
     dimensions=dict(collections.Counter(f"{r['width']}x{r['height']}" for r in rows)),
     exact_overlap_images=sum(bool(r['exact_sha_matches_existing_data']) for r in rows),
     training_overlap_images=sum(any(x['split']=='train' and x['domain']=='real' for x in r['exact_sha_matches_existing_data']) for r in rows),
     validation_overlap_images=sum(any(x['split']=='validation' and x['domain']=='real' for x in r['exact_sha_matches_existing_data']) for r in rows),
     manifest_sha256=sha(OUT/'negative_manifest.json'),prior_predictions_sha256=sha(prior),policy_sha256=sha(OUT/'frozen_evaluation_policy.json')))
print((OUT/'preparation_receipt.json').read_text(encoding='utf-8'))
