from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parent;REVIEW=ROOT/'review'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
launch=read(REVIEW/'launch_receipt.json');assert launch['status']=='READY'
with urllib.request.urlopen(launch['url']+'api/health',timeout=10) as r:health=json.load(r)
assert health['images']==50 and health['models']==105 and Path(health['root'])==REVIEW
with urllib.request.urlopen(launch['url']+'api/reviews',timeout=10) as r:reviews=json.load(r)
scope=read(REVIEW/'scope_receipt.json');assert sha(REVIEW/'review_data.json')==scope['review_data_sha256']
visual=dict(status='TECHNICAL_VISUAL_PASS',actual_browser_view=True,browser_url=launch['url'],browser_tab='53',
    checked_fixed_images=['positive_N0001','positive_N0002','positive_N0003','positive_N0004'],
    checked_models=['B11_seed26','U0_seed26','U3_seed26','U6_seed26'],original_plus_candidate_panels=20,
    heatmap_actual_view=dict(image='positive_N0004',kinds=['objectness','P'],models=4),
    all105_switch_verified=True,empty_and_class_box_disagreement_checked='positive_N0008',
    observations=['First4 originals match the four model panels; predicted box extents differ across models.',
        'On image4 objectness and P use distinct maps and keep each model own box.',
        'Image8 preserves B11 empty output and U0 negative classification with a box; U3/U6 remain independently shown.',
        'All35 configurations with all3 seeds renders105 models; final page restored to first image, core4, seed26, original view.'],
    browser_reviewed_count_at_check=0,actual_annotations_saved_by_agent=0,
    store_tests='5/5 PASS using isolated temporary fixtures: source/history, edits, conflict, invalid/unconfirmed rejection, negative/uncertain',
    semantic_correctness='PENDING_USER_REVIEW',all50_semantically_reviewed=False)
save(REVIEW/'technical_visual_acceptance.json',visual)
receipt=dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),review_url=launch['url'],images=50,models=105,configurations=35,predictions=5250,
    source_worker_exit=0,source_wrapper_exit=0,all105_parity_passed=True,new_optimizer_updates=0,
    encoder_images_started_completed=644,head_images_started_completed=6930,head_prediction_images=5250,head_reference_parity_images=1680,
    independent_review_store=str(REVIEW/'state/current'),history=str(REVIEW/'state/history'),
    current_human_reviews=len(reviews),agent_saved_annotations=0,prior100_annotation_store_untouched=True,
    original_images_unchanged=all(sha(r['original_path'])==r['image_sha256'] for r in read(ROOT/'positive_manifest.json')),
    localization_f1_computed=False,reason='User has not yet confirmed the new localization boxes',
    files_sha256={n:sha(REVIEW/n) for n in ('review_data.json','scope_receipt.json','technical_visual_acceptance.json','build_receipt.json','index.html','review_server.py','使用说明.md')})
save(REVIEW/'completion_receipt.json',receipt)
print(json.dumps(dict(status='PASS',url=launch['url'],human_reviews=len(reviews),predictions=5250),ensure_ascii=False))
