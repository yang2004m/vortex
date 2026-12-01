"""Records actual visual observations and binds finished diagnostic artifacts."""
from pathlib import Path
import json,hashlib,datetime,csv
R=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert read(R/'diagnostic_integrity_audit.json')['state']=='PASS'
assert read(R/'supplement_receipt.json')['state']=='PASS'
assert read(R/'preprocessing_equivalence.json')['state']=='PASS'
checks=read(R/'preprocessing_equivalence.json')['checks']
with (R/'pixel_inputs.csv').open(encoding='utf-8-sig') as f:
    inputs={r['image_id']:r for r in csv.DictReader(f) if r['variant']=='base'}
for c in checks:assert c['pixel_sha256']==inputs[c['image_id']]['pixel_sha256']
cases=[
 ('I5c984b3f2cc209382987','preselected negative','Existing human-incorrect box shown; reference empty; pre24 broadly uniform high similarity. No new correctness judgment.'),
 ('I03213011218af88d6273','preselected multiple-reference','One existing human-incorrect B box and two reference boxes visible; all eight feature maps shown.'),
 ('I019f477d2b690128ab7c','preselected single-reference','Existing human-correct blue B box and green legacy reference shown; post features spatially varying.'),
 ('I07bf7733773fd5750948','preselected single-reference','Existing human-correct B box and legacy reference shown; several feature maps emphasize broad band, not uniquely the region.'),
 ('I6abb1b49b6d79d3034f7','additional known size error','Two B boxes keep existing correct/incorrect colors; original note says box2 too small. Not reclassified as semantic negative.')]
v=dict(state='PASS',scope='Actual assistant inspection of rendered images using view_image; display/interpretation review, not new expert optical labels',
    predetermined_cases=4,additional_known_case=1,total_cases=5,panels_per_case=10,total_case_panels=50,
    cases=[dict(id=i,selection=t,observation=o,plot_sha256=sha(R/'cases'/f'{i}_plate.png'),
          feature_map_sha256=sha(R/'cases'/f'{i}_maps.npz')) for i,t,o in cases],
    aggregate_plots=[dict(path=p,sha256=sha(R/p)) for p in ['01_readout_ranking.png','02_brightness_stability.png','03_human_boxes.png','04_centered_brightness.png']],
    actual_observations=['All axes/titles readable; first case plate long title clipping corrected using CPU rerender, original retained.',
       'Same feature-map colorbar[-1,1] across all stage/case panels; not probability.',
       'Raw gamma cosine points concentrate near1; centered supplement retains full[-1,1] axis and exposes outliers.',
       'Reviewed correct/incorrect spatial-support values overlap; no assertion that all errors are caused by small boxes.',
       'Original human labels and annotation remain unchanged. No claim that all46development images were manually inspected.'],
    publication_status='Diagnostic figures. Initial PDF01/02 use Matplotlib defaults; no submission-format certification.',
    no_new_expert_truth=True,no_automatic_correctness=True)
dump(R/'technical_visual_acceptance.json',v)
excluded={'reproduction_manifest.json','completion_receipt.json'}
paths=[p for p in R.rglob('*') if p.is_file() and p.name not in excluded and 'cache' not in p.relative_to(R).parts and 'tmp' not in p.relative_to(R).parts]
manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Finished local diagnostic, original experiment read-only',
    entries=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(paths)])
dump(R/'reproduction_manifest.json',manifest)
total=sum(p.stat().st_size for p in R.rglob('*') if p.is_file());assert total<1024**3
E=read(R/'extraction_receipt.json');A=read(R/'analysis_summary.json')
receipt=dict(state='COMPLETE',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    user_authorization='可以，做一次诊断',report='诊断报告.md',report_sha256=sha(R/'诊断报告.md'),
    freeze_sha256=sha(R/'freeze.json'),reproduction_manifest_sha256=sha(R/'reproduction_manifest.json'),
    visual_forwards_started=414,visual_forwards_completed=414,base=321,gamma=92,repeat=1,
    Qwen_updates=0,language_forwards=0,generation_calls=0,CPU_probe_fits=12,CPU_probe_solver_iterations=sum(A['CPU_probe_iterations'].values()),
    synthetic_optimizer_updates=0,automatic_replays=0,CPU_preprocessing_comparisons=4,
    preliminary_preparation_failure_GPU_forwards=0,post_result_supplement_new_forwards=0,post_result_supplement_new_fits=0,
    GPU_extraction_wall_seconds=E['wall_seconds'],peak_allocated_MiB=E['peak_allocated_MiB'],
    model_state_unchanged=True,date_overlap=[],integrity='PASS same-author local audit',technical_visual='PASS real image inspection',
    exact_preprocessing_pixel_matches=4,new_detection_correctness_judgments=0,automatic_F1=False,
    source_human_judgments=dict(correct=35,incorrect=13),expert_optical_semantic_truth='not newly established',
    sample_efficiency_claim='not established; no training-data-volume experiment performed',
    automatic_next_training=False,output_bytes=total)
dump(R/'completion_receipt.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
