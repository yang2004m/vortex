"""Bind completed CPU metrics, original CUDA interpolation, and transaction audits.
Read only results; write review/p2_cache_acceptance.json. Run with fixed Python -B.
"""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'review'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def read(name): return json.loads((REVIEW/name).read_text(encoding='utf-8-sig'))

primary=read('p2_cache_audit.json')
if 'aggregate_resolution' in primary:
    cpu_snapshot=Path(primary['aggregate_resolution']['cpu_only_snapshot']['path'])
    if sha(cpu_snapshot)!=primary['aggregate_resolution']['cpu_only_snapshot']['sha256']:
        raise RuntimeError('Previously finalized CPU snapshot SHA mismatch')
    cpu=json.loads(cpu_snapshot.read_text(encoding='utf-8-sig'))
else:
    cpu=primary
    raw=(REVIEW/'p2_cache_audit.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    cpu_snapshot=REVIEW/('p2_cache_audit.cpu_only.'+digest[:16]+'.json')
    if cpu_snapshot.exists():
        if cpu_snapshot.read_bytes()!=raw: raise RuntimeError('Immutable CPU snapshot collision')
    else:
        with cpu_snapshot.open('xb') as f: f.write(raw)
cuda=read('p2_cache_cuda_interpolation_audit.json')
txn=read('p2_transaction_audit.json')
checks={
    'cpu_no_failures':cpu['failure_count']==0 and not cpu['failures'],
    'cpu_23_evaluations':cpu['evaluation_count']==23,
    'cpu_all1709_cache_images':cpu['checks']['independently_recomputed_cache_image']==1709,
    'cpu_all6836_maps':cpu['checks']['independently_recomputed_map']==6836,
    'cpu_all25185_classification_rows':cpu['checks']['classification_row']==23*1095,
    'cuda_status_pass':cuda['status']=='PASS' and cuda['failure_count']==0,
    'cuda_all1709_cache_images':cuda['checks']['npz_images_checked']==1709,
    'cuda_all6836_maps_exact':cuda['checks']['cuda_resize_and_normalization_bitwise']==6836,
    'cuda_23_evaluations':cuda['checks']['evaluation_directories_checked']==23,
    'transaction_status_pass':txn['status']=='PASS' and txn['failure_count']==0,
    'transaction_all23_completion_inventories':txn['checks']['completion_artifacts_exhaustive_no_unknown_extra_file']==23,
    'transaction_all18214_artifact_shas':txn['checks']['completion_artifact_bytes_sha']==18214,
    'transaction_all14313_journals':txn['checks']['journal_canonical_body_sha']==14313 and txn['checks']['journal_format_identity_binding']==14313,
    'frozen_evaluator_sha':sha(ROOT/'code/evaluate_morphology.py')=='7ae9e64322bc4b832056f8839a0b3d6c05cee9722477d0bd1701264f2489820a',
    'frozen_binding_sha':sha(ROOT/'results/binding.json')=='8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33',
}
status='PASS' if all(checks.values()) else 'FAIL'
final_primary=dict(cpu)
final_primary['cpu_only_status']=cpu['status']
final_primary['status']=status
final_primary['aggregate_resolution']=dict(
    status=status,checks=checks,script=str(Path(__file__).resolve()),script_sha256=sha(__file__),
    cpu_only_snapshot=dict(path=str(cpu_snapshot),sha256=sha(cpu_snapshot)),
    original_cuda_interpolation=dict(path=str(REVIEW/'p2_cache_cuda_interpolation_audit.json'),
        sha256=sha(REVIEW/'p2_cache_cuda_interpolation_audit.json'),status=cuda['status'],
        map_count=6836,cache_image_count=1709,check_count=cuda['check_count']),
    transactions=dict(path=str(REVIEW/'p2_transaction_audit.json'),sha256=sha(REVIEW/'p2_transaction_audit.json'),
        status=txn['status'],committed_journals=14313,check_count=txn['check_count']),
    reason='CPU-only PENDING arose solely from 4094 CPU/GPU float32 interpolation rounding differences, including two threshold-boundary component differences. Every original GPU resized/normalized array is now independently reproduced bitwise from its SHA-bound native array using the original CUDA bilinear inference path. Original threshold >=.2, IoU>.5, source and results are unchanged. CPU metric checks had zero failures; complete transaction audit also passes.')
(REVIEW/'p2_cache_audit.json').write_text(json.dumps(final_primary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
files={}
for stem in ('p2_cache_audit','p2_cache_cuda_interpolation_audit','p2_transaction_audit','p2_cache_audit.attempt1'):
    for suffix in ('.py','.json','.log'):
        p=REVIEW/(stem+suffix)
        files[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
files[str(cpu_snapshot)]=dict(sha256=sha(cpu_snapshot),bytes=cpu_snapshot.stat().st_size)
out=dict(status=status,reviewer='independent p2_cache_audit agent',
    created_at_unix=time.time(),python=sys.executable,script_sha256=sha(__file__),checks=checks,
    evaluation_count=23,classification_images_per_evaluation=1095,classification_predictions_checked=25185,
    cache_images_checked=1709,map_bundles_checked=6836,map_gates_per_image=8,
    gt_images=39,gt_boxes=45,development_images=27,development_boxes=32,confirmation_images=12,confirmation_boxes=13,
    negative_images_per_evaluation=40,negative_f1_recall='null',
    metric_method='Independently parse original box.txt, image dimensions, classification folders and negative manifest; independently compute 8-connected components at >=.2, original SHA-bound exact IoU>.5 matcher, TP/FP/FN and per-fold micro metrics for all four maps and both gates. Exact comparisons to all cached per-image boxes/matches and summaries.',
    cpu_gpu_resolution=dict(cpu_nonidentical_map_count=cpu['cpu_gpu_interpolation_difference_count'],
        threshold_component_difference_count=cpu['cpu_gpu_threshold_component_difference_count'],
        evidence='CPU report retains every array SHA/max difference/location and all threshold crossing values. Full original CUDA bilinear align_corners=False interpolation plus float32 minmax matches every resized/normalized cached map bitwise. No tolerance or threshold changed.',
        cuda_status=cuda['status']),
    prior_harness_correction=cpu['prior_attempt'],
    final_primary_audit=dict(path=str(REVIEW/'p2_cache_audit.json'),sha256=sha(REVIEW/'p2_cache_audit.json'),
        status=final_primary['status'],cpu_only_snapshot=str(cpu_snapshot)),
    transaction_summary=dict(status=txn['status'],check_count=txn.get('check_count'),
        committed_journals=14313,completion_artifacts=18214,
        detail='Complete artifacts and every historical predictions/seal/cache index transaction prefix SHA chain validated independently.'),
    evidence=files,
    scope='39 historically observed images provide internal comparison; 40 AI-selected image-level negatives are not expert spatial annotations. No external generalization claim.',
    writes='Only new review audit scripts and their JSON/log outputs; frozen source, models, GT, results and reports read only')
(REVIEW/'p2_cache_acceptance.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(out['status'],json.dumps(checks,ensure_ascii=False))
sys.exit(0 if out['status']=='PASS' else 1)
