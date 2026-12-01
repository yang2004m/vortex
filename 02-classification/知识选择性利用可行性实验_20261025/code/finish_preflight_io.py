import json,pathlib,torch
from common import *

prior=read('review/prepare_history/04_jit_unicode_path/failure.json')
assert prior['synthetic_optimizer_updates_completed']==3 and prior['real_optimizer_updates']==0
verify_binding();seed(26)
encoder=TextImageEncoder();texts,counts=encoder.texts(read('data/text_conditions.json')['packs'])
assert set(texts)==set(read('data/text_conditions.json')['packs'])
assert all(torch.isfinite(v).all() for v in texts.values())
assert texts['none'].abs().sum()==0
assert all(max(v,default=0)<=77 for v in counts.values())
with torch.no_grad():imfeat=encoder.images([Image.new('RGB',(64,64),'gray')])
assert imfeat.shape==(1,512) and torch.isfinite(imfeat).all()
dump('review/preflight.json',dict(state='PASS',time=now(),synthetic_optimizer_updates=3,real_optimizer_updates=0,generations=0,fixtures=['strict_iou_boundary','empty_predictions','multi_any_and_per_target_not_blended','finite_detector_gradient_and_empty_input','finite_fusion_gradient','finite_selective_gradient','no_text_branch','text_no_truncation','frozen_clip_synthetic_image'],tokens_by_clause=counts,binding_sha256=verify_binding(),prior_fixture_lineage='First3 optimization fixtures finished before v1 JIT path load failure; code+failure preserved. Only Python file-handle loading changed. This completion performs0 additional optimizer updates.',additional_optimizer_updates_this_completion=0,nondeterministic_roi_backward_warning_preserved=True,bitwise_reproducibility_claim=False),exclusive=True)
print(json.dumps(dict(state='PREFLIGHT_PASS',synthetic_updates_cumulative=3,additional_updates=0,real_updates=0,generations=0)),flush=True)
