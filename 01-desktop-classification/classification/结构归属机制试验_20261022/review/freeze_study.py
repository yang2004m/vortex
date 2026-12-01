"""Freeze the reviewed source/data boundary before the sole training launch."""
from pathlib import Path
import hashlib
import json
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

accept=json.loads((ROOT/'review/design_acceptance.json').read_text(encoding='utf-8'))
clearance=json.loads((ROOT/'review/launch_clearance.json').read_text(encoding='utf-8'))
assert clearance.get('training_launch_cleared') is True and clearance['status']=='PASS'
assert accept['status'].startswith('DATA_MODEL_AND_DRIVER_DESIGN_PASS')
for name in ('preflight.json','preflight_cuda.json'):
    pre=json.loads((ROOT/'review'/name).read_text(encoding='utf-8'))
    assert pre['status']=='PASS' and pre['optimizer_updates']==0
    for relative,digest in pre['source_sha'].items():
        assert sha(ROOT/relative)==digest,relative
assert not (ROOT/'launch.json').exists()
paths=[ROOT/'protocol.json',ROOT/'实验说明.md',*sorted((ROOT/'code').glob('*.py')),
       ROOT/'data/manifest.json',ROOT/'review/design_acceptance.json',ROOT/'review/launch_clearance.json',
       ROOT/'review/preflight.py',ROOT/'review/preflight.json',ROOT/'review/preflight_cuda.json',
       ROOT/'review/independent_data_audit.json',ROOT/'review/independent_preflight_loss_check.json',
       ROOT/'review/independent_results_audit.py',Path(__file__).resolve()]
manifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
paths += [ROOT/p for p in manifest['files']]
paths += sorted(p for p in (ROOT/'review/preflight_visual').iterdir() if p.is_file())
files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths}
reviewed={**accept['reviewed_sha256'],**clearance['reviewed_sha256']}
for relative,digest in reviewed.items():
    assert sha(ROOT/relative)==digest,relative
binding={'schema':1,'files':files,'protocol_sha256':sha(ROOT/'protocol.json'),
         'scope':'Source, data and reviewed acceptance for a synthetic ideal-primitive probe; no real images.'}
(ROOT/'results').mkdir(exist_ok=True)
target=ROOT/'results/binding.json'
with target.open('x',encoding='utf-8') as f:json.dump(binding,f,indent=2)
print(json.dumps({'bound_files':len(files),'binding_sha256':sha(target)},indent=2))
