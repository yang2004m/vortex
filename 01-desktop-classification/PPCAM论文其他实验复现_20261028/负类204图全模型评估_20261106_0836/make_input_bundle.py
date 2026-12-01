from pathlib import Path
import hashlib,json,tarfile
ROOT=Path(__file__).resolve().parent
names=['negative_infer.py','run_worker.py','negative_manifest.json','frozen_evaluation_policy.json','weight_reference_manifest.json','preparation_receipt.json']
files=[ROOT/n for n in names]+sorted((ROOT/'images').glob('*.jpg'))
assert len(files)==210
for n in names:
    if n.endswith('.py'):compile((ROOT/n).read_text(encoding='utf-8'),n,'exec')
p=ROOT/'input_bundle.tar.gz'
assert not p.exists()
with tarfile.open(p,'w:gz',compresslevel=1) as t:
    for f in files:t.add(f,arcname=f.relative_to(ROOT).as_posix(),recursive=False)
receipt=dict(status='PACKAGED',files=len(files),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(ROOT/'input_bundle_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt))
