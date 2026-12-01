"""Retain the failed v1 finalizer and fix only BOM-tolerant JSON reading."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parents[1]
old=root/'review/finalize_independent_postrun_acceptance.py'
new=root/'review/finalize_independent_postrun_acceptance_v2.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
failure=root/'review/postrun_finalizer_failure_v1.json'
assert not failure.exists() and not new.exists()
failure.write_text(json.dumps(dict(status='FAILED_RETAINED',exit_code=1,
    stage='JSON receipt decoding, no long audit or model execution',
    error='JSONDecodeError: Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)',
    affected_input='review/cuda_replay_source_binding.json',
    original_finalizer_sha256=sha(old),frozen_or_author_files_modified=False),indent=2),encoding='utf-8')
source=old.read_text(encoding='utf-8')
needle="def read(p):return json.loads(p.read_text(encoding='utf-8'))"
assert source.count(needle)==1
source=source.replace(needle,"def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))")
new.write_text(source,encoding='utf-8')
binding=root/'review/postrun_finalizer_v2_binding.json';assert not binding.exists()
binding.write_text(json.dumps(dict(original_finalizer_sha256=sha(old),new_finalizer_sha256=sha(new),
    repair_script_sha256=sha(Path(__file__)),preserved_failure_sha256=sha(failure),
    sole_change='Accept optional UTF-8 BOM while parsing JSON; no numeric assertions or input bytes changed.'),indent=2),encoding='utf-8')
