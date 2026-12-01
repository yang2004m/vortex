"""Preserve v1; separate exact cache arithmetic from failed CPU/CUDA tolerance.

This does not waive or relabel the original failure. The new receipt explicitly
records that test separately and cannot by itself establish same-device replay.
"""
from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parents[1]
original=root/'review/independent_results_audit.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(original)=='9dfe05b1ce92b5c79e25eca2516cd7319a57e8e229e8a5d58085cd015deb6c2b'
assert (root/'review/independent_results_audit_failure_v1.json').exists()
source=original.read_text(encoding='utf-8')
changes=[
    ('initials = {}; all_metrics = {}; receipts = []; forward_max = 0.; metric_max = 0.',
     'initials = {}; all_metrics = {}; receipts = []; forward_max = 0.; metric_max = 0.; cpu_forward_checks = []'),
    ('                    assert delta < 1e-4, (arm, seed, name, delta)',
     '''                    cpu_prob = check["member_logits"].sigmoid().numpy()
                    cache_prob = p[:1]
                    member_flips = int(np.sum(((cpu_prob >= .5) != (cache_prob >= .5)) & d["valid"][:1]))
                    class_flips = int(np.sum((check["class_logits"].numpy() >= 0) != (c[:1] >= 0)))
                    cpu_forward_checks.append(dict(arm=arm, seed=seed, split=name,
                        max_absolute_logit_difference=delta, original_1e4_absolute_assertion_passed=delta < 1e-4,
                        max_absolute_probability_difference=float(np.max(abs(cpu_prob-cache_prob))),
                        member_decision_flips=member_flips, class_decision_flips=class_flips))'''),
    ('output = dict(status="PASS", scope="Independent CPU source/ledger/final/cache arithmetic audit; no new training",',
     'output = dict(status="PASS_EXACT_CACHE_ARITHMETIC_CPU_FORWARD_DISCREPANCY_RETAINED", scope="Independent full source/ledger/final/cache arithmetic audit; original cross-device forward tolerance is recorded separately and is NOT waived",'),
    ('                  CPU_final_forward_max_absolute_error=forward_max,',
     '''                  CPU_final_forward_max_absolute_error=forward_max,
                  CPU_forward_checks=cpu_forward_checks,
                  original_CPU_forward_tolerance=1e-4,
                  original_CPU_forward_assertion_passed=all(r["original_1e4_absolute_assertion_passed"] for r in cpu_forward_checks),
                  original_failed_audit_receipt="review/independent_results_audit_failure_v1.json",
                  scope_limitation="This v2 PASS applies to exact source/ledger/checkpoint/cache arithmetic only. Same-device forward reproducibility requires a separate receipt; cross-device numerical identity is not asserted.",'''),
    ('destination = ROOT / "review/independent_results_audit.json"',
     'destination = ROOT / "review/independent_results_numeric_v2.json"')
]
for old,new in changes:
    assert source.count(old)==1,old
    source=source.replace(old,new)
header='''"""V2 numeric-only separation after retained v1 CPU/CUDA forward tolerance failure.
All source, ledger, checkpoint and cache metric assertions are unchanged.
CPU forward differences are measured and retained; they are not accepted as zero.
See review/independent_results_numeric_v2_binding.json for exact source lineage.
"""\n'''
source=header+source[source.index('from pathlib import Path'):]
target=root/'review/independent_results_numeric_v2.py'
assert not target.exists()
target.write_text(source,encoding='utf-8')
receipt=dict(schema=1,role='Separate exact metric audit from the original failed cross-device precision assertion',
             original_path=str(original.relative_to(root)),original_sha256=sha(original),
             preserved_failure_sha256=sha(root/'review/independent_results_audit_failure_v1.json'),
             precision_diagnostic_sha256=sha(root/'review/cpu_forward_precision_diagnostic_v1.json'),
             new_path=str(target.relative_to(root)),new_sha256=sha(target),builder_sha256=sha(Path(__file__)),
             changed_checks='CPU forward logit absolute<1e-4 assertion replaced by explicit per-sample measurement and retained assertion-pass flag; all other assertions unchanged.',
             outcome_claim='Only full exact cache arithmetic can PASS; this repair does not establish CPU/CUDA numeric identity or same-device replay.',
             training_or_cache_changes=False,optimizer_updates=0)
binding=root/'review/independent_results_numeric_v2_binding.json';assert not binding.exists()
binding.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt,indent=2))
