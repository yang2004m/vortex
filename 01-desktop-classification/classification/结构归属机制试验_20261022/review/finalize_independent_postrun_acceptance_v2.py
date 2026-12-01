"""Short read-only evidence verification; writes a new final sub-check receipt.

No model forward, GPU use, optimization or repeated long audit.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

expected_binding='45743cfaafc4150f62ef3061bdcda291972891a9810b6b60616f90bad1d1f851'
assert sha(ROOT/'results/binding.json')==expected_binding
binding=read(ROOT/'results/binding.json')
for rel,digest in binding['files'].items():assert sha(ROOT/rel)==digest,rel
assert read(ROOT/'results/launcher_exit_73188.json')['exit_code']==0
protocol=read(ROOT/'protocol.json')
numeric=read(ROOT/'review/independent_results_numeric_v2.json')
numeric_binding=read(ROOT/'review/independent_results_numeric_v2_binding.json')
failure=read(ROOT/'review/independent_results_audit_failure_v1.json')
cuda=read(ROOT/'review/cuda_replay_sample.json')
cuda_binding=read(ROOT/'review/cuda_replay_source_binding.json')
assert numeric['status']=='PASS_EXACT_CACHE_ARITHMETIC_CPU_FORWARD_DISCREPANCY_RETAINED'
assert numeric['binding_sha256']==cuda['binding_sha256']==cuda_binding['binding_sha256']==expected_binding
assert numeric['audit_script_sha256']==numeric_binding['new_sha256']==sha(ROOT/'review/independent_results_numeric_v2.py')
assert numeric_binding['original_sha256']==sha(ROOT/'review/independent_results_audit.py')
assert numeric_binding['preserved_failure_sha256']==sha(ROOT/'review/independent_results_audit_failure_v1.json')
assert failure['exit_code']==1 and failure['status']=='FAILED_RETAINED'
assert numeric['cached_metrics_max_absolute_difference']==0.
assert numeric['verified_actual_training_updates']==9000 and numeric['optimizer_updates_by_auditor']==0
assert numeric['scored_split_run_records']==54
assert len(numeric['verified_finals'])==9
assert len(numeric['CPU_forward_checks'])==54
assert numeric['original_CPU_forward_tolerance']==1e-4 and numeric['original_CPU_forward_assertion_passed'] is False
assert all(r['member_decision_flips']==r['class_decision_flips']==0 for r in numeric['CPU_forward_checks'])
assert cuda['status']=='PASS' and cuda['optimizer_updates']==0
assert cuda['script_sha256']==cuda_binding['script_sha256']==sha(ROOT/'review/cuda_replay_sample.py')
assert cuda['script_sha256']=='ac5cc57d0ed24a9238706a55b79a07e8652daa60e6bf9e1ae634cf96a9c9aadf'
assert cuda['checked_split_final_records']==54 and len(cuda['records'])==54
assert cuda['maximum_logit_error']==0. and cuda['all_final_states_unchanged'] is True
assert cuda['batch_families']==16 and cuda['predefined_max_logit_error']==1e-6
finals={(r['arm'],r['seed']):r for r in numeric['verified_finals']}
assert set(finals)=={(a,s) for a in 'ABC' for s in (26,42,2026)}
arrays={}
for split in ('train','val','test','test_long','test_split','test_appearance'):
    with np.load(ROOT/'data'/f'{split}.npz',allow_pickle=False) as z:
        arrays[split]={k:z[k][:16].copy() for k in ('x','valid')}
seen=set()
for r in cuda['records']:
    key=(r['arm'],r['seed'],r['split']);assert key not in seen;seen.add(key)
    d=arrays[r['split']]
    assert r['families']==16
    assert r['input_sha256']==hashlib.sha256(d['x'].tobytes()+d['valid'].tobytes()).hexdigest()
    run=ROOT/'results/runs'/r['arm']/f"seed_{r['seed']}"
    meta=read(run/'prediction_metadata.json')
    assert r['checkpoint_sha256']==sha(run/'final1000.pt')==meta['checkpoint_sha256']==finals[(r['arm'],r['seed'])]['checkpoint_sha256']
    assert meta['predictions_sha256']==sha(run/'test_predictions.npz')==finals[(r['arm'],r['seed'])]['predictions_sha256']
    assert meta['final_state_sha256']==finals[(r['arm'],r['seed'])]['full_state_sha256']
    assert r['max_logit_error']==0. and r['max_probability_error']==0.
    assert r['member_decision_flips']==r['class_decision_flips']==0
assert len(seen)==54
gates={}
for split in protocol['evaluation']['candidate_gate']['splits_each_must_pass']:
    rows=numeric['C_minus_B'][split]
    mean_changed=float(np.mean([r['changed_main_joint_accuracy_C_minus_B'] for r in rows]))
    mean_f1=float(np.mean([r['membership_f1_C_minus_B'] for r in rows]))
    positive=sum(r['changed_main_joint_accuracy_C_minus_B']>0 for r in rows)
    gates[split]=dict(mean_changed_joint_C_minus_B=mean_changed,mean_membership_f1_C_minus_B=mean_f1,
                      seeds_with_positive_changed_joint_gain=positive,
                      passed=mean_changed>=.05 and mean_f1>=0 and positive>=2)
assert not any(r['passed'] for r in gates.values())
evidence=['results/binding.json','results/launcher_exit_73188.json',
          'review/independent_results_audit.py','review/independent_results_audit_failure_v1.json',
          'review/cpu_forward_precision_diagnostic_v1.py','review/cpu_forward_precision_diagnostic_v1.json',
          'review/independent_results_numeric_v2.py','review/independent_results_numeric_v2_binding.json',
          'review/independent_results_numeric_v2.json','review/cuda_replay_sample.py',
          'review/cuda_replay_source_binding.json','review/cuda_replay_sample.json']
output=dict(schema=1,status='PASS_NUMERIC_AND_SAME_MODE_SAMPLE_WITH_CPU_CROSS_DEVICE_LIMIT',
            reviewer='independent collaboration agent /root/novelty_aurora_limits',
            binding_sha256=expected_binding,protocol_sha256=sha(ROOT/'protocol.json'),
            checked_training_optimizer_updates=9000,optimizer_updates_by_reviewer=0,
            subchecks=dict(full_frozen_source_and_data_signatures='PASS',
                           full_9000_begin_commit_and_paired_sample_order_ledger='PASS',
                           nine_final_strict_reload_full_state_SHA_and_common_initialization='PASS',
                           all_54_cached_split_final_metric_records='PASS: maximum absolute metric difference 0.0',
                           root_same_CUDA_mode_first16_family_replay='PASS: 54 records, max logit/probability error 0, decisions unchanged',
                           original_CPU_cross_device_1e4_absolute_test='FAIL_RETAINED: no waiver, no cross-device numeric identity claim'),
            CPU_cross_device=dict(tolerance=1e-4,tolerance_passed=False,
                                  max_first_family_logit_difference=numeric['CPU_final_forward_max_absolute_error'],
                                  first_family_member_or_class_decision_flips=0,
                                  scope='First family/both views of every split/final, 54 sample records only'),
            CUDA_sample=dict(executed_by='root, not independently rerun by reviewer',
                             independent_review='Script, source binding, all 54 input/checkpoint/cache identity records and output arithmetic inspected',
                             family_evaluations=54*16,graph_view_evaluations=54*16*2,
                             scope='First16 families/both views of every split/final; NOT all cached inference'),
            numeric_audit_scope='All cached arrays scored, 54 split-final metric records; this is full cache arithmetic coverage, not full forward rerun.',
            scientific_gate=gates,candidate_qualified=False,
            scientific_outcome='Extra pair objective failed preregistered changed-main ownership gate; modest membership F1 gain does not establish solved routing, new method, real auroral F1, or transfer.',
            evidence_sha256={p:sha(ROOT/p) for p in evidence},finalizer_sha256=sha(Path(__file__)),
            preserved_history='Frozen v1 audit, its failure receipt and CPU precision diagnostic remain intact; v2 separates arithmetic acceptance from the retained CPU failure.',
            exclusions=['No new training, model inference or GPU execution in this finalizer.',
                        'No author source, frozen acceptance, annotations, checkpoint, cache or original metric modified.',
                        'No visual/export audit is performed or claimed by this reviewer.',
                        'No claim that ideal polyline token performance is real auroral localization F1.'])
dest=ROOT/'review/independent_postrun_acceptance.json';assert not dest.exists()
dest.write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(status=output['status'],candidate_qualified=False,gates=gates,
                     path=str(dest),sha256=sha(dest)),indent=2))
