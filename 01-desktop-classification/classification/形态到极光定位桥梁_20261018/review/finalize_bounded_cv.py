"""Finalize only the completed, bounded CV experiment; never claim research success."""
from pathlib import Path
import datetime
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def bound(path):
    path = Path(path)
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def write(name, value):
    p=ROOT/name
    p.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')


def main():
    cv=read('results/legacy39_cv/status.json')
    numeric=read('review/cv_result_audit.json')
    artifacts=read('review/cv_artifact_audit.json')
    visual=read('review/cv_visual_review.json')
    mechanism=read('review/mechanism_result_audit.json')
    interpretation=read('review/report_interpretation_review.json')
    assert cv['state']=='complete' and cv['completed_optimizer_updates']==10800
    for d in (numeric,artifacts,visual,mechanism,interpretation):
        assert d['status']=='PASS', 'Final receipt requires every actual audit to PASS'
    assert numeric['coverage']['strict_final_cpu_reloads']==18 and numeric['coverage']['oof_rows']==234
    assert artifacts['actual_views']==12 and len(visual['views'])==12 and len(artifacts['fonts'])==6
    # The independent audit already hashed these large checkpoints. Check that
    # their file identity/size/mtime has not changed since that complete audit.
    for f in numeric['checked_files']:
        s=Path(f['path']).stat()
        assert s.st_size==f['bytes'] and s.st_mtime_ns==f['mtime_ns'], 'Audited input modified'
    manifest=read('review/cv_figure_manifest.json')
    for f in manifest['outputs']+manifest['sources']+artifacts['exports']:
        assert sha(f['path'])==f['sha256'], 'Report/export source modified'
    for f in visual['views']:
        assert f['actual_view_image'] and sha(f['path'])==f['sha256']
    for f in artifacts['fonts']:
        assert f['actual_pdffonts'] and f['status']=='PASS'
        assert sha(f['stdout_log'])==f['stdout_log_sha256']
    fixed=read('results/mechanism_diagnostic/v2/summary.json')
    assert fixed['status']=='complete' and fixed['records']==702 and fixed['models']==18
    assert fixed['normal_reproduction_all_passed'] and fixed['optimizer_updates']==0
    for f in read('results/mechanism_diagnostic/v2/complete.json')['files']:
        assert sha(f['path'])==f['sha256'], 'Mechanism export changed'
    assert read('review/bootstrap_result.json')['status']=='complete'
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    paths=[ROOT/'protocol.json',ROOT/'protocol_cv.json',ROOT/'source_binding.json',
           ROOT/'data/legacy39.json',ROOT/'review/legacy39_authorization.json',
           ROOT/'results/legacy39_cv/binding.json',ROOT/'results/legacy39_cv/summary.json',
           ROOT/'results/legacy39_cv/oof_source.csv',ROOT/'results/legacy39_cv/seed_metrics.csv',
           ROOT/'results/legacy39_cv/fold_metrics.csv']
    paths += list((ROOT/'code').glob('*.py')) + list((ROOT/'snapshots').glob('*.py'))
    paths += [p for p in (ROOT/'review').glob('*') if p.is_file() and p.suffix in ('.py','.json','.csv','.txt')
              and p.name not in ('final_acceptance.json','milestones.json')]
    paths += list((ROOT/'reports').glob('*.md')) + [Path(r['path']) for r in manifest['outputs']]
    unique={str(p):p for p in paths}
    reproduction=dict(schema_version=1,created_utc=now,scope='Bounded historical39 internal date-group CV and fixed-weight diagnostics',
        interpreter='D:/CodexEnvs/classification/python.exe',working_directory=str(ROOT),
        commands={'verify_frozen_cv':'python -B code/legacy39_cv.py --check --device cpu',
                  'original_training_DO_NOT_RESTART_COMPLETED':'python -B code/legacy39_cv.py --run --device cuda',
                  'independent_numeric_audit':'python -B review/audit_cv_results.py (external read-only Windows path access required)',
                  'bootstrap':'python -B review/bootstrap_oof.py --run',
                  'descriptive_errors':'python -B review/analyze_cv_errors.py --run',
                  'fixed_weight_diagnostic':'python -B review/mechanism_diagnostic_v2.py --run --device cuda --attempt-id v2 (external read-only process visibility required)',
                  'render':'python -B review/render_cv_report.py --run',
                  'export_audit':'python -B review/audit_cv_artifacts.py'},
        files=[bound(p) for p in sorted(unique.values(),key=str)],
        audited_training_files=numeric['checked_files'],
        limitations=['Original39 historically inspected; date groups are not confirmed independent events',
                     'All39 positive; deployment negative false alarms not assessed',
                     'Same fixed source per arm across three fine-tuning seeds',
                     'No synthetic-pretraining versus real-only causal contrast',
                     'Normal/zero/permutation functional sensitivity is not physical causal evidence',
                     'WDDM desktop applications can useGPU; no absolute GPU exclusivity claim'])
    write('results/reproduction_manifest.json',reproduction)
    receipts=['review/cv_result_audit.json','review/cv_artifact_audit.json','review/cv_visual_review.json',
              'review/mechanism_result_audit.json','review/report_interpretation_review.json',
              'review/bootstrap_result.json','results/reproduction_manifest.json']
    acceptance=dict(schema_version=1,status='complete',accepted_utc=now,
        scope='Only this bounded18-run historical39 CV plus fixed-weight diagnostic/report delivery',
        research_goal_achieved=False,geometry_f1_improvement_supported=False,
        deadline_local='2026-10-19T09:00:00+08:00',deadline_met=False,
        actual_checks=dict(arm_runs=18,total_optimizer_updates=10800,oof_records=234,provided_images=39,
                          provided_boxes=45,strict_cpu_reloads=18,mechanism_records=702,
                          logical_figures=6,actual_color_grayscale_views=12,actual_pdffonts_checks=6),
        evidence=[bound(ROOT/p) for p in receipts],
        outstanding_research=['48 new candidate images still need named human review; never treat unreviewed as negative',
                              'No verified new-event/external or target-negative validation',
                              'No evidence that extra geometry pretraining improves F1',
                              'Future method/threshold/label changes require a separate versioned experiment, not reuse as blind test'],
        preserved_failures=['review/cv_result_audit_sandbox_permission_failure.json',
                            'review/cv_artifact_audit_original_count_failure.json',
                            'review/audit_cv_artifacts_original_encoding_failure.py',
                            'results/errors (original mechanism failures)'])
    write('review/final_acceptance.json',acceptance)
    status=read('results/project_status.json')
    status.update(state='bounded_cv_complete',updated_utc=now,research_goal_achieved=False,
                  acceptance=bound(ROOT/'review/final_acceptance.json'),training_running=False,
                  next_action='Human review of separate48-image queue and a new versioned transfer protocol')
    write('results/project_status.json',status)
    milestones=read('review/milestones.json')
    milestones['reported']['independent_results_audit']={'completed_utc':numeric['audited_utc'],'status':'PASS'}
    milestones['reported']['mechanism_diagnostic']={'completed_utc':now,'records':702,'status':'PASS'}
    milestones['pending']=[]
    milestones['final_delivery_prepared_utc']=now
    milestones['deadline_met']=False
    write('review/milestones.json',milestones)
    print(json.dumps({'status':'complete','scope':acceptance['scope'],'research_goal_achieved':False,
                      'deadline_met':False,'reproduction_files':len(reproduction['files'])}))


if __name__=='__main__':
    main()
