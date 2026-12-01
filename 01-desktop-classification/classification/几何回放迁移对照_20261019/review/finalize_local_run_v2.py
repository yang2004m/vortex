"""Freeze a reproducibility inventory after actual numerical and visual checks.

This only records local verification. It deliberately does not issue the
independent-review final acceptance required for an overall research claim.
"""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import replay_experiment as x


def main():
    exit_report=x.read(ROOT/'results/launcher_exit.json')
    assert exit_report['exit_code']==0
    assert not (ROOT/'results/pipeline.lock.json').exists()
    binding=x.verify_binding()
    numeric=x.read(ROOT/'review/result_verification.json')
    assert numeric['status']=='PASS' and numeric['fresh_gpu_reinference']['status']=='PASS'
    assert numeric['fresh_gpu_reinference']['real_oof_images_reinferred']==117
    assert numeric['fresh_gpu_reinference']['synthetic_geometry_images_reinferred']==2304
    assert numeric['formal_updates_performed']==0 and numeric['independent_reviewer'] is False
    exported=x.read(ROOT/'review/export_audit.json');assert exported['status']=='PASS'
    qa=x.read(ROOT/'review/actual_visual_review.json')
    assert qa['status']=='PASS' and qa['actual_views_opened']==14 and len(qa['views'])==14
    actual_paths=set()
    for r in qa['views']:
        x.verify_entry(r['file']);assert r['opened_via']=='view_image' and r['observation'].strip() and r['pass'] is True
        actual_paths.add(r['file']['path'])
    expected={str(p.absolute()) for p in (ROOT/'reports/figures').glob('*.png')}
    assert actual_paths==expected
    for r in exported['all_files']:x.verify_entry(r)
    for name in ('extensions_v1_binding.json','extensions_v2_binding.json','extensions_active_binding.json'):
        for r in x.read(ROOT/'review'/name)['files']:x.verify_entry(r)
    x.verify_entry(x.read(ROOT/'review/figure_repair_binding.json')['file'])
    for r in x.read(ROOT/'review/report_v2_binding.json')['files']:x.verify_entry(r)
    summary=x.read(ROOT/'results/summary.json')
    assert summary['new_formal_updates']==5400 and summary['new_runs']==9 and len(summary['finals'])==9
    assert (ROOT/'reports/本轮结果与分析.md').is_file()
    project=dict(state='bounded_gpu_training_and_local_verification_complete',updated_utc=x.utc_now(),new_formal_optimizer_updates=5400,
                 new_runs=9,controls_reused=9,training_binding_sha256=binding,
                 all_three_finetuning_seed_F1_differences_positive=all(r['replay_minus_control_f1']>0 for r in summary['paired_differences']),
                 independent_new_reviewer_acceptance=False,independent_review_pending=True,overall_research_goal_fully_established=False,
                 scope=x.SCOPE,results_report=str(ROOT/'reports/本轮结果与分析.md'))
    x.atomic_json(ROOT/'results/project_status.json',project)
    x.atomic_json(ROOT/'review/work_status.json',dict(**project,remaining='Independent reviewer acceptance and future genuinely independent data are not supplied by these local checks; no additional automatic training.'))
    acceptance=dict(status='PASS_LOCAL_VERIFICATION',completed_utc=x.utc_now(),formal_training_complete=True,formal_budget_respected=True,
                    numeric_and_fresh_inference_check=x.entry(ROOT/'review/result_verification.json'),actual_visual_check=x.entry(ROOT/'review/actual_visual_review.json'),
                    actual_font_and_file_check=x.entry(ROOT/'review/export_audit.json'),training_binding_sha256=binding,
                    independent_reviewer=False,overall_final_acceptance_issued=False,interpretation='Bounded training and local checks complete; not proof of external-event transfer, geometry causality, or publication sufficiency.')
    x.atomic_json(ROOT/'review/local_acceptance.json',acceptance)
    milestones=x.read(ROOT/'review/milestones.json')
    milestones['milestones']['bounded_local_delivery_prepared']=dict(prepared_utc=x.utc_now(),new_formal_updates=5400,local_checks='PASS',overall_research_final_complete=False)
    milestones['pending']=['independent_reviewer_acceptance','genuinely_independent_real_validation_for_scientific_claim']
    x.atomic_json(ROOT/'review/milestones.json',milestones)
    target=ROOT/'results/reproduction_manifest.json'
    files=[]
    for path in sorted(ROOT.rglob('*'),key=str):
        if path.is_file() and path!=target and '__pycache__' not in path.parts:
            assert '.tmp-' not in path.name,'Uncommitted output remains: '+str(path)
            files.append(x.entry(path))
    x.atomic_json(target,dict(schema_version=1,created_utc=x.utc_now(),root=str(ROOT),files=files,entry_count=len(files),
                  training_binding_sha256=binding,external_dependencies=x.read(ROOT/'results/binding.json')['payload']['dependencies'],
                  commands=dict(train='D:\\CodexEnvs\\classification\\python.exe -B code/replay_experiment.py run',
                                verify='D:\\CodexEnvs\\classification\\python.exe -B review/verify_results_v2.py --gpu',
                                render='D:\\CodexEnvs\\classification\\python.exe -B review/render_report_v3.py',
                                font_and_file_audit='D:\\CodexEnvs\\classification\\python.exe -B review/audit_exports_v1.py'),
                  manifest_excludes_itself=True,formal_updates=5400,synthetic_only_preflight_optimizer_calls=14,
                  control_runs_reused=9,independent_reviewer_acceptance=False,scope=x.SCOPE))
    print(json.dumps(dict(status='PASS_LOCAL_VERIFICATION',reproduction_files=len(files),research_final_acceptance=False),ensure_ascii=False))


if __name__=='__main__':main()
