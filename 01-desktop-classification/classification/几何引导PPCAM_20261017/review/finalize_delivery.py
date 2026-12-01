"""Close accepted records without changing frozen code, data, models or evaluations."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def ref(path):
    return dict(path=str(path), sha256=sha(path))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    assert ROOT == Path(r'C:\Users\DeepLearningGroup\Desktop\classification\classification\几何引导PPCAM_20261017')
    final_path = ROOT/'final_acceptance.json'
    assert not final_path.exists(), 'Preserve existing final acceptance'
    checked = {}

    def verify_ref(item):
        path = Path(item['path'])
        if str(path) not in checked:
            checked[str(path)] = sha(path)
        assert checked[str(path)] == item['sha256'], str(path)

    documentation_name = ('p2_final_documentation_acceptance.json'
                          if (ROOT/'review/p2_final_documentation_acceptance.json').exists()
                          else 'p2_delivery_documentation_acceptance.json')
    names = ['p2_training_acceptance.json', 'p2_numeric_acceptance_v2.json',
             'p2_report_actual_visual_qa.json', 'p2_case_actual_visual_qa.json',
             documentation_name, 'file_font_acceptance.json',
             'bilinear_roundoff_investigation_v2.json']
    gates = {name: read(ROOT/'review'/name) for name in names}
    for name, item in gates.items():
        expected = 'PASS_TRAINING_ONLY' if name == 'p2_training_acceptance.json' else 'PASS'
        assert item['status'] == expected, (name, item['status'])
    numeric = gates['p2_numeric_acceptance_v2.json']
    assert numeric['error_count'] == 0 and numeric['counts']['checks'] == 133375
    assert numeric['counts']['finite_array_values'] == 696182400
    assert numeric['counts']['strict_cpu_loads'] == 4
    assert numeric['counts']['images_rehashed'] == 5475
    assert numeric['counts']['map_reconstructions'] == numeric['counts']['assignments_recomputed'] == 1104
    verify_ref(dict(path=numeric['audit_script'], sha256=numeric['audit_script_sha256']))
    report_qa = gates['p2_report_actual_visual_qa.json']
    case_qa = gates['p2_case_actual_visual_qa.json']
    assert report_qa['actual_visual_reads'] == 20 and len(report_qa['entries']) == 10
    assert case_qa['actual_visual_reads'] == 12
    verify_ref(report_qa['figure_manifest'])
    verify_ref(case_qa['manifest'])
    for item in read(ROOT/'reports/figure_manifest.json'):
        for output in item['files']:
            verify_ref(output)
        for field in ['source_csv', 'color_preview', 'grayscale_preview']:
            verify_ref(dict(path=item[field], sha256=item[field+'_sha256']))
    for item in read(ROOT/'results/evaluation/case_plates/manifest.json'):
        verify_ref(item)
        for source in item.get('source_maps', []):
            verify_ref(source)
    font = gates['file_font_acceptance.json']
    assert font['formal_file_count'] == 54 and font['actual_pdf_font_tables'] == 16 and font['type3_fonts'] == 0
    for item in font['files']:
        verify_ref(item)
    skill = read(ROOT/'review/figure_skill_audit.json')
    assert skill['ok'] is True
    file_log = (ROOT/'review/file_skill_audit.log').read_text(encoding='utf-8-sig')
    assert 'FAIL' not in file_log
    doc = gates[documentation_name]
    verify_ref(doc['report'])
    verify_ref(doc['reproduction_manifest'])
    binding = read(ROOT/'results/binding.json')
    assert len(binding['source_sha256']) == 62
    for path, expected in binding['source_sha256'].items():
        verify_ref(dict(path=path, sha256=expected))
    config = read(ROOT/'config.json')
    assert config['seed'] == 2026 and config['epochs'] == 12
    assert config['expected_data_sha256'] == binding['data_sha256']
    reproduction = read(ROOT/'results/复现清单.json')
    assert reproduction['key_parameters'] == config
    assert 'audit_geometry_results_v2.py' in reproduction['read_only_verification_command']
    for item in reproduction['input_files'] + reproduction['checkpoint_files']:
        verify_ref(item)
    exit_check = read(ROOT/'review/final_process_exit_check.json')
    assert exit_check['checked_pids'] == [17356, 46800] and exit_check['processes'] == []
    assert exit_check['method'] == 'external read-only Win32_Process CIM'
    run_statuses = {arm: read(ROOT/'results/training'/arm/'run_status.json') for arm in ['baseline', 'geometry']}
    for arm, status in run_statuses.items():
        assert status['status'] == 'completed' and status['completed_epoch'] == 12
        assert status['best']['strict_reload'] is True and status['final']['strict_reload'] is True
    classification = {x['name']: x for x in rows(ROOT/'results/evaluation/classification_summary.csv')}
    fusion = {x['name']: x for x in rows(ROOT/'results/evaluation/localization_summary.csv')
              if x['map'] == 'M3_PSA_x_SAF' and x['gate'] == 'ungated'}
    assert len(classification) == 3 and len(fusion) == 4
    summary = {}
    for name in ['source', 'baseline_final', 'geometry_final']:
        cls, loc = classification[name], fusion[name]
        assert int(cls['image_count']) == 1095 and int(loc['image_count']) == 39 and int(loc['gt_count']) == 45
        summary[name] = {'classification_accuracy': float(cls['accuracy']), 'classification_f1': float(cls['vortex_f1']),
                         'localization_fusion_ungated': {key: (int(loc[key]) if key in ['tp','fp','fn','prediction_count'] else float(loc[key]))
                                                          for key in ['tp','fp','fn','prediction_count','precision','recall','f1']}}
    assert [summary[x]['localization_fusion_ungated']['tp'] for x in summary] == [4, 5, 4]
    assert [summary[x]['localization_fusion_ungated']['fp'] for x in summary] == [119, 116, 142]
    assert float(fusion['geometry_final']['f1']) < float(fusion['baseline_final']['f1'])

    at = datetime.now(timezone.utc).isoformat()
    visual_path = ROOT/'review/actual_visual_qa_complete.json'
    write(visual_path, dict(status='PASS', at=at, actual_visual_reads=32, logical_report_figures=10,
        logical_case_plates=6, aggregation_of_independent_actual_read_records=True,
        records=[ref(ROOT/'review/p2_report_actual_visual_qa.json'), ref(ROOT/'review/p2_case_actual_visual_qa.json')],
        note='Program checks supplemented actual color/grayscale image reading; they did not replace it.'))
    report_status_path = ROOT/'reports/report_status.json'
    report_status = read(report_status_path)
    assert report_status['read_or_render_errors'] == []
    report_status.update(status='complete', actual_visual_review='PASS', requires_actual_visual_qa=False,
        accepted_at=at, actual_visual_qa=ref(visual_path), final_acceptance=str(final_path),
        final_report=doc['report'], reproduction_manifest=doc['reproduction_manifest'],
        immutable_rendering_snapshot_note='figure_manifest and evaluation/completion retain original rendering-time pending fields; independent actual QA and final_acceptance supersede those snapshots.')
    write(report_status_path, report_status)
    handoff = ROOT/'review/后续检查说明.md'
    text = handoff.read_text(encoding='utf-8-sig')
    text += ('\n\n## 最终交付完成（'+at+'）\n\n'
             '两臂12轮、全部分类/定位/负图/prior_off评估及报告完成。独立数值P2 v2为133,375检查0错，32个正式彩灰视图实际复核通过，54个导出及16份PDF字体验收通过。主融合定位F1：source4.76%、普通微调6.02%、几何微调4.19%，没有观察到改善。\n\n'
             '首次PID17356评估写JSON的PermissionError已完整归档，PID46800按原签名续跑完成；外部只读CIM确认两PID均退出。原日志/failure.json和v1审核失败保留，不要误认为当前仍失败或重启它们。CPU/CUDA插值差异已按冻结确定性CUDA路径逐位复核，未放宽容差/改结果。\n\n'
             '最终凭证为根目录final_acceptance.json；只读数值入口review/audit_geometry_results_v2.py，复现清单results/复现清单.json。figure_manifest及evaluation/completion的pending是原渲染快照，不修改其签名闭环，最终实际QA另存review。旧实验及4380图全量图库不恢复。完成后暂停ppcam-1-2-4-5自动跟进；未经用户新授权不重启训练/调参。\n')
    handoff.write_text(text, encoding='utf-8')
    evidence = [ref(ROOT/'review'/name) for name in names]
    evidence += [ref(ROOT/'review/figure_skill_audit.json'), ref(ROOT/'review/file_skill_audit.log'),
                 ref(visual_path), ref(ROOT/'review/final_process_exit_check.json')]
    acceptance = dict(status='complete', accepted_at=at, scope=config['scope'],
        finalization_script=ref(__file__), independent_gate_evidence=evidence,
        report=doc['report'], reproduction_manifest=doc['reproduction_manifest'],
        report_status=ref(report_status_path), handoff=ref(handoff), source_binding=ref(ROOT/'results/binding.json'),
        frozen_source_signatures_reverified=62, data_sha256=binding['data_sha256'],
        accepted_counts=numeric['counts'], actual_visual_reads=32, formal_files=54, actual_pdf_font_tables=16,
        training_arms=2, epochs_per_arm=12, primary_checkpoint='final12', metrics=summary,
        result_conclusion='No localization improvement observed in this single-seed paired fine-tuning pilot.',
        geometry_minus_baseline_localization_f1_percentage_points=(float(fusion['geometry_final']['f1'])-float(fusion['baseline_final']['f1']))*100,
        limits=['39 images/45 boxes are local diagnosis, not original paper150 or task3 generalization.',
                'Existing4380/1095split preserved; leakage remediation not performed.',
                'No new manual spatial labels or true temporal input.',
                'Automatic ridge targets are noisy priors, not vortex ground truth or proof of shortcut removal.',
                'Negative standalone localization recall/F1 null; best validation checkpoint secondary only.'],
        recovered_historical_failure=ref(ROOT/'review/resume_20261017_0347.json'),
        preserved_v1_numeric_failure=ref(ROOT/'review/p2_numeric_acceptance_v1_failure.json'),
        unchanged_evaluation_output_manifest=ref(ROOT/'results/evaluation/output_manifest.json'),
        unchanged_figure_manifest=ref(ROOT/'reports/figure_manifest.json'),
        original_data_model_and_frozen_runtime_modified=False)
    write(final_path, acceptance)
    final_ref = ref(final_path)
    process = read(ROOT/'process.json')
    process.update(status='complete', final_accepted_at=at, final_acceptance=final_ref, process_exit_check=ref(ROOT/'review/final_process_exit_check.json'))
    write(ROOT/'process.json', process)
    pipeline = read(ROOT/'results/pipeline_status.json')
    pipeline.update(status='complete', final_accepted_at=at, requires_actual_visual_qa=False, final_acceptance=final_ref)
    write(ROOT/'results/pipeline_status.json', pipeline)
    assert read(ROOT/'process.json')['final_acceptance']['sha256'] == sha(final_path)
    assert read(ROOT/'results/pipeline_status.json')['status'] == 'complete'
    print(json.dumps(dict(status='complete', final_acceptance=final_ref, report=doc['report'], metrics=summary), ensure_ascii=False))


if __name__ == '__main__':
    main()
