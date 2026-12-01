"""Write final delivery metadata only after independent numerical and image QA."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / 'reports'
RESULTS = Path(r'D:\CodexExperiments\classification\20261014_tasks1245')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def row_count(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return sum(1 for _ in csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file-audit', type=Path, required=True)
    args = parser.parse_args()
    args.file_audit = args.file_audit.resolve()
    training_path = ROOT/'review/training_completion_audit.json'
    numerical_path = ROOT/'review/three_seed_acceptance_v2_20261016_091303_260003.json'
    visual_path = REPORT/'visual_review.json'
    comparison_path = ROOT/'review/visual_repair_comparison.json'
    training, numerical, visual = read(training_path), read(numerical_path), read(visual_path)
    files, comparison, report_status = read(args.file_audit), read(comparison_path), read(REPORT/'report_status.json')
    assert training['passed'] and len(training['runs']) == 12 and all(r['passed'] for r in training['runs'])
    assert training['expected_epochs_per_run'] == 100 and not training['global_errors']
    assert numerical['status'] == 'passed' and numerical['check_count'] == 1707393 and not numerical['errors']
    assert visual['status'] == 'passed' and visual['figure_count'] == 46 and visual['current_image_count'] == 92 and not visual['errors']
    assert files['status'] == 'passed' and files['figure_count'] == 46 and not files['errors']
    assert comparison['status'] == 'passed' and comparison['csv_count'] == 61 and not comparison['errors']
    assert report_status['visual_qa'] == 'passed' and not report_status['read_or_render_errors']
    for figure in visual['figures']:
        for image in figure['viewed_images']:
            assert sha(image['path']) == image['sha256'], image['path']
    fixed_sources = {
        'code/training.py': 'd4a845dc5bb7b8dc690f194f613ca0bdd4368c9b5836bb8cb50891169a6eeda8',
        'code/training_checks.py': '1987550b7091200bfbbe35d25feecc9be5540a5d1d6a96f14ce185c3a5beaa38',
        'code/report_results.py': '985cde573095c02402e55776c07c9ba89211a017ddabf60abefd669498c7efe0',
        'review/complete_seed_robustness_v2.py': '90412685fcffd0125af412c3457ffd6e1ddcefd184bb0256964adfb8c66056b5',
        'review/validate_three_seed_results_v2.py': '6a7d903ec221201e9bfe7bbc4807222e4f764c7e815ad062dd500af37a209856'}
    for name, expected in fixed_sources.items():
        assert sha(ROOT/name) == expected, name
    extension_path = RESULTS/'extensions/three_seed_robustness_v2/extension_manifest.json'
    extension = read(extension_path)
    for name, expected in extension['source_hashes'].items():
        assert sha(ROOT/name) == expected, name
    for name, expected in extension['project_hashes'].items():
        assert sha(ROOT.parent/name) == expected, name
    for name in ('seed_42_readonly_binding.json', 'seed_2026_binding.json'):
        assert read(extension_path.parent/name)['v2_manifest_sha256'] == sha(extension_path)
    assert sha(RESULTS/'protocol.json') == extension['original_protocol_preserved_sha256']
    assert sha(RESULTS/'extensions/three_seed_robustness/extension_manifest.json') == extension['parent_v1_manifest_sha256']
    source_manifest = read(REPORT/'source_manifest.json')
    assert len(source_manifest['sources']) == 86 and not source_manifest['read_errors']
    for source in source_manifest['sources']:
        assert sha(source['path']) == source['sha256'], source['path']
    expected_rows = {
        'localization_fixed_vortex/summary_metrics.csv': 4,
        'localization_fixed_vortex/per_image_metrics.csv': 156,
        'sensitivity/threshold_grid.csv': 360,
        'sensitivity/threshold_grid_per_image.csv': 14040,
        'robustness/classification_summary.csv': 19,
        'robustness/localization_summary.csv': 76,
        'complexity/complexity_summary.csv': 3,
        'complexity/latency_samples.csv': 300,
        'strong_arc_negative_diagnostic/summary_metrics.csv': 4,
        'strong_arc_negative_diagnostic/per_image_metrics.csv': 160}
    coverage = {}
    for seed in (26, 42, 2026):
        base = RESULTS/'new_models'/f'trained_spatial_channel_seed_{seed}'
        actual = {name: row_count(base/name) for name in expected_rows}
        assert actual == expected_rows, (seed, actual)
        coverage[str(seed)] = actual
    before_md = (ROOT/'reports_before_visual_repair_20261016_100216'/'补充实验报告.md').read_text(encoding='utf-8')
    markdown_path = REPORT/'补充实验报告.md'
    current_md = markdown_path.read_text(encoding='utf-8')
    clean = lambda value: '\n'.join(line for line in value.splitlines() if not line.startswith('生成时间：'))
    assert clean(before_md) == clean(current_md), 'Report text changed beyond generation time during visual repair'
    completed = datetime.now(timezone(timedelta(hours=8))).isoformat()
    proof_paths = [training_path, numerical_path, visual_path, args.file_audit, comparison_path, extension_path,
                   ROOT/'review/final_delivery_scope_review.json']
    result = {'status': 'complete', 'completed_at_asia_shanghai': completed,
              'tasks': {'1': 'complete: four structural arms x3 seeds x100 epochs and frozen inference-map contrasts',
                        '2': 'complete: all three new serial seeds x19 synthetic conditions and exploratory AI scene groups',
                        '3': 'skipped by explicit user instruction',
                        '4': 'complete: threshold/IoU grids and independent training-seed stability',
                        '5': 'complete: parameters, declared counted FLOPs and scoped measured latency'},
              'training_runs': 12, 'epochs_per_run': 100, 'numerical_check_count': 1707393,
              'figures': 46, 'actual_visual_images': 92, 'source_files': 86,
              'color_png_dpi': 600, 'pdf_font_check': 'actual pdffonts, embedded fonts, no Type3',
              'all_source_csvs_preserved_during_visual_repair': 61, 'seed_coverage': coverage,
              'original_split_retained': True, 'leakage_remediation_performed': False,
              'original_model_or_data_modified': False,
              'localization_scope': '39 images/45 boxes, local diagnostic; not original 150-image paper replication',
              'scene_labels': 'AI visual screening, exploratory, not expert annotations',
              'module_ablation_scope': 'Frozen four-map inference contrasts do not establish module-deletion retraining contributions',
              'reporting_source_sha256': fixed_sources['code/report_results.py'],
              'frozen_source_hashes_rechecked': {**extension['source_hashes'], **extension['project_hashes']},
              'proofs': [{'path': str(path), 'sha256': sha(path)} for path in proof_paths],
              'report_markdown_sha256': sha(markdown_path)}
    write(REPORT/'final_acceptance.json', result)
    status = read(ROOT/'process.json')
    status.update(status='complete', finalization_status='all_authorized_tasks_and_report_qa_complete',
                  completed_at=completed, final_report_process_exit_verified=True,
                  final_report_visual_status='passed', final_report_file_font_status='passed',
                  final_acceptance=str(REPORT/'final_acceptance.json'),
                  final_visual_review=str(visual_path), final_file_font_audit=str(args.file_audit))
    write(ROOT/'process.json', status)
    print(json.dumps({'status': 'complete', 'acceptance': str(REPORT/'final_acceptance.json'),
                      'report': str(markdown_path), 'figures': 46}, ensure_ascii=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
