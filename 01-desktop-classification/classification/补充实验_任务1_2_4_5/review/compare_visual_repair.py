"""Read-only comparison of the two report renders; no experiment reruns."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURRENT = ROOT / 'reports'
BEFORE = ROOT / 'reports_before_visual_repair_20261016_100216'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old = read(BEFORE / 'figure_audit.json')
    new = read(CURRENT / 'figure_audit.json')
    status = read(CURRENT / 'report_status.json')
    errors = []
    if new['errors'] or status['read_or_render_errors']:
        errors.append('New report has render/read errors')
    if [f['name'] for f in old['figures']] != [f['name'] for f in new['figures']]:
        errors.append('Figure identities/order changed')
    csv_checks = []
    for directory in ('tables', 'figure_source_data'):
        before_paths = {p.relative_to(BEFORE).as_posix() for p in (BEFORE/directory).glob('*.csv')}
        after_paths = {p.relative_to(CURRENT).as_posix() for p in (CURRENT/directory).glob('*.csv')}
        if before_paths != after_paths:
            errors.append('CSV inventory changed: ' + directory)
        for name in sorted(before_paths & after_paths):
            first, second = sha(BEFORE/name), sha(CURRENT/name)
            csv_checks.append({'path': name, 'before_sha256': first, 'after_sha256': second, 'identical': first == second})
            if first != second:
                errors.append('Source data CSV changed: ' + name)
    figures = []
    for index, figure in enumerate(new['figures']):
        paths = [figure['preview']] + [p for p in figure['files'] if p.endswith('.png')]
        comparisons = []
        for value in paths:
            path = Path(value)
            relative = path.relative_to(CURRENT)
            first, second = sha(BEFORE/relative), sha(path)
            comparisons.append({'path': str(path), 'before_sha256': first, 'after_sha256': second, 'changed': first != second})
        figures.append({'index': index, 'name': figure['name'], 'visual_changed': any(p['changed'] for p in comparisons), 'files': comparisons})
    result = {'status': 'passed' if not errors else 'failed', 'errors': errors,
              'scope': 'Source CSV byte identity and actual preview/color/grayscale PNG identity after display-only repair',
              'before_directory': str(BEFORE), 'after_directory': str(CURRENT),
              'csv_checks': csv_checks, 'csv_count': len(csv_checks), 'figures': figures,
              'changed_indices': [f['index'] for f in figures if f['visual_changed']],
              'changed_names': [f['name'] for f in figures if f['visual_changed']],
              'gpu_used': False, 'figures_or_numerical_results_modified': False}
    output = ROOT / 'review/visual_repair_comparison.json'
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'errors', 'csv_count', 'changed_indices', 'changed_names')}, ensure_ascii=True))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
