"""Bind actual visual reviews to current image hashes before final acceptance."""
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / 'reports'
REVIEW = ROOT / 'review'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_records(node):
    if isinstance(node, dict):
        if isinstance(node.get('path'), str) and isinstance(node.get('sha256'), str):
            yield node
        for value in node.values():
            yield from image_records(value)
    elif isinstance(node, list):
        for value in node:
            yield from image_records(value)


def checks(figure):
    for key in ('eight_item_checks', 'checklist', 'eight_checks', 'checks'):
        if key in figure:
            return figure[key]
    return []


def main():
    names = ['final_visual_ablation.json', 'final_visual_reporting.json', 'final_visual_eval.json',
             'final_visual_difficulty_classification.json', 'final_visual_complexity.json',
             'final_visual_ablation_round2.json', 'final_visual_reporting_round2_root.json', 'final_visual_eval_round2.json']
    documents = [(REVIEW/name, read(REVIEW/name)) for name in names]
    manifest = read(REPORT/'figure_audit.json')
    errors, records = [], []
    for index, figure in enumerate(manifest['figures']):
        preview = figure['preview']
        grayscale = next(p for p in figure['files'] if p.endswith('_grayscale.png'))
        current_hashes = {p: sha(p) for p in (preview, grayscale)}
        candidates = []
        for path, document in documents:
            for review in document.get('figures', []):
                if review.get('name') != figure['name'] or review.get('status') not in ('passed', 'pass'):
                    continue
                review_checks = checks(review)
                values = list(review_checks.values()) if isinstance(review_checks, dict) else review_checks
                if len(values) != 8 or any(isinstance(c, dict) and
                    (c.get('passed') is False or c.get('status') in ('failed', 'fail')) for c in values):
                    continue
                viewed = {r['path']: r['sha256'] for r in image_records(review)}
                if all(viewed.get(p) == expected for p, expected in current_hashes.items()):
                    candidates.append((path, document, review))
        if not candidates:
            errors.append('No passed actual color/grayscale review matching current hashes: '+figure['name'])
            continue
        path, document, evidence = candidates[-1]
        records.append({'name': figure['name'], 'manifest_index': index, 'status': 'passed',
                        'reviewer': document.get('reviewer'), 'evidence_path': str(path), 'evidence_sha256': sha(path),
                        'viewed_images': [{'path': p, 'sha256': h} for p, h in current_hashes.items()],
                        'eight_checks': checks(evidence),
                        'carry_forward_reason': 'Previously viewed pixels are byte-identical' if 'round2' not in path.name else 'Actual second-round inspection of repaired render'})
    result = {'status': 'passed' if not errors else 'failed', 'errors': errors,
              'reviewed_at_asia_shanghai': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'reporting_source_sha256': sha(ROOT/'code/report_results.py'),
              'method': 'Actual color and grayscale image inspection, eight items per figure; hash-bound carry-forward only for unchanged PNGs',
              'figure_count': len(records), 'current_image_count': len(records)*2, 'figures': records,
              'first_round_issue_count': 17, 'repair_rounds': 2,
              'source_csv_preservation': str(REVIEW/'visual_repair_comparison.json'),
              'historical_review_files': [{'path': str(path), 'sha256': sha(path)} for path, _ in documents]}
    write(REPORT/'visual_review.json', result)
    if errors:
        print(json.dumps({'status': 'failed', 'errors': errors}, ensure_ascii=True))
        return 1
    for figure in manifest['figures']:
        figure['ai_visual_review'] = 'passed'
        figure['visual_review_record'] = str(REPORT/'visual_review.json')
        single = REPORT/'figure_audits'/f"{figure['name']}.json"
        if single.exists():
            entry = read(single)
            entry['ai_visual_review'] = 'passed'
            entry['visual_review_record'] = str(REPORT/'visual_review.json')
            write(single, entry)
    manifest['review_status'] = 'passed'
    manifest['visual_review_required'] = True
    manifest['visual_review_completed'] = True
    write(REPORT/'figure_audit.json', manifest)
    status = read(REPORT/'report_status.json')
    status['visual_qa'] = 'passed'
    status['visual_review_record'] = str(REPORT/'visual_review.json')
    write(REPORT/'report_status.json', status)
    print(json.dumps({'status': 'passed', 'figures': len(records), 'images': len(records)*2}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
