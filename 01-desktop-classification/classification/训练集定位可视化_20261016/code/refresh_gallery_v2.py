"""After inference and v1 acceptance, repair only the gallery reset control."""
from __future__ import annotations
import argparse
import hashlib
import json
import msvcrt
from pathlib import Path
import tempfile
import time
from gallery_html_v2 import write_gallery

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('D:/CodexExperiments/classification/20261016_train_localization_seed2026')
EXPECTED = {
    ROOT/'code/run_train_localization_gallery.py': 'e4fc7e606c42d41a573a459fd43ad8e8958e30a1dda8148dc5e385c3a4ac5afd',
    ROOT/'code/gallery_html.py': 'a01357189636aa42253cf989c9b0f6fd1086f319130d6c04ca2035e9e42bd94e',
    ROOT/'code/gallery_html_v2.py': '6623ca6b4c8dbc7256c580e2470e3e429489bc9a48744779b3ad48e2118d5545',
}
OLD = 'byId("filters").reset()'
NEW = 'HTMLFormElement.prototype.reset.call(byId("filters"))'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-report', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.audit_report.read_text(encoding='utf-8'))
    if (report.get('status') != 'passed' or report.get('error_count') != 0
            or report.get('summary', {}).get('case_count') != 4380
            or report.get('summary', {}).get('jpeg_panels') != 4380
            or Path(report['output_root']).resolve() != OUTPUT.resolve()
            or report.get('auditor_sha256') != '762275a09b9afafb0d800c6c273ea95703338c93c273150c4a4e5bc453da472c'):
        raise ValueError('Require passed full v1 acceptance report')
    if any(sha(path) != expected for path, expected in EXPECTED.items()):
        raise ValueError('Frozen source mismatch')
    completion = json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))
    status = json.loads((OUTPUT/'run_status.json').read_text(encoding='utf-8'))
    samples = json.loads((OUTPUT/'samples.json').read_text(encoding='utf-8'))
    if completion != status or completion.get('status') != 'complete' or completion.get('integrity') != 'passed' or completion.get('completed') != 4380 or len(samples) != 4380:
        raise ValueError('Inference not fully complete')
    with (OUTPUT/'run.lock').open('r+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        original = (OUTPUT/'index.html').read_bytes()
        original_text = original.decode('utf-8')
        if original_text.count(OLD) != 1 or NEW in original_text:
            raise ValueError('Unexpected v1 HTML')
        review = ROOT/'review'
        review.mkdir(exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        backup = review/f'index_before_reset_fix_{timestamp}.html'
        if backup.exists():
            raise ValueError('Backup already exists')
        backup.write_bytes(original)
        with tempfile.TemporaryDirectory(prefix='gallery_v2_', dir=review) as temporary:
            rendered = write_gallery(Path(temporary), samples, completion)
            updated = rendered.read_bytes()
            if updated.decode('utf-8') != original_text.replace(OLD, NEW):
                raise ValueError('v2 renderer would change more than the reset method')
        if (OUTPUT/'index.html').read_bytes() != original:
            raise ValueError('HTML changed during presentation update')
        destination = OUTPUT/'index.html.v2.tmp'
        destination.write_bytes(updated)
        destination.replace(OUTPUT/'index.html')
        binding = {
            'status': 'passed', 'scope': 'HTML reset method only; inference and numeric outputs unchanged',
            'v1_backup': str(backup), 'v1_html_sha256': sha(backup),
            'v2_html_sha256': sha(OUTPUT/'index.html'),
            'source_sha256': {str(path): sha(path) for path in EXPECTED},
            'samples_sha256': sha(OUTPUT/'samples.json'),
            'completion_sha256': sha(OUTPUT/'completion.json'),
            'full_v1_audit': str(args.audit_report.resolve()),
            'full_v1_audit_sha256': sha(args.audit_report),
            'comparison': 'exact full HTML equality except one reset expression',
        }
        path = review/f'gallery_v2_presentation_binding_{timestamp}.json'
        path.write_text(json.dumps(binding, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'status':'passed', 'binding':str(path), 'v2_html_sha256':binding['v2_html_sha256']}), flush=True)

if __name__ == '__main__':
    main()
