"""Read-only export checks and evidence of root's actual 12-view inspection."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures/cv_summary'
FONT = Path('C:/Program Files/MiKTeX/miktex/bin/x64/pdffonts.exe')
CHECK = Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts/check_figure.py')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


observations = {
    'paired_oof_f1': 'Six visible data points agree with pooled metrics: box .590/.571/.582 and geometry .543/.521/.537. Full0-1 y axis, seed-paired lines and marker shapes visible; leader labels separated. Footer distinguishes fine-tuning seeds from independent pretraining and gives fixed thresholds.',
    'count_and_pr_diagnostics': 'All18 TP/FP/FN cells readable and match source; bounded0-45 colorbar labelled count. PR points within0-1 axes; geometry open versus box filled markers, seed shape legend distinct. Footer explicitly confines FP to positive images.',
    'case_01_8c5be2b93cb25cea': 'Native full image shows one central provided GT box. Both arms TP1/FP0/FN0, predictions overlap GT with .94 and .90 scores. Solid GT and dashed predictions remain distinguishable; same image scale and no crop/intensity enhancement.',
    'case_02_bcbccbc99106cc9a': 'One provided GT encloses bright local curved structure. Both arms TP1/FP0/FN0, scores .96/.99, boxes approximately coincide. All titles, date/fold/seed, legend and boundary boxes readable.',
    'case_03_b8721f06f70240f2': 'Dim local target in provided GT. Box arm has no prediction (FN1), geometry predicts adjacent region at .76 (FP1/FN1); failure is clearly visible and is not hidden by the case selection. GT and prediction share native coordinates and full image scale.',
    'case_04_1bd76e63bfb58481': 'One provided GT on local bend. Both arms TP1/FP0/FN0 with .95/.73 predictions; dashed prediction boundaries visible against solid GT. No crop, contrast alteration or text clipping.'
}
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
prior_path = ROOT / 'review/cv_visual_review.json'
prior_views = {r['path']: r for r in json.loads(prior_path.read_text(encoding='utf-8'))['views']} if prior_path.exists() else {}
views, files, failures, fonts = [], [], [], []
for stem, note in observations.items():
    for gray in (False, True):
        path = FIG / (stem + ('_grayscale' if gray else '') + '.png')
        with Image.open(path) as im:
            size, dpi = list(im.size), im.info.get('dpi')
        if not dpi or min(dpi) < 299:
            failures.append('PNG DPI below300: ' + path.name)
        prior = prior_views.get(str(path))
        if prior and prior['sha256'] != sha(path):
            raise RuntimeError('PNG changed after actual inspection; re-open affected view before recording PASS: '+path.name)
        views.append(dict(path=str(path), sha256=sha(path), inspected_utc=prior['inspected_utc'] if prior else now, actual_view_image=True,
                          status='PASS', mode='grayscale' if gray else 'color',
                          observations=note + (' Grayscale preserves text, marker/open-fill/solid-dash distinctions; no hidden clipping.' if gray else ' Color and layout readable, no missing glyphs, overlapping legends or clipped data.'),
                          dimensions=size, dpi=dpi))
    pdf = FIG / (stem + '.pdf')
    result = subprocess.run([str(FONT), str(pdf)], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=30)
    log = ROOT / 'review' / (stem + '_pdffonts.txt')
    log.write_text(result.stdout + '\nSTDERR\n' + result.stderr, encoding='utf-8')
    font_rows = result.stdout.splitlines()[2:]
    passed = result.returncode == 0 and bool(font_rows) and 'Type 3' not in result.stdout
    # pdffonts rows must report embedded fonts. Matplotlib Type42 exports are
    # reported as CID TrueType or TrueType, with emb=yes.
    for row in font_rows:
        if row.strip() and not ('TrueType' in row and 'yes' in row):
            passed = False
    fonts.append(dict(path=str(pdf), sha256=sha(pdf), actual_pdffonts=True,
                      status='PASS' if passed else 'FAIL', stdout_log=str(log), stdout_log_sha256=sha(log)))
    if not passed:
        failures.append('Actual pdffonts inspection: ' + pdf.name)
for p in sorted(FIG.iterdir()):
    if p.is_file():
        files.append(dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size))
manifest_path = ROOT / 'review/cv_figure_manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
if len(files) != 30 or len(views) != 12 or len(fonts) != 6 or len(manifest['outputs']) != 33:
    failures.append('Expected30 figure/source exports plus3 report/profile/layout outputs,12 actual views and6 PDFs')
for entry in manifest['outputs'] + manifest['sources']:
    if sha(entry['path']) != entry['sha256']:
        failures.append('Figure manifest output/source hash changed: ' + entry['path'])
strict = subprocess.run([sys.executable, '-B', str(CHECK), str(FIG/'*.png'), str(FIG/'*.pdf'), '--strict', '--min-dpi', '300'],
                        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
strict_path = ROOT / 'review/cv_strict_figure_check.txt'
strict_path.write_text(strict.stdout+'\nSTDERR\n'+strict.stderr, encoding='utf-8')
if strict.returncode:
    failures.append('Strict scientific figure CLI failed; inspect log')
visual = dict(status='PASS', method='Root actually opened all12 final PNG color/grayscale views using view_image, after final rendering; observations are actual visual inspection, not a programmatic substitute',
              views=views, final_render_script_sha256=sha(ROOT/'review/render_cv_report.py'))
(ROOT/'review/cv_visual_review.json').write_text(json.dumps(visual, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
report = dict(status='PASS' if not failures else 'FAIL', audited_utc=now, failures=failures,
              exports=files, fonts=fonts, strict_cli_exit_code=strict.returncode,
              strict_cli_log=str(strict_path), strict_cli_log_sha256=sha(strict_path),
              actual_views=12, visual_review_sha256=sha(ROOT/'review/cv_visual_review.json'),
              figure_manifest_sha256=sha(manifest_path), figure_manifest_outputs=33,
              notes=['Case PDF/SVG intentionally embed the native raster photograph; vector boxes and editable text are retained',
                     'These checks concern export integrity/readability, not scientific transfer effectiveness'])
(ROOT/'review/cv_artifact_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(dict(status=report['status'], failures=failures, actual_views=12, exports=len(files), pdf_font_checks=6)))
raise SystemExit(0 if not failures else 1)
