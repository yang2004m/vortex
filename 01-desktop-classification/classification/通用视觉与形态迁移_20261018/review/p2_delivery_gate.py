"""Final delivery evidence gate. No training, inference, rendering, or source writes.

Run only after the root explicitly declares final delivery evidence ready.
The output is a recommendation; the root owns final_acceptance.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.cwd()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--execute-after-root-ready', action='store_true', required=True)
parser.add_argument('--root-ready-note', required=True)
parser.add_argument('--final-report', required=True)
parser.add_argument('--reproduction-manifest', required=True)
parser.add_argument('--report-review', default='review/p2_delivery_report_review.json')
args = parser.parse_args()
checks, current, issues = [], {}, []

def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT/p

def check(ok, name, detail=None):
    checks.append(dict(name=name, passed=bool(ok), detail=detail))
    if not ok:
        issues.append(dict(item=name, detail=detail))
    return bool(ok)

def fingerprint(value):
    p = path(value).absolute()
    key = str(p)
    if key not in current:
        if not p.is_file():
            current[key] = dict(path=key, exists=False)
        else:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024), b''):
                    h.update(block)
            current[key] = dict(path=key, exists=True, sha256=h.hexdigest(), bytes=p.stat().st_size)
    return current[key]

def read(value):
    p = path(value)
    fingerprint(p)
    try:
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as error:
        check(False, 'read '+str(value), str(error))
        return {}

def item(entry, label):
    if not isinstance(entry,dict) or not entry.get('path') or not entry.get('sha256'):
        check(False,label,'Missing path or SHA256 in file entry')
        return False
    actual = fingerprint(entry['path'])
    ok = actual.get('exists') and actual.get('sha256') == entry.get('sha256')
    if 'bytes' in entry:
        ok = ok and actual.get('bytes') == entry['bytes']
    check(ok, label, str(entry['path']))
    return ok

def entries(rows, label):
    for row in rows:
        item(row,label)

def sha_map(mapping, label):
    entries([dict(path=p,sha256=s) for p,s in mapping.items()],label)

def norm(value):
    return str(path(value).absolute()).lower()

plan = read('review/p2_delivery_plan.json')
for name, digest in plan.get('accepted_receipt_sha256',{}).items():
    item(dict(path='review/'+name,sha256=digest), 'accepted receipt unchanged')
entries(plan.get('preserved_evidence',[]),'preserved original/revision/failure evidence')

binding = read('results/binding.json')
check(fingerprint('results/binding.json').get('sha256') == plan.get('original_binding_sha256'),'original binding SHA')
check(len(binding.get('files',[])) == 5921,'original bound files count')
entries(binding.get('files',[]),'original bound file current SHA')
scope = set()
for folder in ('code','utils','assets','vendor'):
    scope.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo') and '.tmp-' not in p.name)
scope.update((ROOT/'checks').glob('*.py'))
scope.update(ROOT.glob('*.md'))
scope.update(ROOT.glob('*.ps1'))
scope.update((ROOT/'data').glob('*.json'))
check(sorted(str(p.relative_to(ROOT)) for p in scope) == binding.get('frozen_scope_paths'),'original frozen scope set unchanged')

training = read('review/p2_training_audit.json')
training_csv = read('review/p2_training_csv_audit.json')
evaluation = read('review/p2_evaluation_audit.json')
supplement = read('review/p2_evaluation_supplement.json')
for name, receipt, accepted in [('training',training,'PASS_TRAINING_SUBAUDIT'),('training CSV',training_csv,'PASS'),('48 evaluation',evaluation,'PASS'),('evaluation static supplement',supplement,'PASS')]:
    check(receipt.get('status') == accepted,name+' accepted status')
    sha_map(receipt.get('input_sha256',{}), name+' audited input current SHA')
check(evaluation.get('evaluation_json_count') == 48 and evaluation.get('image_records') == 7092,'existing full numeric evaluation coverage')
evaluation_paths = set(norm(p) for p in evaluation.get('input_sha256',{}))
eval_files = sorted((ROOT/'results/evaluation').glob('*.json'))
check(len(eval_files) == 48 and all(norm(p) in evaluation_paths for p in eval_files),'all 48 evaluations covered by accepted receipt')
for arm,row in training.get('arms',{}).items():
    for filename,key in [('final.pt','final_sha256'),('last.pt','last_sha256'),('sample_sequence.json','sequence_sha256')]:
        item(dict(path=f'results/training/screen/{arm}/seed_2026/{filename}',sha256=row[key]),'training audited artifact unchanged')
source5 = sorted((ROOT/'reports/source').glob('*.csv'))
expected_source5 = {'training_runs.csv','training_history.csv','evaluation_summary.csv','per_image_metrics.csv','prediction_boxes.csv'}
check(expected_source5.issubset({p.name for p in source5}),'five original source CSVs present')
original_csv = [ROOT/'reports/source'/name for name in expected_source5]
check(all(norm(p) in evaluation_paths or norm(p) in {norm(x) for x in training_csv.get('input_sha256',{})} for p in original_csv),'five source CSV hashes covered by numeric receipts')

manifest_path = 'review/figures_manifest.json'
manifest = read(manifest_path)
entries([manifest.get('script',{}),manifest.get('extension_binding',{})] if manifest.get('script') and manifest.get('extension_binding') else [],'final figure implementation/binding SHA')
entries(manifest.get('locked_inputs',[]),'final figure locked input SHA')
figures = manifest.get('figures',[])
counts = Counter(f.get('category') for f in figures)
check(len(figures) == len({f.get('id') for f in figures}) == 16,'16 unique logical figures')
check(dict(counts) == {'raw':3,'process':3,'result':3,'flow':1,'case':6},'three classes plus flow/case coverage',dict(counts))
for category in ('raw','process','result','flow','case'):
    questions = {q for f in figures if f.get('category') == category for q in f.get('questions',[])}
    check({'q1','q2'}.issubset(questions),'question coverage '+category)
exports, sources32, expected_png = [], [], {}
for figure in figures:
    rows = figure.get('exports',[])
    exports.extend(rows)
    entries(rows,'final figure export SHA')
    entries(figure.get('source_files',[]),'final figure source SHA')
    extensions = Counter(Path(row['path']).suffix.lower() for row in rows)
    check(extensions == {'.png':2,'.pdf':1,'.svg':1},'four export formats '+figure['id'])
    for ext in ('.csv','.npz'):
        matches = [x for x in figure.get('source_files',[]) if Path(x['path']).suffix.lower()==ext and Path(x['path']).stem==figure['id']]
        check(len(matches)==1,'single source '+ext+' '+figure['id'])
        sources32.extend(matches)
    for mode,key in [('color','color_path'),('grayscale','grayscale_path')]:
        p = figure.get(key,'')
        expected_png[(figure['id'],mode)] = norm(p)
check(len(exports)==64 and len(sources32)==32,'64 exports and 32 CSV/NPZ sources')
extension = read(manifest.get('extension_binding',{}).get('path','review/figures_extension_binding_v3.json'))
entries(extension.get('sources',[]),'final extension bound source SHA')
entries(extension.get('source_csv_npz_expected_unchanged',[]),'repair preserves source CSV/NPZ')
entries(extension.get('unaffected_exports_expected_unchanged',[]),'repair preserves unaffected exports')
entries([extension[k] for k in ('parent_binding','prior_manifest') if k in extension],'repair chain preserved')

visual = read('review/p2_report_visual.json')
cases = read('review/p2_case_visual_review.json')
check(str(visual.get('status','')).lower().startswith('pass'),'latest report visual PASS')
check(cases.get('status')=='PASS','case visual PASS')
report_records, case_records = visual.get('records',[]), cases.get('views',[])
check(len(report_records)==20 and len(case_records)==12,'20 report plus 12 case actual views')
seen = set()
for record in report_records+case_records:
    mode = record.get('mode',record.get('view'))
    key = record.get('id'),mode
    digest = record.get('read_sha256',record.get('sha256'))
    check(key not in seen and expected_png.get(key)==norm(record.get('path','')),'unique current actual visual record',str(key))
    seen.add(key)
    item(dict(path=record.get('path',''),sha256=digest),'actual visual file current SHA')
    real_read = record.get('actual_image_read') is True if record in report_records else 'view_image' in record.get('reviewed_by','')
    check(real_read and str(record.get('status','')).lower().startswith('pass'),'actual read accepted',str(key))
check(seen==set(expected_png),'actual32 views cover all final color/grayscale PNGs')
check(len(visual.get('initial_records',[]))==20 and len(visual.get('recheck_records',[]))>=18,'original20 and at least changed18 actual records retained')
for record in visual.get('initial_records',[]):
    preserved = ROOT/'review/figures_v2_evidence'/Path(record['path']).name
    if not preserved.exists():
        preserved = path(record['path'])
    item(dict(path=str(preserved),sha256=record['read_sha256']),'pre-repair visual files preserved')

artifact = read('review/p2_artifact_audit.json')
check(artifact.get('status')=='PASS' and not artifact.get('failures'),'final export/font audit PASS')
check(artifact.get('figure_manifest_sha256')==fingerprint(manifest_path).get('sha256'),'artifact audit targets final manifest')
check(artifact.get('export_files')==64 and len(artifact.get('actual_pdf_inspections',[]))==16,'font and strict export coverage')
entries(artifact.get('checked_files',[]),'artifact checked input/export current SHA')
pdf_ids = set()
for record in artifact.get('actual_pdf_inspections',[]):
    pdf_ids.add(record.get('id'))
    item(record,'actual inspected PDF current SHA')
    item(dict(path=record['log'],sha256=record['log_sha256']),'actual pdffonts log unchanged')
    text = path(record['log']).read_text(encoding='utf-8',errors='replace') if path(record['log']).is_file() else ''
    check(record.get('returncode')==0 and record.get('accepted_embedded_truetype') is True and bool(record.get('actual_font_rows')) and all(row in text for row in record.get('actual_font_rows',[])),'actual embedded TrueType font rows',record.get('id'))
check(pdf_ids=={f['id'] for f in figures},'all16 final PDFs actually inspected')
commands = artifact.get('strict_skill_commands',[])
check(len(commands)==2 and all(row.get('exitcode')==0 and '--strict' in row.get('command',[]) for row in commands),'both strict audits exit0')
for record in commands:
    item(dict(path=record['log'],sha256=record['log_sha256']),'strict audit log unchanged')

selection = read('results/selection.json')
confirmation = read('review/confirmation_decision.json')
check(selection.get('qualified') is False and selection.get('numerical_thresholds_pass') is False and selection.get('confirmation_launched') is False,'unqualified selection preserved; no confirmation')
check(confirmation.get('status')=='not_qualified_no_confirmation' and confirmation.get('confirmation_launched') is False and confirmation.get('completed_training_steps')==6000,'no confirmation or extra training')
check(selection.get('absolute_f1_gain')==evaluation.get('numerical_decision',{}).get('absolute_f1_gain')==confirmation.get('absolute_f1_gain'),'selection gain unchanged')
check(not list((ROOT/'results/training').glob('confirmation/**/final.pt')),'no confirmation checkpoints')

report_review = read(args.report_review)
check(report_review.get('status')=='PASS' and report_review.get('independent_of_author') is True,'independent final report reading PASS')
item(report_review.get('final_report',dict(path=args.final_report,sha256=None)),'manually reviewed final report current SHA')
check(norm(report_review.get('final_report',{}).get('path',''))==norm(args.final_report),'review targets delivered report')
claims = report_review.get('checked_claims',{})
required_claims = ['tables_match_original_evaluations','single_seed_scope_clear','no_real_transfer_improvement_claim','no_confirmation_and_gain_threshold_clear','eligible_vs_actual_exposure_clear','frozen_encoder_and_synthetic_supervision_clear','historical_diagnostics_and_no_random_baseline_limits_clear']
check(all(claims.get(key) is True for key in required_claims),'all final narrative/numeric scope checks',required_claims)
final_tables = report_review.get('final_tables',[])
check(bool(final_tables),'new final report source tables independently reviewed')
entries(final_tables,'final report table current SHA')

final_report_status = read('reports/final_report_status.json')
check(final_report_status.get('read_or_render_errors')==[] and final_report_status.get('is_final_acceptance') is False,'final report status is an error-free report, not premature acceptance')
item(final_report_status.get('report',{}),'final report status targets current report')
check(norm(final_report_status.get('report',{}).get('path',''))==norm(args.final_report),'final report status path matches delivered report')
entries(final_report_status.get('inputs',[]),'final report input SHA')

reproduction = read(args.reproduction_manifest)
repro_files = reproduction.get('files',[])
entries(repro_files,'reproduction manifest current SHA')
repro_paths = {norm(row['path']) for row in repro_files}
required_paths = ['results/binding.json','protocol.json','review/environment.json','results/screen_model_lock.json','reports/final_report_status.json','review/figures_manifest.json','review/p2_report_visual.json','review/p2_case_visual_review.json','review/p2_artifact_audit.json',args.final_report,args.report_review]
required_paths += ['review/'+name for name in plan.get('accepted_receipt_sha256',{})]
required_paths += [str(p) for p in eval_files+original_csv]
required_paths += [row['path'] for row in exports+sources32+final_tables]
required_paths += [f'results/training/screen/{arm}/seed_2026/final.pt' for arm in ('G0A0','G1A0','G0A1','G1A1')]
required_paths += [manifest['script']['path'],manifest['extension_binding']['path']]
required_paths += [row['log'] for row in artifact.get('actual_pdf_inspections',[])+artifact.get('strict_skill_commands',[])]
missing = sorted({str(p) for p in required_paths if norm(p) not in repro_paths})
check(not missing,'reproduction manifest covers all delivery dependencies',missing)
check(bool(reproduction.get('commands')) and bool(reproduction.get('environment')),'reproduction commands and environment present')
check(reproduction.get('frozen_binding',{}).get('sha256')==plan.get('original_binding_sha256'),'reproduction original input binding reference')

fingerprint(Path(__file__))
snapshot = dict(created_utc=datetime.now(timezone.utc).isoformat(),files=sorted(current.values(),key=lambda row:row['path']),count=len(current))
snapshot_path = ROOT/'review/p2_delivery_current_sha256.json'
snapshot_path.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
output = dict(status='NOT_READY_FOR_FINAL_ACCEPTANCE' if issues else 'PASS_READY_FOR_FINAL_ACCEPTANCE',
    gate='independent_final_delivery_readiness',created_utc=datetime.now(timezone.utc).isoformat(),
    scope='Current-SHA and existing independent evidence gate only; no retraining, no 7092-record re-evaluation, no figure authoring, no final_acceptance write.',
    root_ready_note=args.root_ready_note,command=[sys.executable,'-B','review/p2_delivery_gate.py']+sys.argv[1:],
    script_sha256=fingerprint(Path(__file__)).get('sha256'),training_subaudit_status=training.get('status'),evaluation_subaudit_status=evaluation.get('status'),
    original_bound_files=len(binding.get('files',[])),evaluation_json_count=len(eval_files),logical_figure_count=len(figures),export_file_count=len(exports),source_csv_npz_count=len(sources32),actual_color_grayscale_records=len(report_records)+len(case_records),
    current_sha_snapshot=dict(path=str(snapshot_path),sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),entries=snapshot['count']),
    checks=checks,missing_or_inconsistent_delivery_items=issues,final_acceptance_written=False)
(ROOT/'review/p2_delivery_gate.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(ROOT/'review/p2_delivery_gate.md').write_text('# Independent final delivery gate\n\n'+output['status']+'\n\n'+output['scope']+'\n\n'+('\n'.join('- '+row['item']+': '+str(row['detail']) for row in issues) if issues else 'All listed delivery evidence checks passed; root must make the final acceptance decision.')+'\n',encoding='utf-8')
print(json.dumps({k:output[k] for k in ('status','original_bound_files','evaluation_json_count','logical_figure_count','export_file_count','source_csv_npz_count','actual_color_grayscale_records','missing_or_inconsistent_delivery_items')},ensure_ascii=True))
sys.exit(1 if issues else 0)
