"""Create or read-only verify final delivery inventory; never train/render.

Both modes use required_paths(). Current outputs/audits must match current
bytes. Historical transformation inputs resolve only through verified archives.
This helper never writes final_acceptance or claims the independent final gate.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'review'
OUTPUT = ROOT / 'results/复现清单.json'
MANIFEST = ROOT / 'reports/figure_manifest.json'
SOURCES = ROOT / 'reports/report_source_manifest.json'
REPORT = ROOT / 'reports/空间形态方案对照报告.md'
BUILDER = Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\references\roles\编程手\scripts\repro_manifest.py')
EXPECTED_BINDING = '8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33'
EXPECTED_P1 = '7804c9e86730ddfe0b46138f651504e45fcd2cac9319c2382557c659f225f6cc'
EXPECTED_SELECTION = '4070c6216426e7c41ededc3c90fa9a33fc9809be5ec923443fcd7b86748bef86'
BASE_REPORT = '97e5773a852f85ff2dda5747265213bf464bb97c6b89feb7efdcae1ae2ed37c8'
NUMERIC = ('p2_training_audit.json', 'p2_cache_audit.json')
VISUAL = ('p2_report_visual_review.json', 'p2_case_visual_review.json')
CHECKS = {'glyphs', 'cropping', 'text_overlap', 'panel_alignment', 'panel_spacing',
          'color_or_grayscale', 'data_coverage', 'cross_panel_scales'}
CATEGORIES = dict(raw=3, process=3, result=3, flow=1, case=6)
REPAIRS = ('fix_figure_margins_v1', 'fix_zero_markers_v2', 'fix_ce_range_v3')
TARGETS = ({'process_q1_validation_trajectory', 'process_q1_training_ce'},
           {'result_q1_internal_confirmation', 'result_q1_four_maps', 'process_q1_fixed_strength'},
           {'process_q1_training_ce'})


class DeliveryError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise DeliveryError(message)


def canonical(path):
    return str(Path(path).resolve())


def forbidden(path):
    path = Path(path).resolve()
    if path == OUTPUT.resolve() or path == (REVIEW / 'final_acceptance.json').resolve():
        return True
    return (path.parent == REVIEW.resolve() and path.suffix.lower() in {'.json', '.md', '.log', '.txt'}
            and path.name.casefold().startswith(('p2_delivery_gate', 'final_delivery_gate', 'final_gate', 'final_acceptance')))


def sha(path):
    path = Path(path)
    require(path.is_file(), 'Missing required file: ' + str(path))
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def row(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def hash_record(record, label, archives=None):
    require(isinstance(record, dict) and isinstance(record.get('path'), str)
            and re.fullmatch('[0-9a-f]{64}', str(record.get('sha256'))), 'Invalid path/SHA: ' + label)
    path, digest = Path(record['path']).resolve(), record['sha256']
    if path.is_file() and sha(path) == digest:
        return path
    require(archives is not None, 'Current file SHA differs: ' + label + ': ' + str(path))
    copies = archives.get((str(path), digest), [])
    require(bool(copies) and all(sha(copy) == digest for copy in copies),
            'Historical bytes lack a verified immutable archive: ' + label + ': ' + str(path))
    return Path(copies[0])


def record_list(records, label, archives=None, nonempty=True):
    require(isinstance(records, list) and (bool(records) or not nonempty), 'Missing records: ' + label)
    require(all(isinstance(item, dict) and 'path' in item for item in records), 'Bad records: ' + label)
    keys = [canonical(item['path']) for item in records]
    require(len(keys) == len(set(keys)), 'Duplicate record paths: ' + label)
    return [hash_record(item, label, archives) for item in records]


def evidence_map(mapping, label, record_values=False):
    require(isinstance(mapping, dict) and bool(mapping), 'Empty evidence map: ' + label)
    keys = [canonical(path) for path in mapping]
    require(len(keys) == len(set(keys)), 'Duplicate canonical evidence paths: ' + label)
    for path, expected in mapping.items():
        record = dict(path=path, **expected) if record_values else dict(path=path, sha256=expected)
        hash_record(record, label)
        if record_values and 'bytes' in record:
            require(Path(path).stat().st_size == record['bytes'], 'Evidence size differs: ' + path)
    return mapping


def trusted_archive_manifests():
    required = [REVIEW / (name + '_archive/archive_manifest.json') for name in REPAIRS]
    required += [REVIEW / 'final_delivery_archive/archive_manifest.json',
                 REVIEW / 'final_delivery_archive/pre_finalization_artifact/snapshot_manifest.json']
    return tuple(Path(path).resolve() for path in required)


def archive_manifests():
    # Discovery covers every manifest in inventory; it never grants an
    # additional archive authority to legitimize historical evidence.
    found = list(REVIEW.rglob('archive_manifest.json')) + list(REVIEW.rglob('snapshot_manifest.json'))
    return tuple(sorted({Path(path).resolve() for path in [*trusted_archive_manifests(), *found]}, key=str))


def verified_archives():
    indexed = {}
    for path in trusted_archive_manifests():
        value = read(path)
        require(value.get('status') in {'verified_copy', 'immutable_verified_copy'}, 'Archive not verified: ' + str(path))
        entries = value.get('entries', value.get('files'))
        require(isinstance(entries, list) and bool(entries), 'Empty archive manifest: ' + str(path))
        originals, destinations = set(), set()
        for item in entries:
            original = canonical(item.get('original_absolute_path', item.get('original_path')))
            destination = Path(item.get('archive_absolute_path', item.get('archive_path', item.get('snapshot_path')))).resolve()
            require(destination.is_relative_to(path.parent.resolve()), 'Archive entry escapes its directory')
            require(original not in originals and str(destination) not in destinations, 'Duplicate archive entries: ' + str(path))
            originals.add(original); destinations.add(str(destination))
            require(sha(destination) == item['sha256'], 'Archived bytes changed: ' + str(destination))
            indexed.setdefault((original, item['sha256']), []).append(str(destination))
    return indexed


def required_paths(figures=None, training=None, artifact=None, update=None):
    """One canonical complete path set, shared by --create and --check.

    Shared figure sources are registered once; duplicate inventory entries,
    missing required paths and self/final-gate references are always refused.
    Missing v3/finalization/font/actual-view evidence fails closed.
    """
    figures = figures if figures is not None else read(MANIFEST)
    training = training if training is not None else read(REVIEW / NUMERIC[0])
    artifact = artifact if artifact is not None else read(REVIEW / 'p2_artifact_audit.json')
    update = update if update is not None else read(REVIEW / 'final_delivery_update.json')
    paths = {}
    def add(path):
        path = Path(path).resolve()
        require(not forbidden(path), 'Self/final-gate reference in inventory: ' + str(path))
        require(path.is_file(), 'Missing required inventory path: ' + str(path))
        paths[str(path)] = path
    for name in ('config.json', 'launch.json', 'process.json', 'results/binding.json', 'results/selection.json',
                 'results/pipeline_status.json', 'results/training_summary.json', 'results/screen_summary.json',
                 'results/confirmation_summary.json', 'results/mechanism_summary.json', 'results/input_manifest.csv',
                 'reports/figure_manifest.json', 'reports/report_source_manifest.json',
                 'reports/空间形态方案对照报告.md', 'reports/data_profile.json',
                 'reports/figure_contracts.json', 'reports/figure_contracts.md'):
        add(ROOT / name)
    for name in (*NUMERIC, *VISUAL, 'p1_acceptance.json', 'finalize_delivery.py', 'final_delivery_update.json',
                 'p2_artifact_audit.py', 'p2_artifact_audit.json', 'p2_check_figure.log', 'p2_figure_audit.log',
                 'p2_training_audit.py', 'p2_training_audit.log', 'p2_cache_audit.py', 'p2_cache_audit.log',
                 'p2_cache_acceptance.py', 'p2_cache_acceptance.json', 'p2_transaction_audit.py',
                 'p2_transaction_audit.json', 'p2_transaction_audit.log', 'p2_cache_cuda_interpolation_audit.py',
                 'p2_cache_cuda_interpolation_audit.json', 'p2_cache_cuda_interpolation_audit.log',
                 'record_case_visual_review.py', 'p2_training_audit_run1.json', 'p2_training_audit_run1.log',
                 'p2_training_audit_run2.json', 'p2_training_audit_run2.log', 'p2_training_audit_run2.py',
                 'p2_cache_audit.attempt1.json', 'p2_cache_audit.attempt1.log', 'p2_cache_audit.attempt1.py',
                 'p2_cache_audit.cpu_only.73e19b56775fe2fa.json',
                 '定位改进分析_20261018.md', 'improvement_papers_hybrid_20261018.json'):
        add(REVIEW / name)
    # Keep original actual-view evidence when its schema was normalized later.
    for pattern in ('p2_report_visual_review*.json', 'p2_case_visual_review*.json'):
        for path in REVIEW.glob(pattern):
            add(path)
    add(Path(__file__)); add(BUILDER)
    for name in REPAIRS:
        for suffix in ('.py', '_binding.json', '_result.json'):
            add(REVIEW / (name + suffix))
    for path in archive_manifests():
        add(path)
    # Entries alone omit the equivalence CSVs and finalizer .staged files.
    for directory in [REVIEW / (name + '_archive') for name in REPAIRS] + [REVIEW / 'final_delivery_archive']:
        require(directory.is_dir(), 'Missing archive directory: ' + str(directory))
        for path in directory.rglob('*'):
            if path.is_file():
                add(path)
    for path in (ROOT / 'protocol').glob('*.json'):
        add(path)
    for run in training['runs']:
        add(ROOT / 'results/training' / run['stage'] / run['arm'] / ('seed_' + str(run['seed'])) / 'run_status.json')
        for weight in run['weights']:
            add(weight['path'])
    for filename, key in ((NUMERIC[0], 'evidence_sha256'), (NUMERIC[1], 'evidence_files_sha256'),
                          ('p2_cache_acceptance.json', 'evidence'), ('p2_transaction_audit.json', 'evidence_files')):
        mapping = read(REVIEW / filename).get(key)
        require(isinstance(mapping, dict) and bool(mapping), 'Missing evidence closure: ' + filename)
        for path in mapping:
            add(path)
    with (ROOT / 'results/input_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        for item in csv.DictReader(stream):
            add(item['absolute_path'])
    report = read(SOURCES)
    add(report['report'])
    for item in report['tables'] + report['input_sources']:
        add(item['path'])
    for fig in figures['figures']:
        for item in fig['files'] + fig['source_files']:
            add(item['path'])
        for kind in ('color', 'grayscale'):
            add(fig[kind + '_preview'])
        add(fig['source_csv'])
    for item in artifact['actual_pdf_fonts'] + artifact['strict_skill_audits']:
        add(item['log'])
    for item in update['input_evidence']:
        add(item['path'])
    for path in update['protected_files']:
        add(path)
    for item in update['archive']:
        add(item['archive_path'])
    result = tuple(sorted(paths.values(), key=str))
    require(len(result) == len({canonical(path) for path in result}), 'Duplicate required paths')
    return result


def verify_raw_data(binding, training):
    with (ROOT / 'results/input_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    require(len(records) == 5475 and len({item['relative_path'] for item in records}) == 5475, 'Original input coverage differs')
    root = Path(read(ROOT.parent / '补充实验_任务1_2_4_5/protocol.json')['classification_data_root']).resolve()
    serialized, counts = [], Counter()
    for item in records:
        original = Path(item['absolute_path']).resolve()
        require(original == (root / item['relative_path']).resolve() and original.is_relative_to(root), 'Raw input path differs')
        require(sha(original) == item['sha256'] and original.stat().st_size == int(item['size_bytes']), 'Original data bytes changed: ' + str(original))
        counts[item['split']] += 1
        serialized.append(dict(split=item['split'], class_id=int(item['class_id']), relative_path=item['relative_path'],
                               size_bytes=int(item['size_bytes']), sha256=item['sha256']))
    digest = hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()
    require(dict(counts) == dict(train=4380, val=1095) and digest == binding['data_sha256'] == training['data']['data_sha256'],
            'Original full-data signature differs')


def validate_repairs(figures, sources, archives, update):
    entries = {item['stem']: item for item in figures['figures']}
    results, bindings = [], []
    for name in REPAIRS:
        result, render = read(REVIEW / (name + '_result.json')), read(REVIEW / (name + '_binding.json'))
        require(result.get('status') == 'render_complete_pending_actual_visual_review' and result.get('total_logical_figures') == 16,
                'Unknown repair scope: ' + name)
        hash_record(result['render_binding'], name)
        require(canonical(result['render_binding']['path']) == canonical(REVIEW / (name + '_binding.json')), 'Wrong repair binding path')
        require(canonical(render['helper']['path']) == canonical(REVIEW / (name + '.py'))
                and sha(render['helper']['path']) == result['helper_sha256'] == render['helper']['sha256'], 'Repair helper changed: ' + name)
        require(render['base_report']['sha256'] == BASE_REPORT and render['training_binding']['sha256'] == EXPECTED_BINDING,
                'Repair frozen provenance differs')
        hash_record(render['base_report'], name); hash_record(render['training_binding'], name)
        hash_record(render['archive_manifest'], name)
        require(render['archive_manifest']['sha256'] == result['archive_manifest_sha256'], 'Repair archive binding differs')
        for guard in (render['frozen_guard_before'], result['frozen_guard_after']):
            require(guard['binding_sha256'] == EXPECTED_BINDING and guard['base_report_sha256'] == BASE_REPORT
                    and guard['p1_sha256'] == EXPECTED_P1 and guard['source_files_checked'] == 66 and guard['assets_checked'] == 25
                    and guard['source_mismatches'] == [] and guard['asset_mismatches'] == [], 'Repair frozen/data guard differs: ' + name)
        require(render['frozen_guard_before'] == result['frozen_guard_after'], 'Repair changed frozen guard metadata: ' + name)
        for key in ('metrics_changed', 'source_csv_changed', 'original_report_code_changed', 'training_binding_changed', 'p1_changed'):
            require(result.get(key) is False, 'Repair preservation flag missing: ' + name + '/' + key)
        changes = result.get('changes')
        require(isinstance(changes, list) and len(changes) == len(TARGETS[len(results)])
                and {item['stem'] for item in changes} == TARGETS[len(results)], 'Repair target set differs')
        expected_artifacts = {canonical(path) for path in (MANIFEST, SOURCES, REPORT,
            ROOT / 'reports/figure_contracts.json', ROOT / 'reports/figure_contracts.md')}
        for stem in TARGETS[len(results)]:
            expected_artifacts.update(canonical(item['path']) for item in entries[stem]['files'])
            expected_artifacts.update(canonical(entries[stem][kind + '_preview']) for kind in ('color','grayscale'))
        require(isinstance(result.get('artifact_hashes'),list) and len(result['artifact_hashes']) == len(expected_artifacts)
                and {canonical(item['path']) for item in result['artifact_hashes']} == expected_artifacts,
                'Repair changed artifact paths beyond its declared targets/shared metadata')
        for item in changes:
            digest = sha(entries[item['stem']]['source_csv'])
            require(item.get('source_csv_byte_identical') is True and digest == item['source_csv_sha256_before']
                    == item['source_csv_sha256_after'] == item['regenerated_source_csv_sha256'], 'Repair changed original data/CSV signatures')
        results.append(result); bindings.append(render)
    require(results[1].get('prior_v1_preserved') is True and results[2].get('prior_v1_v2_preserved') is True, 'Missing preserved repair chain')
    for i in (1, 2):
        previous = bindings[i]['previous_repair']
        require(canonical(previous['result_path']) == canonical(REVIEW / (REPAIRS[i-1] + '_result.json'))
                and sha(previous['result_path']) == previous['result_sha256']
                and canonical(previous['binding_path']) == canonical(REVIEW / (REPAIRS[i-1] + '_binding.json'))
                and sha(previous['binding_path']) == previous['binding_sha256'], 'Repair predecessor binding differs')
        if 'helper_sha256' in previous:
            require(previous['helper_sha256'] == results[i-1]['helper_sha256'], 'Previous helper SHA differs')
    # A stale repair record is accepted only if a later declared transformation
    # replaced that exact path and its exact old bytes remain in an archive.
    later = {canonical(item['path']) for item in update['output_changes']}
    for i in (2, 1, 0):
        allowed_roots = [REVIEW / (REPAIRS[j] + '_archive') for j in range(i+1,3)]
        allowed_roots.append(REVIEW / 'final_delivery_archive')
        successor_archives = {key:[copy for copy in copies if any(Path(copy).resolve().is_relative_to(directory.resolve())
                              for directory in allowed_roots)] for key,copies in archives.items()}
        for item in results[i]['artifact_hashes']:
            path = canonical(item['path'])
            hash_record(item, REPAIRS[i] + ' artifact', successor_archives if path in later else None)
        later.update(canonical(item['path']) for item in results[i]['artifact_hashes'])
    for item in results[1]['changes']:
        require(item.get('axes_ticks_arrays_and_styles_identical') is True and item['before'] == item['after']
                and item.get('applied_clip_on') is False and item.get('applied_zorder') == 3, 'v2 plot metadata/data signatures changed')
    ce = results[2]['changes'][0]
    require(ce.get('line_arrays_and_styles_identical') is True and ce.get('ticks_identical') is True
            and ce['point_count'] == 96 and ce['minimum_marker_clearance_pixels_at_150dpi'] > 0
            and len(ce['before']) == len(ce['after']) == 2, 'v3 scope/metadata guard missing')
    for before, after in zip(ce['before'], ce['after']):
        require(before['lines'] == after['lines'] and before['x_ticks'] == after['x_ticks'] and before['y_ticks'] == after['y_ticks']
                and after['xlim'] == [0.0, 12.35] and after['ylim'] == [0.0, .31], 'v3 exceeded the CE-range-only repair')
    with Path(entries['process_q1_training_ce']['source_csv']).open(encoding='utf-8-sig', newline='') as stream:
        ce_rows = list(csv.DictReader(stream))
    require(len(ce_rows) == 96 and max(float(item['train_ce']) for item in ce_rows) == ce['maximum_ce'], 'v3 original CE data signature differs')
    immutable = {canonical(item['path']) for item in sources['tables']} | {canonical(ROOT / 'reports/data_profile.json')}
    for (original, digest), copies in archives.items():
        if original in immutable:
            require(sha(original) == digest, 'A repair changed original report-data metadata: ' + original)
    expected = [sha(REVIEW / (name + '_binding.json')) for name in REPAIRS]
    for container in (figures, sources):
        fixes = container.get('post_training_render_fixes')
        require(isinstance(fixes, list) and [item['binding_sha256'] for item in fixes] == expected, 'Incomplete/changed three-repair provenance chain')
        for item, name in zip(fixes, REPAIRS):
            require(canonical(item['binding_path']) == canonical(REVIEW / (name + '_binding.json'))
                    and item['original_report_code_sha256'] == BASE_REPORT
                    and item['original_training_binding_sha256'] == EXPECTED_BINDING, 'Repair provenance metadata differs')
    latest = {stem:i for i,stems in enumerate(TARGETS) for stem in stems}
    for stem,i in latest.items():
        require(entries[stem].get('post_training_render_fix',{}).get('binding_sha256') == expected[i],
                'Figure does not identify its latest authorized render repair: ' + stem)


def validate_update(figures, sources, archives):
    update = read(REVIEW / 'final_delivery_update.json')
    require(update.get('status') == 'PASS' and update.get('pass_scope') == 'three_output_delivery_metadata_integrity_only', 'Unverified final output transformation')
    require(canonical(update['script']['path']) == canonical(REVIEW / 'finalize_delivery.py'), 'Wrong finalization helper')
    hash_record(update['script'], 'finalization helper')
    changes = update.get('output_changes')
    require(isinstance(changes, list) and len(changes) == 3
            and {canonical(item['path']) for item in changes} == {canonical(path) for path in (REPORT, MANIFEST, SOURCES)}, 'Finalizer must change exactly three outputs')
    for item in changes:
        require(sha(item['path']) == item['new_sha256'], 'Finalization current new SHA differs: ' + item['path'])
        hash_record(dict(path=item['path'], sha256=item['old_sha256']), 'pre-finalization output', archives)
    require(sha(REVIEW / 'final_delivery_archive/archive_manifest.json') == update['archive_manifest_sha256'], 'Finalization archive manifest SHA differs')
    archive = update.get('archive')
    require(isinstance(archive, list) and len(archive) == 3
            and {canonical(item['original_path']) for item in archive} == {canonical(path) for path in (REPORT, MANIFEST, SOURCES)}, 'Finalization archive coverage differs')
    require(read(REVIEW / 'final_delivery_archive/archive_manifest.json').get('files') == archive,
            'Finalization archive manifest and update records differ')
    old = {canonical(item['path']): item['old_sha256'] for item in changes}
    for item in archive:
        require(item['sha256'] == old[canonical(item['original_path'])] and sha(item['archive_path']) == item['sha256'], 'Finalization old-byte archive differs')
    for key in ('frozen_binding_unchanged', 'frozen_source_66_unchanged', 'assets_25_unchanged', 'p1_unchanged', 'markdown_table_rows_unchanged'):
        require(update.get(key) is True, 'Finalization protection flag missing: ' + key)
    for key in ('metrics_changed', 'csv_changed', 'final_acceptance_written', 'pipeline_or_process_written'):
        require(update.get(key) is False, 'Finalizer exceeded metadata scope: ' + key)
    require(update['figure_exports_unchanged'] == 48 and update['previews_unchanged'] == 32
            and update['actual_view_evidence_pairs'] == 32, 'Finalization coverage differs')
    protected = evidence_map(update.get('protected_files'), 'finalization protected files')
    require(update.get('protected_files_checked') == len(protected), 'Finalization protected count differs')
    targets = {canonical(p) for p in (REPORT, MANIFEST, SOURCES)}
    require(not any(forbidden(path) or canonical(path) in targets for path in protected), 'Finalizer protected set contains mutable/self-referential outputs')
    # The finalizer replaced historical live-audit references with explicit
    # snapshot paths, so every input now matches its own current bytes.
    record_list(update.get('input_evidence'), 'finalization inputs')
    input_keys = {canonical(item['path']) for item in update['input_evidence']}
    mandatory = [REVIEW / name for name in (*NUMERIC, *VISUAL, 'p1_acceptance.json')]
    mandatory += [ROOT / 'results/binding.json', ROOT / 'results/selection.json']
    mandatory += [REVIEW / (name + suffix) for name in REPAIRS for suffix in ('.py', '_binding.json', '_result.json')]
    mandatory += [REVIEW / (name + '_archive/archive_manifest.json') for name in REPAIRS]
    require({canonical(path) for path in mandatory}.issubset(input_keys), 'Finalization lacks required input evidence')
    snapshot = update.get('pre_finalization_artifact_snapshot')
    require(isinstance(snapshot, dict) and canonical(snapshot['manifest_path'])
            == canonical(REVIEW / 'final_delivery_archive/pre_finalization_artifact/snapshot_manifest.json'), 'Missing explicit immutable historical artifact snapshot')
    require(sha(snapshot['manifest_path']) == snapshot['manifest_sha256'], 'Historical artifact snapshot manifest changed')
    index = read(snapshot['manifest_path'])
    require(index['status'] == 'immutable_verified_copy' and index['files'] == snapshot['files'] and len(snapshot['files']) == 19,
            'Historical artifact snapshot coverage differs')
    expected = {canonical(REVIEW / name) for name in ('p2_artifact_audit.json', 'p2_check_figure.log', 'p2_figure_audit.log')}
    expected |= {canonical(REVIEW / 'p2_pdf_fonts' / (item['stem'] + '.txt')) for item in figures['figures']}
    require({canonical(item['original_path']) for item in snapshot['files']} == expected, 'Historical artifact/font/strict-log coverage differs')
    for item in snapshot['files']:
        hash_record(dict(path=item['snapshot_path'], sha256=item['sha256']), 'immutable artifact snapshot')
        require(canonical(item['snapshot_path']) in input_keys, 'Snapshot bytes not bound as finalization input')
    historical = next(item for item in snapshot['files'] if canonical(item['original_path']) == canonical(REVIEW / 'p2_artifact_audit.json'))
    old_audit = read(historical['snapshot_path'])
    require(old_audit['status'] == 'PASS' and old_audit['failures'] == []
            and old_audit['figure_manifest_sha256'] == index['source_figure_manifest_sha256'] == old[canonical(MANIFEST)],
            'Historical artifact audit does not bind the pre-finalization manifest')
    snapshot_logs = {(canonical(item['original_path']),item['sha256']):item['snapshot_path'] for item in snapshot['files']}
    for item in old_audit['actual_pdf_fonts'] + old_audit['strict_skill_audits']:
        copy = snapshot_logs.get((canonical(item['log']),item['log_sha256']))
        require(copy is not None and sha(copy) == item['log_sha256'], 'Historical audit log lacks its exact19-file snapshot copy')
    provenance = figures.get('delivery_finalization')
    require(isinstance(provenance, dict) and provenance == sources.get('delivery_finalization'), 'Finalization provenance differs between outputs')
    require(canonical(provenance['script_path']) == canonical(update['script']['path'])
            and provenance['script_sha256'] == update['script']['sha256']
            and canonical(provenance['update_record_path']) == canonical(REVIEW / 'final_delivery_update.json')
            and provenance['input_evidence'] == update['input_evidence']
            and provenance['pre_finalization_artifact_snapshot'] == snapshot
            and provenance['old_figure_manifest_sha256'] == old[canonical(MANIFEST)]
            and provenance['total_views'] == 32 and provenance['total_figures'] == 16, 'Finalization script/input/output provenance stale')
    return update


def validate_current():
    require(sha(ROOT / 'results/binding.json') == EXPECTED_BINDING and sha(REVIEW / 'p1_acceptance.json') == EXPECTED_P1
            and sha(ROOT / 'results/selection.json') == EXPECTED_SELECTION, 'Frozen P1/binding/selection differs')
    binding = read(ROOT / 'results/binding.json')
    require(len(binding['source_sha256']) == 66 and len(binding['asset_sha256']) == 25, 'Frozen source/asset coverage differs')
    for key in ('source_sha256', 'asset_sha256'):
        evidence_map(binding[key], key)
    config, selection = read(ROOT / 'config.json'), read(ROOT / 'results/selection.json')
    require(sha(config['source_checkpoint']) == binding['source_checkpoint_sha256'] == config['source_checkpoint_sha256'], 'Original source checkpoint differs')
    require(selection['locked'] is True and selection['candidate_arms'] == ['c4'] and selection['fallback_unqualified_candidate'] is True
            and selection['planned_training_arm_epochs'] == 168, 'Locked bounded fallback plan differs')
    numeric = []
    for filename, key in zip(NUMERIC, ('evidence_sha256', 'evidence_files_sha256')):
        audit = read(REVIEW / filename)
        require(audit.get('status') == 'PASS' and audit.get('failures') == [] and audit.get('failure_count', 0) == 0,
                'Numerical audit not terminal PASS: ' + filename)
        evidence_map(audit.get(key), filename); numeric.append(audit)
    training = numeric[0]
    require(len(training['runs']) == 14 and sum(item['epochs'] for item in training['runs']) == 168, 'Training coverage differs')
    require(sha(REVIEW / 'p2_training_audit.py') == training['audit_script_sha256']
            and sha(REVIEW / 'p2_training_audit.log') == training['execution_log_sha256'], 'Training audit script/log differs')
    expected_runs = {('screen', arm, 2026) for arm in config['arms']} | {('confirmation', arm, seed) for arm in ('baseline', 'highres', 'c4') for seed in (26,42)}
    require({(item['stage'], item['arm'], item['seed']) for item in training['runs']} == expected_runs, 'Fourteen-run membership differs')
    expected_statuses = {canonical(ROOT / 'results/training' / stage / arm / ('seed_' + str(seed)) / 'run_status.json')
                         for stage,arm,seed in expected_runs}
    observed_statuses = list((ROOT / 'results/training').glob('*/*/seed_*/run_status.json'))
    require(len(observed_statuses) == 14 and {canonical(path) for path in observed_statuses} == expected_statuses,
            'Unexpected/missing actual training run status')
    for run in training['runs']:
        status = read(ROOT / 'results/training' / run['stage'] / run['arm'] / ('seed_' + str(run['seed'])) / 'run_status.json')
        require(status['status'] == 'completed' and status['completed_epoch'] == run['epochs'] == 12
                and len(run['weights']) == 2 and {item['kind'] for item in run['weights']} == {'best','final'}, 'Run/checkpoint coverage incomplete')
        for weight in run['weights']:
            hash_record(weight, 'audited checkpoint')
            require(weight['sha256'] == status[weight['kind'] + '_checkpoint_sha256'] and weight['strict_reload'] is True
                    and weight['prediction_count'] == 1095 and weight['fresh_gpu_samples'] == 12
                    and weight['fresh_gpu_max_absolute_difference'] == 0, 'Checkpoint numerical evidence differs')
    acceptance = read(REVIEW / 'p2_cache_acceptance.json')
    require(acceptance.get('status') == 'PASS', 'Cache acceptance not PASS')
    evidence_map(acceptance.get('evidence'), 'cache acceptance', True)
    for name in ('p2_transaction_audit.json', 'p2_cache_cuda_interpolation_audit.json'):
        audit = read(REVIEW / name)
        require(audit.get('status') == 'PASS' and audit.get('failures') == [] and audit.get('failure_count', 0) == 0, 'Cache supporting audit not PASS')
    evidence_map(read(REVIEW / 'p2_transaction_audit.json').get('evidence_files'), 'transaction audit', True)
    verify_raw_data(binding, training)
    figures, sources, artifact = read(MANIFEST), read(SOURCES), read(REVIEW / 'p2_artifact_audit.json')
    require(len(figures['figures']) == 16 and figures['pending'] == []
            and dict(Counter(item['category'] for item in figures['figures'])) == CATEGORIES, 'Figure/category coverage differs')
    require(len({item['stem'] for item in figures['figures']}) == 16, 'Duplicate figure stem')
    expected_views, expected_pdfs, image_paths = {}, set(), []
    for fig in figures['figures']:
        require(len(fig['files']) == 3 and {Path(item['path']).suffix for item in fig['files']} == {'.png','.pdf','.svg'}, 'Export format coverage differs')
        record_list(fig['files'], 'figure exports'); record_list(fig['source_files'], 'figure sources')
        require(sha(fig['source_csv']) == fig['source_csv_sha256'] and fig['layout_issues'] == [], 'Figure source/layout differs')
        for item in fig['files']:
            image_paths.append(canonical(item['path']))
            if Path(item['path']).suffix == '.pdf':
                expected_pdfs.add(canonical(item['path']))
        for kind in ('color','grayscale'):
            path, digest = fig[kind + '_preview'], fig[kind + '_preview_sha256']
            require(sha(path) == digest, 'Current preview bytes differ')
            expected_views[(fig['stem'],kind)] = (canonical(path),digest,fig['category'])
            image_paths.append(canonical(path))
    require(len(image_paths) == len(set(image_paths)) == 80 and len(expected_pdfs) == 16, 'Expected80 unique exports/previews')
    archives = verified_archives()
    seen = set()
    for filename, count, case_only in zip(VISUAL, (20,12), (False,True)):
        audit = read(REVIEW / filename)
        require(audit.get('status') == 'PASS' and audit.get('actual_views') == count and len(audit.get('items',[])) == count, 'Incomplete actual views: ' + filename)
        if 'figure_manifest_sha256' in audit:
            hash_record(dict(path=str(MANIFEST),sha256=audit['figure_manifest_sha256']), 'viewing-time manifest', archives)
        for item in audit['items']:
            key = item['stem'],item['kind']
            require(key in expected_views and key not in seen, 'Duplicate/unknown actual view')
            path,digest,category = expected_views[key]
            require((category == 'case') is case_only and item['status'] == 'PASS'
                    and canonical(item['path']) == path and item['sha256'] == digest, 'Wrong/stale actual-view category/path/SHA')
            require(isinstance(item.get('checks'),dict) and set(item['checks']) == CHECKS
                    and all(value == 'PASS' for value in item['checks'].values()), 'Exact eight visual checks not PASS')
            require(isinstance(item.get('actual_view_method'),str) and bool(item['actual_view_method'].strip())
                    and isinstance(item.get('observation'),str) and bool(item['observation'].strip()), 'Missing actual-view method/observation')
            seen.add(key)
    require(seen == set(expected_views), 'Actual32-view coverage differs')
    require(artifact.get('status') == 'PASS' and artifact.get('failures') == []
            and artifact['figure_manifest_sha256'] == sha(MANIFEST) and artifact['logical_counts'] == CATEGORIES
            and artifact['exports'] == 48 and artifact['preview_views'] == 32
            and artifact['script_sha256'] == sha(REVIEW / 'p2_artifact_audit.py'), 'Final live artifact audit stale/incomplete')
    require(isinstance(artifact.get('checked_files'),list) and bool(artifact['checked_files']), 'No checked artifact files')
    for item in artifact['checked_files']:  # shared sources are intentionally repeated
        hash_record(item, 'final artifact checked file')
    fonts = artifact.get('actual_pdf_fonts')
    require(isinstance(fonts,list) and len(fonts) == 16 and len({canonical(item['pdf']) for item in fonts}) == 16
            and {canonical(item['pdf']) for item in fonts} == expected_pdfs
            and len({canonical(item['log']) for item in fonts}) == 16, 'Actual PDF/font-log coverage differs')
    for item in fonts:
        require(type(item['returncode']) is int and item['returncode'] == 0 and item['embedded_truetype_no_type3'] is True, 'Actual pdffonts failed')
        hash_record(dict(path=item['pdf'],sha256=item['sha256']), 'current font PDF')
        hash_record(dict(path=item['log'],sha256=item['log_sha256']), 'current pdffonts log')
        require(canonical(item['log']) == canonical(REVIEW / 'p2_pdf_fonts' / (Path(item['pdf']).stem + '.txt')), 'Wrong PDF font log path')
        text = Path(item['log']).read_text(encoding='utf-8-sig')
        font_rows = [line for line in text.split('\nSTDERR\n',1)[0].splitlines()[2:] if line.strip()]
        require(bool(font_rows) and font_rows == item['font_rows'] and not re.search(r'Type\s*3',text,re.I)
                and all(re.search(r'(?:CID\s+TrueType|TrueType)\s+\S+\s+yes\s+',line) for line in font_rows), 'Font log lacks embedded TrueType or contains Type3')
    strict = artifact.get('strict_skill_audits')
    require(isinstance(strict,list) and len(strict) == 2 and {canonical(item['log']) for item in strict}
            == {canonical(REVIEW / name) for name in ('p2_check_figure.log','p2_figure_audit.log')}, 'Strict audit coverage differs')
    for item in strict:
        require(type(item['returncode']) is int and item['returncode'] == 0 and '--strict' in item['command'], 'Strict audit did not pass')
        hash_record(dict(path=item['log'],sha256=item['log_sha256']), 'strict audit log')
        require(Path(item['log']).stat().st_size > 0, 'Empty strict audit log')
    require(canonical(sources['report']) == canonical(REPORT) and sha(REPORT) == sources['report_sha256']
            == figures['comparison_report']['sha256'] and sources['source_code_sha256'] == BASE_REPORT, 'Three final report outputs disagree')
    require(len(sources['tables']) == 8, 'Report table coverage differs')
    record_list(sources['tables'], 'report tables'); record_list(sources['input_sources'], 'report input sources')
    update = validate_update(figures,sources,archives)
    validate_repairs(figures,sources,archives,update)
    require(figures.get('actual_visual_review') == 'PASS' and all(item.get('actual_visual_review') == 'PASS' for item in figures['figures']), 'Final figure metadata not actual-view PASS')
    return figures,training,selection,artifact,update


def inventory_files(inventory, paths):
    records = inventory.get('input_files')
    require(isinstance(records,list) and bool(records), 'Empty inventory inputs')
    actual, expected = [canonical(item['path']) for item in records], [canonical(path) for path in paths]
    require(len(actual) == len(set(actual)), 'Duplicate canonical inventory entries')
    require(not any(forbidden(path) for path in actual), 'Inventory includes itself or final-gate outputs')
    require(set(actual) == set(expected), 'Required inventory coverage differs: missing=' + str(sorted(set(expected)-set(actual))) + '; extra=' + str(sorted(set(actual)-set(expected))))
    require(inventory.get('required_path_count') == len(expected) and inventory.get('required_paths_sha256')
            == hashlib.sha256(json.dumps(expected,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(), 'Required-path identity differs')
    for item in records:
        hash_record(item, 'inventory input')
        require(Path(item['path']).stat().st_size == item['bytes'], 'Inventory input size differs')


def create():
    require(not OUTPUT.exists(), 'Refusing to overwrite existing inventory')
    figures,training,selection,artifact,update = validate_current()
    paths = required_paths(figures,training,artifact,update)
    spec = importlib.util.spec_from_file_location('skill_repro_manifest',BUILDER)
    builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
    verification = '& "' + sys.executable + '" -B "' + str(Path(__file__).resolve()) + '" --check'
    params = dict(seeds=[2026,26,42],training_runs=14,epochs_per_run=12,arm_epochs=168,
        budget_ceiling_arm_epochs=192,train_count=4380,validation_count=1095,
        localization_images=39,localization_boxes=45,development=[27,32],confirmation=[12,13],
        negative_images=40,primary_map='M3_PSA_x_SAF',primary_gate='ungated',class_index=1,
        threshold_ge=0.2,iou_strict_gt=0.5,effective_batch=8,microbatch=4,
        locked_candidate='c4',qualified_candidates=[],fallback_unqualified=True,
        primary_checkpoint='final epoch12',mechanism_strengths=[0,0.25,0.5,0.75],no_further_search=True,
        visual_views=32,actual_pdf_font_audits=16,
        original_pipeline_command='& "'+sys.executable+'" -B code/run_comparison.py --run',
        original_pipeline_command_scope='Historical frozen execution entry only; not executed by delivery verification.',
        limitations=['Previously observed39 images, internal comparison only','Original split and same-source risk retained',
            'AI strong-arc negatives are nonexpert image labels','12epoch adaptations; no temporal information or new spatial labels',
            'No stable adequate localization improvement found in this bounded experiment'])
    inventory = builder.build_manifest(paths,2026,params,verification,
        ['torch','torchvision','numpy','pandas','matplotlib','scipy','scikit-learn','Pillow','timm','opencv-python'])
    inventory['source_checkpoint'] = row(read(ROOT / 'config.json')['source_checkpoint'])
    inventory['raw_data_digest'] = read(ROOT / 'results/binding.json')['data_sha256']
    inventory['frozen_binding_sha256'] = EXPECTED_BINDING
    inventory['selection_sha256'] = EXPECTED_SELECTION
    inventory['best_final_checkpoints'] = [weight for run in training['runs'] for weight in run['weights']]
    inventory['manifest_builder'] = row(BUILDER)
    inventory['required_path_count'] = len(paths)
    inventory['required_paths_sha256'] = hashlib.sha256(json.dumps([canonical(path) for path in paths],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    inventory_files(inventory,paths)
    with OUTPUT.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(inventory,ensure_ascii=False,indent=2,allow_nan=False) + '\n')
    print(json.dumps(dict(status='created',path=str(OUTPUT),sha256=sha(OUTPUT),input_files=len(paths)),ensure_ascii=False))


def check():
    figures,training,selection,artifact,update = validate_current()
    paths = required_paths(figures,training,artifact,update)
    inventory = read(OUTPUT)
    require(inventory['frozen_binding_sha256'] == EXPECTED_BINDING and inventory['selection_sha256'] == EXPECTED_SELECTION
            and inventory['key_parameters']['arm_epochs'] == 168
            and inventory['raw_data_digest'] == read(ROOT / 'results/binding.json')['data_sha256'], 'Inventory contract differs')
    inventory_files(inventory,paths)
    for item in (inventory['source_checkpoint'],inventory['manifest_builder']):
        hash_record(item, 'inventory external dependency')
        require(Path(item['path']).stat().st_size == item['bytes'], 'Inventory dependency size differs')
    require(canonical(inventory['manifest_builder']['path']) == canonical(BUILDER)
            and canonical(inventory['source_checkpoint']['path']) == canonical(read(ROOT / 'config.json')['source_checkpoint']), 'Inventory external dependency identity differs')
    require(inventory['best_final_checkpoints'] == [weight for run in training['runs'] for weight in run['weights']], 'Inventory checkpoint record coverage differs')
    print(json.dumps(dict(status='PASS',read_only=True,manifest_sha256=sha(OUTPUT),bound_files=len(paths),
        actual_visual_views=32,pdf_font_audits=16,final_independent_acceptance='not_claimed',
        at=datetime.now(timezone.utc).isoformat()),ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--create',action='store_true'); group.add_argument('--check',action='store_true')
    args = parser.parse_args()
    try:
        create() if args.create else check()
    except (DeliveryError,KeyError,TypeError,ValueError,OSError) as error:
        print('DELIVERY_INVENTORY_REFUSED: ' + str(error),file=sys.stderr)
        sys.exit(2)
