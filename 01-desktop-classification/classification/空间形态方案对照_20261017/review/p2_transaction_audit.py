"""Independent read-only audit of every P2 evaluation transaction and artifact.

Uses only Python's standard library. Does not import any experiment module,
run inference, invoke recovery, or write anything outside these three review
files: p2_transaction_audit.py, p2_transaction_audit.json and .log.
"""
from __future__ import annotations
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/evaluation'
REVIEW = ROOT / 'review'
START = time.time()
COUNTS, FAILURES, FILES, INITIAL_STATS, DIRECTORIES = Counter(), [], {}, {}, []
LOG = (REVIEW/'p2_transaction_audit.log').open('w', encoding='utf-8')
HEX64 = re.compile(r'[0-9a-f]{64}')
HEX32 = re.compile(r'[0-9a-f]{32}')
HEX16 = re.compile(r'[0-9a-f]{16}')


def log(value):
    print(value, flush=True)
    LOG.write(str(value)+'\n'); LOG.flush()


def check(ok, kind, context, evidence=None):
    COUNTS[kind] += 1
    if not ok:
        value = dict(check=kind, context=str(context), evidence=evidence)
        FAILURES.append(value)
        log('FAIL '+json.dumps(value, ensure_ascii=False))
    return ok


def read(path):
    def reject_constant(value):
        raise ValueError('Nonfinite JSON constant: '+value)
    def unique_pairs(pairs):
        out = {}
        for key,value in pairs:
            if key in out:
                raise ValueError('Duplicate JSON key: '+key)
            out[key] = value
        return out
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
        parse_constant=reject_constant, object_pairs_hook=unique_pairs)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False)


def vsha(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def jbytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')


def bsha(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    # ROOT is resolved once and the complete tree is checked for reparse points;
    # do not perform a slow Windows realpath round-trip for every repeated SHA.
    path = Path(os.path.abspath(path))
    key = str(path)
    if key not in FILES:
        st = path.stat()
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                h.update(block)
        FILES[key] = dict(sha256=h.hexdigest(), bytes=st.st_size)
        INITIAL_STATS[key] = (st.st_size, st.st_mtime_ns)
    return FILES[key]['sha256']


def inside(root, path):
    root, path = Path(os.path.abspath(root)), Path(os.path.abspath(path))
    return path != root and path.is_relative_to(root)


def safe_path(raw, directory, context):
    path = Path(raw)
    valid = path.is_absolute() and inside(directory, path) and os.path.abspath(path) == raw
    check(valid, 'absolute_canonical_contained_path', context, raw)
    if not valid:
        raise ValueError('Unsafe artifact or transaction path: '+raw)
    return path


def csv_bytes(rows, fields=None):
    # Independently reproduce frozen write_csv's exact documented serialization.
    keys = fields or list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({key:canonical(value) if isinstance(value,(dict,list,tuple)) else value
            for key,value in row.items()})
    return stream.getvalue().encode('utf-8-sig')


def trace_chain(rows, final_sha, context):
    # Reconstruct chronology from signed SHA transitions; UUID and mtime do not
    # encode order and are deliberately not used as ordering authorities.
    prior = defaultdict(list)
    for row in rows:
        prior[row['previous_sha256']].append(row)
    check(all(len(v)==1 for v in prior.values()), 'transaction_chain_no_fork', context)
    check(len({r['sha256'] for r in rows})==len(rows), 'transaction_chain_unique_new_sha', context)
    result, seen, current = [], set(), None
    while current in prior and len(prior[current]) == 1:
        row = prior[current][0]
        key = row['journal_id']
        if key in seen:
            check(False, 'transaction_chain_no_cycle', context, key)
            break
        seen.add(key); result.append(row); current = row['sha256']
    check(len(result)==len(rows), 'transaction_chain_all_edges_from_absent', context,
        dict(traversed=len(result),total=len(rows)))
    check(bool(result) and current==final_sha, 'transaction_chain_terminal_file_sha', context,
        dict(terminal=current,current_file_sha256=final_sha))
    return result


def journals(directory, identity_sha, kind, expected_ids):
    controls = directory/'.transactions'
    check(controls.is_dir(), 'transaction_control_directory', controls)
    check({p.name for p in controls.iterdir()}=={'committed','staging'},
        'transaction_controls_no_pending_tmp_unknown', controls)
    committed,staging = controls/'committed',controls/'staging'
    paths = sorted(committed.iterdir())
    expected_count = math.ceil(1095/2) if kind=='classification' else len(expected_ids)
    check(len(paths)==expected_count, 'committed_transaction_count', directory,
        dict(actual=len(paths),expected=expected_count))
    values, edges = {}, defaultdict(list)
    all_ids = set()
    for path in paths:
        check(path.is_file() and path.suffix=='.json' and HEX32.fullmatch(path.stem) is not None,
            'committed_journal_filename', path)
        journal = read(path)
        check(set(journal)=={'body','body_sha256'}, 'journal_exact_schema', path)
        body = journal['body']
        check(set(body)=={'format','transaction_id','identity_sha256','entries'}, 'journal_body_exact_schema', path)
        check(journal['body_sha256']==vsha(body), 'journal_canonical_body_sha', path)
        tid = body['transaction_id']
        check(tid==path.stem and HEX32.fullmatch(tid) is not None and tid not in all_ids,
            'journal_id_unique_and_filename_bound', path)
        all_ids.add(tid)
        check(body['format']=='morphology-cache-transaction-v1' and body['identity_sha256']==identity_sha,
            'journal_format_identity_binding', path)
        entries = body['entries']
        check(isinstance(entries,list) and len(entries)==(2 if kind=='classification' else 3),
            'journal_entry_count', path)
        targets = []
        for pos, row in enumerate(entries):
            check(set(row)=={'target','staged','sha256','previous_sha256'}, 'journal_entry_exact_schema', path)
            target = safe_path(row['target'],directory,path)
            staged_path = safe_path(row['staged'],staging,path)
            check(not target.is_relative_to(controls) and staged_path==staging/tid/(str(pos)+'.payload'),
                'journal_target_staged_paths', str(path)+':'+str(pos))
            check(HEX64.fullmatch(str(row['sha256'])) is not None and (row['previous_sha256'] is None
                or HEX64.fullmatch(str(row['previous_sha256'])) is not None),
                'journal_sha_format', str(path)+':'+str(pos))
            check(not staged_path.exists(), 'committed_payload_consumed', staged_path)
            check(target.is_file(), 'journal_target_present', target)
            targets.append(target)
            edges[str(target)].append(dict(row,journal_id=tid,journal_path=str(path)))
        check(len(set(targets))==len(targets), 'journal_target_uniqueness', path)
        if kind=='classification':
            expected_targets = [directory/'predictions.json',directory/'predictions_sha256.json']
        else:
            first = targets[0]
            identifier = first.stem
            check(first.parent==directory/'cache' and first.suffix=='.npz'
                and HEX16.fullmatch(identifier) is not None and identifier in expected_ids,
                'map_transaction_cache_id', path,identifier)
            expected_targets = [directory/'cache'/(identifier+'.npz'),directory/'cache'/(identifier+'.json'),directory/'cache_index.json']
            check(entries[0]['previous_sha256'] is None and entries[1]['previous_sha256'] is None,
                'map_write_once_absent_origin', path)
            check(entries[0]['sha256']==sha(expected_targets[0]) and entries[1]['sha256']==sha(expected_targets[1]),
                'map_transaction_payload_terminal_sha', path)
        check(targets==expected_targets, 'journal_exact_ordered_target_coverage', path)
        values[tid] = dict(path=str(path),journal_sha256=sha(path),body_sha256=journal['body_sha256'],entries=entries)
    stage_children = list(staging.iterdir())
    check({p.name for p in stage_children}==all_ids and all(p.is_dir() for p in stage_children),
        'staging_directories_exact_committed_ids_no_orphan', staging)
    for path in stage_children:
        check(not any(path.iterdir()), 'staging_directory_empty_no_residual_payload', path)
    chains = {}
    for target,rows in edges.items():
        chains[target] = trace_chain(rows,sha(target),target)
    return values,chains


def audit_classification(directory, identity, manifest):
    check(read(directory/'identity.json')==identity, 'subdirectory_identity_exact', directory)
    rows = read(directory/'predictions.json')
    seal = read(directory/'predictions_sha256.json')
    check(len(rows)==1095 and [r['id'] for r in rows]==[r['id'] for r in manifest],
        'classification_prediction_manifest_coverage_order', directory)
    check(set(seal)=={'sha256'} and seal['sha256']==sha(directory/'predictions.json'),
        'classification_signed_prediction_sha', directory)
    check((directory/'predictions.json').read_bytes()==jbytes(rows), 'classification_json_exact_serialization', directory)
    check((directory/'per_image.csv').read_bytes()==csv_bytes(rows), 'classification_csv_exact_prediction_projection', directory)
    values,chains = journals(directory,vsha(identity),'classification',set())
    prediction_chain = chains[str(directory/'predictions.json')]
    seal_chain = chains[str(directory/'predictions_sha256.json')]
    check([r['journal_id'] for r in prediction_chain]==[r['journal_id'] for r in seal_chain],
        'classification_predictions_seal_synchronized_chains', directory)
    prev_prediction,prev_seal = None,None
    for step,count in enumerate(range(2,len(rows)+2,2)):
        count = min(count,len(rows))
        p_sha = bsha(jbytes(rows[:count]))
        s_sha = bsha(jbytes(dict(sha256=p_sha)))
        if step >= len(prediction_chain) or step >= len(seal_chain):
            check(False,'classification_missing_chain_step',directory,step); continue
        p,s = prediction_chain[step],seal_chain[step]
        check((p['previous_sha256'],p['sha256'])==(prev_prediction,p_sha),
            'classification_each_historical_prediction_prefix_sha',str(directory)+':'+str(count))
        check((s['previous_sha256'],s['sha256'])==(prev_seal,s_sha),
            'classification_each_historical_seal_prefix_sha',str(directory)+':'+str(count))
        prev_prediction,prev_seal = p_sha,s_sha
    return dict(journal_count=len(values),prefix_count=len(prediction_chain),
        predictions_sha256=sha(directory/'predictions.json'),seal_sha256=sha(directory/'predictions_sha256.json'),
        chain_journal_ids=[r['journal_id'] for r in prediction_chain],
        journal_inventory_sha256=vsha(values))


def audit_maps(directory, identity, records):
    check(read(directory/'identity.json')==identity, 'subdirectory_identity_exact', directory)
    index = read(directory/'cache_index.json')
    identifiers = [r['id'] for r in records]
    check(list(index)==identifiers and len(index)==len(set(identifiers)), 'map_index_exact_manifest_coverage_order', directory)
    cache_paths = set((directory/'cache').iterdir())
    expected_paths = {directory/'cache'/(i+suffix) for i in identifiers for suffix in ('.json','.npz')}
    check(cache_paths==expected_paths and all(p.is_file() for p in cache_paths),
        'map_cache_exact_no_unknown_unindexed_files', directory)
    for identifier in identifiers:
        entry = index[identifier]
        npz,meta_path = directory/'cache'/(identifier+'.npz'),directory/'cache'/(identifier+'.json')
        meta = read(meta_path)
        check(set(entry)=={'json_sha256','npz_sha256'} and entry['json_sha256']==sha(meta_path)
            and entry['npz_sha256']==sha(npz)==meta['npz_sha256'], 'map_index_metadata_npz_complete_sha_binding', meta_path)
        check(meta['id']==identifier and meta['identity_sha256']==vsha(identity)
            and meta['checkpoint_sha256']==identity['checkpoint_sha256'], 'map_cache_identity_checkpoint_binding', meta_path)
    for json_name,csv_name in (('per_image.json','per_image.csv'),('summary.json','summary.csv')):
        if json_name=='per_image.json':
            fields = ['id','filename','fold','map','pred_cls','vortex_probability','gate']+(
                ['prediction_count','localization_f1','localization_recall','f1','recall'] if directory.name=='strong_arc_negatives'
                else ['prediction_count','gt_count','tp','fp','fn','precision','recall','f1'])
        else:
            fields = ['name','arm','seed','stage','map','gate','fold']+(
                ['image_count','gt_count','localization_f1','localization_recall','f1','recall','candidate_count','fp',
                 'fp_per_image','empty_prediction_rate','classifier_false_positive_count','classifier_fpr','mean_vortex_probability','scope','status']
                if directory.name=='strong_arc_negatives' else
                ['image_count','tp','fp','fn','gt_count','prediction_count','precision','recall','f1','status'])
        check((directory/csv_name).read_bytes()==csv_bytes(read(directory/json_name),fields),
            'map_csv_exact_json_projection', directory/csv_name)
    values,chains = journals(directory,vsha(identity),'map',set(identifiers))
    chain = chains[str(directory/'cache_index.json')]
    previous = None
    prefix = {}
    for position,identifier in enumerate(identifiers):
        prefix[identifier] = index[identifier]
        digest = bsha(jbytes(prefix))
        if position >= len(chain):
            check(False,'map_index_missing_chain_step',directory,position); continue
        row = chain[position]
        check((row['previous_sha256'],row['sha256'])==(previous,digest),
            'map_each_historical_index_prefix_sha',str(directory)+':'+str(position+1))
        entries = values[row['journal_id']]['entries']
        check(entries[0]['target']==str(directory/'cache'/(identifier+'.npz'))
            and entries[1]['target']==str(directory/'cache'/(identifier+'.json'))
            and entries[0]['sha256']==index[identifier]['npz_sha256']
            and entries[1]['sha256']==index[identifier]['json_sha256'],
            'map_index_chain_each_corresponding_payload_pair',str(directory)+':'+identifier)
        previous = digest
    return dict(journal_count=len(values),prefix_count=len(chain),cache_image_count=len(index),
        index_sha256=sha(directory/'cache_index.json'),chain_journal_ids=[r['journal_id'] for r in chain],
        journal_inventory_sha256=vsha(values))


def audit_directory(directory, groups, folds):
    fail_before = len(FAILURES)
    identity = read(directory/'identity.json')
    check(directory==BASE/identity['stage']/identity['arm']/('seed_'+str(identity['seed'])),
        'evaluation_directory_identity', directory)
    completion = read(directory/'completion.json')
    sha(directory/'completion.json')
    check(set(completion)=={'artifacts','checkpoint_sha256','status'} and completion['status']=='complete'
        and completion['checkpoint_sha256']==identity['checkpoint_sha256'], 'completion_schema_status_checkpoint', directory)
    actual_paths = list(directory.rglob('*'))
    all_files = {p for p in actual_paths if p.is_file()}
    check(all(not p.is_symlink() and not(getattr(p.lstat(),'st_file_attributes',0)&0x400)
        for p in actual_paths), 'evaluation_no_symlinks_or_reparse_points', directory)
    check(all(not(p.name.endswith('.tmp') or p.name=='pending.json' or p.suffix=='.payload') for p in all_files),
        'evaluation_no_tmp_pending_residual_payload', directory)
    artifact_paths = []
    for row in completion['artifacts']:
        check(set(row)=={'path','sha256','bytes'}, 'completion_artifact_exact_schema', directory)
        path = safe_path(row['path'],directory,directory)
        artifact_paths.append(path)
        exists = path.is_file()
        check(exists, 'completion_artifact_exists', path)
        if exists:
            check(sha(path)==row['sha256'] and path.stat().st_size==row['bytes'],
                'completion_artifact_bytes_sha', path)
    check(len(artifact_paths)==len(set(artifact_paths)) and set(artifact_paths)==all_files-{directory/'completion.json'},
        'completion_artifacts_exhaustive_no_unknown_extra_file', directory,
        dict(missing=sorted(map(str,(all_files-{directory/'completion.json'})-set(artifact_paths))),
             extra=sorted(map(str,set(artifact_paths)-all_files))))
    expected_files = {directory/name for name in ('identity.json','result.json','completion.json')}
    expected_dirs = {directory/name for name in ('classification','localization','strong_arc_negatives')}
    for sub in ('classification','localization','strong_arc_negatives'):
        d = directory/sub
        names = ('identity.json','predictions.json','predictions_sha256.json','summary.json','per_image.csv') if sub=='classification' else (
            'identity.json','cache_index.json','per_image.json','per_image.csv','boxes_and_matches.json','summary.json','summary.csv')
        expected_files.update(d/name for name in names)
        expected_dirs.update(d/name for name in ('.transactions','.transactions/committed','.transactions/staging'))
        if sub!='classification':
            expected_dirs.add(d/'cache')
            index = read(d/'cache_index.json')
            expected_files.update(d/'cache'/(i+ext) for i in index for ext in ('.json','.npz'))
        for p in (d/'.transactions/committed').iterdir():
            expected_files.add(p); expected_dirs.add(d/'.transactions/staging'/p.stem)
    check(all_files==expected_files, 'evaluation_exact_known_file_schema', directory,
        dict(unknown=sorted(map(str,all_files-expected_files)),missing=sorted(map(str,expected_files-all_files))))
    check({p for p in actual_paths if p.is_dir()}==expected_dirs,
        'evaluation_exact_known_directory_schema_no_orphans', directory)
    localization = groups['localization'] if identity['confirmation_open'] else [r for r in groups['localization'] if r['id'] in folds['development_ids']]
    classification_report = audit_classification(directory/'classification',identity,groups['classification'])
    localization_report = audit_maps(directory/'localization',identity,localization)
    negative_report = audit_maps(directory/'strong_arc_negatives',identity,groups['strong_arc_negatives'])
    result = dict(directory=str(directory),identity_sha256=vsha(identity),completion_sha256=sha(directory/'completion.json'),
        artifact_count=len(artifact_paths),artifact_total_bytes=sum(row['bytes'] for row in completion['artifacts']),
        artifact_inventory_sha256=vsha(completion['artifacts']),classification=classification_report,
        localization=localization_report,strong_arc_negatives=negative_report,
        status='PASS' if len(FAILURES)==fail_before else 'FAIL')
    DIRECTORIES.append(result)
    log('AUDITED '+str(directory.relative_to(ROOT))+' '+result['status']+' artifacts='+str(len(artifact_paths))+
        ' journals='+str(sum(result[k]['journal_count'] for k in ('classification','localization','strong_arc_negatives'))))


def main():
    log('P2 read-only standard-library transaction audit started '+time.strftime('%Y-%m-%d %H:%M:%S'))
    evaluator = ROOT/'code/evaluate_morphology.py'
    check(sha(evaluator)=='7ae9e64322bc4b832056f8839a0b3d6c05cee9722477d0bd1701264f2489820a',
        'frozen_evaluator_sha', evaluator)
    # Parse, never import or execute, the frozen source that defines serialization
    # and signed transactions. Record source function digests as audit evidence.
    source = evaluator.read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    global SOURCE_FUNCTION_SHA256
    SOURCE_FUNCTION_SHA256 = {node.name:bsha(ast.get_source_segment(source,node).encode('utf-8'))
        for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in {
            'canonical','value_sha','_json_bytes','commit_files','recover_transaction','classify',
            'save_map_cache','localization','evaluate_checkpoint','_verify_completed','write_csv'}}
    check(len(SOURCE_FUNCTION_SHA256)==11, 'source_contract_functions_read_as_data', evaluator)
    config = read(ROOT/'config.json')
    check(config.get('evaluation_batch_size',2)==2, 'frozen_classification_batch_size', ROOT/'config.json')
    manifest = read(BASE/'input_manifest.json')
    folds = read(ROOT/'protocol/folds.json')
    groups = {name:[r for r in manifest if r['group']==name]
        for name in ('classification','localization','strong_arc_negatives')}
    check([len(groups[k]) for k in groups]==[1095,39,40], 'input_manifest_group_sizes', BASE/'input_manifest.json')
    selection = read(ROOT/'results/selection.json')
    expected = {('source','source',2026)}|{('screen',arm,2026) for arm in config['arms']}|{
        ('confirmation',r['arm'],r['seed']) for r in selection['confirmation_plan']}|{
        (stage,selection['diagnostic_arm'],2026) for stage in ('mechanism_alpha_0p0','mechanism_alpha_0p25','mechanism_alpha_0p5','mechanism_alpha_0p75')}
    directories = sorted({p.parent for p in BASE.rglob('completion.json')})
    expected_dirs = {BASE/stage/arm/('seed_'+str(seed)) for stage,arm,seed in expected}
    check(set(directories)==expected_dirs and len(directories)==23, 'all_23_planned_evaluation_directories', BASE)
    base_known_dirs = expected_dirs|{p.parent for p in expected_dirs}|{p.parent.parent for p in expected_dirs}
    # Scan the outer stage/arm/seed envelope once. Each evaluation's entire
    # subtree is independently and exhaustively checked below; prune those
    # subtrees here to avoid repeatedly resolving tens of thousands of paths.
    envelope_dirs,envelope_files = set(),set()
    stack = [BASE]
    while stack:
        current = stack.pop()
        for child in current.iterdir():
            if child.is_dir():
                envelope_dirs.add(child)
                if child not in expected_dirs:
                    stack.append(child)
            else:
                envelope_files.add(child)
    check(envelope_dirs==base_known_dirs,
        'evaluation_root_no_unknown_stage_arm_seed_directory', BASE)
    check(envelope_files=={
        BASE/'input_manifest.json',BASE/'preregistered_cases.json'}, 'evaluation_root_no_unknown_extra_file', BASE)
    for path in (ROOT/'config.json',BASE/'input_manifest.json',BASE/'preregistered_cases.json',
            ROOT/'protocol/folds.json',ROOT/'results/selection.json',ROOT/'results/binding.json'):
        sha(path)
    for directory in directories:
        try:
            audit_directory(directory,groups,folds)
        except Exception:
            check(False,'directory_exception',directory,traceback.format_exc())
    for path,(size,modified) in INITIAL_STATS.items():
        st = Path(path).stat()
        check((st.st_size,st.st_mtime_ns)==(size,modified), 'audited_file_unchanged_during_audit', path)


if __name__=='__main__':
    SOURCE_FUNCTION_SHA256 = {}
    try:
        main()
    except Exception:
        check(False,'unhandled_exception','audit',traceback.format_exc())
    report = dict(status='FAIL' if FAILURES else 'PASS',reviewer='independent transaction subagent',
        started_unix=START,elapsed_seconds=time.time()-START,python=sys.executable,python_version=sys.version,
        device='CPU only; standard library; CUDA_VISIBLE_DEVICES empty',script=str(Path(__file__).resolve()),
        script_sha256=bsha(Path(__file__).read_bytes()),checks=dict(COUNTS),check_count=sum(COUNTS.values()),
        failures=FAILURES,failure_count=len(FAILURES),evaluation_count=len(DIRECTORIES),
        committed_journal_count=sum(d[k]['journal_count'] for d in DIRECTORIES
            for k in ('classification','localization','strong_arc_negatives')),
        source_function_sha256=SOURCE_FUNCTION_SHA256,directories=DIRECTORIES,
        evidence_files=FILES,evidence_inventory_sha256=vsha(FILES),
        writes='Only review/p2_transaction_audit.py, .json, .log. No frozen source or results modified.',
        scope='Signed transaction history and exhaustive artifact verification; historical payloads independently reconstructed from final prediction/index prefixes. No evaluator/recovery calls, inference, or GPU use.')
    (REVIEW/'p2_transaction_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    log('FINAL '+report['status']+' evaluations='+str(report['evaluation_count'])+' checks='+str(report['check_count'])+
        ' failures='+str(report['failure_count'])+' committed_journals='+str(report['committed_journal_count'])+
        ' evidence_inventory_sha256='+report['evidence_inventory_sha256'])
    LOG.close()
    sys.exit(1 if FAILURES else 0)
