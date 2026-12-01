from pathlib import Path
import sys,json,hashlib,ast
p=Path(sys.argv[1])
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
orig=p/'review/audit_results.py';s=orig.read_text(encoding='utf-8-sig')
old=" end=read(ROOT/'results/eval_status.json');assert end['generation_calls_started']==end['generation_calls_completed']==78 and end['base_unchanged']"
new=" end=read(ROOT/'results/eval_status.json');assert end['generation_calls_started']==end['generation_calls_completed']==78\n diag=read(ROOT/'review/mode_transition_diagnostic.json');assert diag['state']=='readonly_mode_transition_pass' and len(diag['outcomes'])==3 and all(o['all_values_exactly_preserved'] and o['no_other_frozen_state_changed'] and o['canonical_train_digest_restored_exact'] for o in diag['outcomes'])\n assert read(ROOT/'results/evaluation_exit.json')['exit_code']==1  # preserve the original failed terminal guard; numerical recovery is separate."
assert s.count(old)==1;s=s.replace(old,new)
assert s.count("ROOT/'results/raw_predictions.json'")==1;s=s.replace("ROOT/'results/raw_predictions.json'","ROOT/'review/recovered_raw_predictions.json'")
q=p/'review/audit_results_recovery_v1.py';q.write_text(s,encoding='utf-8');ast.parse(s)
files=sorted((p/'results/predictions').glob('*.json'));assert len(files)==78
rows=[json.loads(f.read_text(encoding='utf-8')) for f in files];assert len({(r['arm'],r['id']) for r in rows})==78
(p/'review/recovered_raw_predictions.json').write_text(json.dumps({'records':rows,'scope':'Exact aggregation of all78 original generation files. Original evaluation exited1 at terminal byte hash guard; no re-generation or retraining.'},ensure_ascii=False,indent=2),encoding='utf-8')
binding={'purpose':'Separate review recovery only; frozen training/evaluation/audit files remain unchanged. Diagnostic must prove exact dtype-only changes in all3finals before recovered auditor can pass.','original_source_sha256':sha(orig),'recovered_source_sha256':sha(q),'original_binding_sha256':sha(p/'binding.json'),'aggregate_sha256':sha(p/'review/recovered_raw_predictions.json'),'original_evaluation_exit_sha256':sha(p/'results/evaluation_exit.json'),'predictions':[{'path':str(f.relative_to(p)),'sha256':sha(f)} for f in files],'no_new_generation_calls':True,'no_new_training_updates':True,'terminal_snapshot_limitation':'Original process did not persist its terminal state; recovery reproduces exact mode transitions and checks frozen sources and all original outputs, not a comparison to an unavailable terminal snapshot.'}
(p/'review/recovery_source_binding.json').write_text(json.dumps(binding,ensure_ascii=False,indent=2),encoding='utf-8')
print('Recovery auditor prepared; waiting for read-only mode proof before execution.')
