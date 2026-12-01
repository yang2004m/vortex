"""Prepare separately signed postrun scripts and chart contract before new OOF exists."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from study import *
assert not (ROOT/'results/oof_records.json').exists()
src=STAGE1/'review'
text=(src/'render_stage1.py').read_text(encoding='utf-8')
text=text.replace("'448 augmentation'","'448 path-pair'").replace("'Augment'","'Path-pair'")
text=text.replace('Control and augmentation use','Control and path-pair use')
text=text.replace('Four cases selected by SHA before new training.','Four cases inherited from the SHA selection before stage1 training.')
assert 'augmentation' not in text.lower()
p=ROOT/'review/render_stage2.py';assert not p.exists();p.write_text(text,encoding='utf-8')
p=ROOT/'review/audit_figure_exports.py';assert not p.exists();p.write_bytes((src/'audit_figure_exports.py').read_bytes())
contract=read(src/'postrun_figure_contract.json')
contract.update(created_utc=utc_now(),formal_binding_sha256=sha(ROOT/'results/binding.json'))
contract['caseplates']['columns']=['old448','shape_pair448']
contract['caseplates']['selection']='Exactly the same4inheritedcases as stage1, originally chosen by SHA before either new training; no outcome-based substitution.'
immutable(ROOT/'review/postrun_figure_contract.json',contract)
helpers=Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')
immutable(ROOT/'review/render_binding.json',dict(created_utc=utc_now(),formal_binding=entry(ROOT/'results/binding.json'),
    script=entry(ROOT/'review/render_stage2.py'),export_auditor=entry(ROOT/'review/audit_figure_exports.py'),
    contract=entry(ROOT/'review/postrun_figure_contract.json'),helpers=[entry(p) for p in sorted(helpers.glob('*.py'))]))
immutable(ROOT/'review/postrun_audit_binding.json',dict(created_utc=utc_now(),script=entry(ROOT/'review/audit_stage2.py'),
    separate_matching=entry(PARENT/'review/audit_results_v1.py'),formal_binding=entry(ROOT/'results/binding.json'),
    scope='Same-author local post-exit check, no independent P2 or new model forward.'))
print('Prepared numeric audit,3scientificfigures and4inheritedplates before OOF results. No model forward or optimizer call.',flush=True)
