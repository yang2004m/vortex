"""Small adversarial checks for the independent numerical auditor, CPU only."""
import importlib.util
import json
from pathlib import Path
import numpy as np

p = Path(__file__).with_name('audit_geometry_results.py')
s = importlib.util.spec_from_file_location('p2audit_selftest', p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
pred = [{'box': [2., 0., 12., 10.], 'component_id': 1},
        {'box': [0., 0., 8., 10.], 'component_id': 2}]
gt = [[0., 0., 10., 10.], [4., 0., 14., 10.]]
a = m.assignment(pred, gt)
assert {(j, i) for j, i, v in a} == {(0, 1), (1, 0)}
assert m.assignment([{'box': [0., 0., 5., 10.], 'component_id': 1}], [gt[0]]) == []
assert m.components(np.eye(2, dtype=np.float32)) == [([0., 0., 2., 2.], 2)]
assert m.metrics(1, 2, 3) == dict(tp=1, fp=1, fn=2, prediction_count=2,
                               gt_count=3, precision=.5, recall=1/3, f1=.4)
r = dict(status='PASS', audit_script_sha256=m.sha(p), tests=[
    'max cardinality beats greedy edge', 'strict IoU greater than .5 excludes equality',
    '8-connect diagonal pixels', 'one-to-one count arithmetic'], inference=False)
Path(__file__).with_suffix('.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
print(json.dumps(r))
