from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"review"))
from audit_results import independent_boxes,independent_match
sys.path.insert(0,str(ROOT/"code"))
from metrics import parse,match,tests
fixtures=["[]","[[0,0,1000,1000]]","[[true,0,2,2]]","[[0,0,NaN,9]]","[[0,0,10,10],[20,20,50,50]]","[0,0,1000,1000]","bad","[[0,0,10,10],false]"]
for raw in fixtures:
 a,valid=independent_boxes(raw,440,440);b=parse(raw,440,440)
 assert a==b["boxes"] and valid==b["schema_ok"]
pairs=[([],[]),([] ,[[0,0,1,1]]),([[0,0,2,1]],[[0,0,1,1]]),([[0,0,1,1],[0,0,1,1]],[[0,0,1,1]]),([[0,0,1,1],[3,3,4,4]],[[3,3,4,4],[0,0,1,1]])]
for pred,gt in pairs:
 for t in (.3,.5,.7):
  a,_=independent_match(pred,gt,t);b=match(pred,gt,t)
  assert all(a[k]==b[k] for k in ["tp","fp","fn","missed_gt","unmatched_pred"])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[ROOT/"review"/x for x in ["audit_results.py","visual_cases.json","gallery.html","gallery.js"]]
binding={"scope":"same-author local post-run audit and visual extension; training binding unchanged","files":[{"path":p.relative_to(ROOT).as_posix(),"sha256":sha(p)} for p in files],"metric_fixture_tests":tests(),"independent_numpy_decoder_fixtures":len(fixtures),"independent_numpy_match_fixtures":len(pairs)*3,"preimport_failure_preserved":"logs/audit_stderr.log; implementation_history/audit_before_import_path_fix.py"}
(ROOT/"review/audit_source_binding.json").write_text(json.dumps(binding,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"state":"PASS","decode_cases":8,"match_cases":15}))
