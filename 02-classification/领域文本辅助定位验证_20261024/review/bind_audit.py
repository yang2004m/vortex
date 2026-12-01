from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
from metrics import tests
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=tests()
source={"scope":"post-run same-author audit extension; does not modify training binding","files":[{"path":"review/audit_results.py","sha256":sha(ROOT/"review/audit_results.py")}],"metric_fixture_tests":r}
(ROOT/"review/audit_source_binding.json").write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(r))
