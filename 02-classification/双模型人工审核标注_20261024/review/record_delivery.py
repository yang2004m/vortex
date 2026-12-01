import json,sys,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from store import ROOT,digest,read_json,write_json,utc
with urllib.request.urlopen("http://127.0.0.1:7948/api/bootstrap") as f:a=json.load(f)
assert not a["test_mode"] and a["counts"]["reviewed"]==0
for port in (7946,7947):
 with urllib.request.urlopen("http://127.0.0.1:"+str(port)+"/",timeout=3) as f:assert f.status==200
codefiles=[ROOT/"project.json",ROOT/"data/source_index.json",ROOT/"使用说明.md",ROOT/"启动标注台.py",ROOT/"打开标注台.vbs",*sorted((ROOT/"code").glob("*.py")),*sorted((ROOT/"web").glob("*"))]
write_json(ROOT/"review/release_manifest.json",{"created_utc":utc(),"project_id":a["project_id"],"files":[{"path":p.relative_to(ROOT).as_posix(),"sha256":digest(p),"bytes":p.stat().st_size} for p in codefiles]})
write_json(ROOT/"review/delivery_receipt.json",{"status":"complete_local_checks","created_utc":utc(),"url":"http://127.0.0.1:7948/","production_session":89424,"production_server":read_json(ROOT/"state/server_status.json"),"counts_at_handoff":a["counts"],"test_storage_separate":True,"backend_tests":read_json(ROOT/"review/backend_test_receipt.json"),"browser_qa":str(ROOT/"review/browser_qa_receipt.json"),"source_predictions_untouched":True,"prior_7946_and_7947_healthy":True,"new_model_experiments":0,"optimizer_updates":0})
print(json.dumps({"url":"http://127.0.0.1:7948/","production_reviewed":a["counts"]["reviewed"],"total":a["total"],"status":"ready"}))
