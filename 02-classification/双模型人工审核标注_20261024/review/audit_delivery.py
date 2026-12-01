import csv,json,sys,urllib.request,urllib.error,uuid,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from store import ROOT,Store,digest,read_json,write_json,utc
base="http://127.0.0.1:7949"
def http(path,body=None,headers=None):
 data=None if body is None else json.dumps(body).encode()
 request=urllib.request.Request(base+path,data=data,headers=headers or {})
 try:
  with urllib.request.urlopen(request) as f:return f.status,json.loads(f.read())
 except urllib.error.HTTPError as e:return e.code,json.loads(e.read())
code,b=http("/api/bootstrap");assert code==200 and b["test_mode"]
i=Store(ROOT/"review/qa_browser").records[0]["id"]
body={"request_id":str(uuid.uuid4()),"base_revision":0,"status":"accepted","chosen_source":"manual","boxes":[{"x1":1,"y1":1,"x2":30,"y2":30}],"full_image_confirmed":True}
assert http("/api/save/"+i,body,{"Content-Type":"application/json"})[0]==403
assert http("/api/save/"+i,body,{"Content-Type":"application/json","X-Review-Token":b["token"],"Origin":"http://example.org"})[0]==403
assert http("/api/save/"+i,body,{"Content-Type":"application/json","X-Review-Token":b["token"]})[0]==409
a=Store(ROOT/"review/qa_browser")
manual=a.get_revision(i,2)
assert [manual["boxes"][0][k] for k in ("x1","y1","x2","y2")]==[206.5,195.25,288.75,279.125]
assert manual["annotation_origin"]=="human_drawn"
assert a.get_revision(i,1)["annotation_origin"]=="human_selected_model"
assert a.current(i)["chosen_source"]=="detector"
j=a.records[1]["id"];assert len(a.current(j)["boxes"])==2
receipt=sorted((a.storage/"exports").glob("*.receipt.json"))[-1]
e=read_json(receipt);assert e["status"]=="complete" and e["images"]==2 and e["boxes"]==3
folder=Path(e["directory"]);m=read_json(folder/"manifest.json")
for f in m["files"]:assert digest(folder/f["path"])==f["sha256"]
annotations=read_json(folder/"annotations.json")["images"]
assert {x["image_id"] for x in annotations}=={i,j}
for x in annotations:assert digest(folder/"images"/(x["image_id"]+".jpg"))==a.record(x["image_id"])["sha256"]
with zipfile.ZipFile(e["zip_path"]) as z:assert z.testzip() is None
assert digest(Path(a.config["source_root"])/"reproduction_manifest.json")==a.config["source_manifest_sha256"]
formal=Store();assert formal.counts()["reviewed"]==0
write_json(ROOT/"review/browser_qa_receipt.json",{
 "status":"PASS","completed_utc":utc(),"same_author_local_check":True,
 "ui_checked":["Qwen adoption and save","manual drag drawing","move existing box","resize selected southeast handle at 125%","precise decimal coordinate editing","reload restores unsaved draft","save then reload revision","dedicated model two-box adoption","training ZIP export success visible in browser"],
 "ui_revision_cases":{"first":i,"Qwen_revision":1,"manual_revision":2,"manual_xyxy":[206.5,195.25,288.75,279.125],"later_dedicated_revision":3,"second":j,"second_box_count":2},
 "visual_preview_actually_opened":str(a.artifact(i,2,"preview.jpg")),
 "visual_observation":"440x440 clean frame preserved; yellow manual rectangle encloses the central curved structure at the recorded coordinates; this is a UI test, not expert truth.",
 "export_receipt":str(receipt),"export_images":2,"export_boxes":3,
 "security":{"missing_token":403,"cross_origin":403,"stale_revision":409},
 "source_manifest_unchanged":True,"formal_counts_before_handoff":formal.counts(),
 "production_annotations_created_by_tests":0,"optimizer_updates":0})
print(json.dumps({"status":"PASS","export_images":2,"export_boxes":3,"production_reviewed":0}))
