"""Isolated QA: never writes human approvals to production storage."""
import csv, hashlib, json, math, sys, time, unittest, uuid, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from store import Store, Conflict, ROOT, digest, read_json, write_json

class ReviewTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.qa=ROOT/"review"/("qa_backend_"+uuid.uuid4().hex[:10])
  cls.s=Store(cls.qa);cls.i=cls.s.records[0]["id"];cls.j=cls.s.records[1]["id"];cls.k=cls.s.records[2]["id"]
 def payload(self,status="accepted",boxes=None,base=0,source="manual"):
  if boxes is None:boxes=[{"x1":10.125,"y1":20.25,"x2":130.75,"y2":240.875}]
  return {"request_id":str(uuid.uuid4()),"base_revision":base,"status":status,"boxes":boxes,"chosen_source":source,"full_image_confirmed":True,"note":"QA only"}
 def test_01_initially_unreviewed(self):
  self.assertEqual(self.s.counts()["reviewed"],0)
  self.assertEqual(self.s.counts()["unreviewed"],3138)
 def test_02_exact_model_and_revision(self):
  bs=self.s.record(self.i)["models"]["qwen"]["boxes"]
  p=self.payload(boxes=bs,source="qwen");a=self.s.save(self.i,p)
  self.assertEqual(a["annotation_origin"],"human_selected_model")
  self.assertEqual([{k:b[k] for k in ("x1","y1","x2","y2")} for b in a["boxes"]],[{k:b[k] for k in ("x1","y1","x2","y2")} for b in bs])
  self.assertEqual(self.s.save(self.i,p)["revision"],1)
  self.assertEqual(len(self.s.history(self.i)),1)
  with self.assertRaises(Conflict):self.s.save(self.i,self.payload(base=0))
  p2=self.payload(base=1,source="qwen");a2=self.s.save(self.i,p2)
  self.assertEqual(a2["revision"],2);self.assertEqual(a2["annotation_origin"],"human_modified_model")
  again=Store(self.qa);self.assertEqual(again.current(self.i),a2)
  self.assertEqual(digest(self.qa/"originals"/(self.i+".jpg")),self.s.record(self.i)["sha256"])
 def test_03_invalid_cannot_create_annotation(self):
  for bad in (float("nan"),float("inf"),True,"3",None):
   p=self.payload();p["boxes"][0]["x1"]=bad
   with self.assertRaises(ValueError):self.s.save(self.j,p)
  for b in ([{"x1":-1,"y1":0,"x2":2,"y2":3}],[{"x1":0,"y1":0,"x2":0,"y2":3}],[{"x1":0,"y1":0,"x2":441,"y2":3}],[]):
   with self.assertRaises(ValueError):self.s.save(self.j,self.payload(boxes=b))
  p=self.payload("negative_confirmed",[]);p["full_image_confirmed"]=False
  with self.assertRaises(ValueError):self.s.save(self.j,p)
  self.assertIsNone(self.s.current(self.j))
 def test_04_negative_skip_not_auto_labels(self):
  a=self.s.save(self.j,self.payload("negative_confirmed",[]))
  self.assertTrue(a["training_eligible"]);self.assertEqual(a["boxes"],[])
  a=self.s.save(self.k,self.payload("skipped",[]));self.assertFalse(a["training_eligible"])
  with self.assertRaises(KeyError):self.s.artifact(self.k,1,"preview.jpg")
  self.assertEqual(self.s.counts()["reviewed"],3)
  self.assertEqual(self.s.counts()["accepted"],1)
  self.assertEqual(self.s.counts()["negative_confirmed"],1)
 def test_05_export_and_coordinate_round_trip(self):
  job=self.s.start_export()
  for _ in range(200):
   job=self.s.export_status(job["id"])
   if job["status"]!="running":break
   time.sleep(.05)
  self.assertEqual(job["status"],"complete",job)
  folder=Path(job["directory"]);a=read_json(folder/"annotations.json")
  self.assertEqual(len(a["images"]),2)
  self.assertEqual({v["image_id"] for v in a["images"]},{self.i,self.j})
  self.assertEqual((folder/"labels"/(self.j+".txt")).read_text(),"")
  coco=read_json(folder/"annotations_coco.json");self.assertEqual(len(coco["annotations"]),1)
  image_by_id={r["id"]:r for r in coco["images"]}
  box=coco["annotations"][0];self.assertEqual(image_by_id[box["image_id"]]["source_image_id"],self.i)
  self.assertEqual(box["bbox"],[10.125,20.25,120.625,220.625])
  yolo=(folder/"labels"/(self.i+".txt")).read_text().split()
  cls,cx,cy,w,h=map(float,yolo)
  recovered=[(cx-w/2)*440,(cy-h/2)*440,(cx+w/2)*440,(cy+h/2)*440]
  for x,y in zip(recovered,[10.125,20.25,130.75,240.875]):self.assertAlmostEqual(x,y,places=7)
  with (folder/"boxes.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
  self.assertEqual(float(rows[0]["x1"]),10.125)
  for item in a["images"]:self.assertEqual(digest(folder/"images"/(item["image_id"]+".jpg")),item["image_sha256"])
  for v in read_json(folder/"manifest.json")["files"]:self.assertEqual(digest(folder/v["path"]),v["sha256"])
  with zipfile.ZipFile(job["zip_path"]) as z:self.assertIsNone(z.testzip())
 def test_06_path_and_idempotency_protection(self):
  with self.assertRaises(KeyError):self.s.record("../")
  with self.assertRaises(KeyError):self.s.artifact(self.i,2,"../../project.json")
  p=self.payload(base=2);self.s.save(self.i,p)
  p["note"]="different"
  with self.assertRaises(Conflict):self.s.save(self.i,p)
  self.assertEqual(self.s.history(self.i)[0]["revision"],3)

if __name__=="__main__":
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(ReviewTests)
 r=unittest.TextTestRunner(verbosity=2).run(suite)
 write_json(ROOT/"review/backend_test_receipt.json",{"status":"PASS" if r.wasSuccessful() else "FAIL","tests":r.testsRun,"failures":len(r.failures),"errors":len(r.errors),"qa_storage":str(ReviewTests.qa),"production_annotations_created":0,"optimizer_updates":0})
 sys.exit(0 if r.wasSuccessful() else 1)
