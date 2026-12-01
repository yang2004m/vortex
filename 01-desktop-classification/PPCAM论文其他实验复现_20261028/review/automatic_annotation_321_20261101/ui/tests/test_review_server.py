"""Synthetic-only validation. Real manifest/proposals/reviews are never written."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zlib

UI = Path(__file__).resolve().parents[1]
ROOT = UI.parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("review_server", ROOT / "code" / "review_server.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def synthetic_png(width=200, height=120):
    def chunk(kind, content):
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))
    rows = []
    for y in range(height):
        row = bytearray(b"\x00")
        for x in range(width):
            inside = 30 <= x < 80 and 20 <= y < 60
            row.extend((40, 205, 180) if inside else (15 + x // 6, 25 + y // 5, 40))
        rows.append(row)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def build_fixture(root):
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    records, proposals = [], []
    statuses = ["candidate", "no_target_suggested", "uncertain"]
    for i, status in enumerate(statuses, 1):
        image_id = f"synthetic_{i}"
        image = root / "images" / f"{image_id}.png"
        image.write_bytes(synthetic_png())
        sha = hashlib.sha256(image.read_bytes()).hexdigest()
        records.append({"id":image_id, "index":i, "filename":f"合成样例_{i}_非实际数据.png", "image_path":str(image.resolve()), "width":200, "height":120, "sha256":sha})
        boxes = [] if i == 2 else [{"xyxy":[30,20,80,60], "label":"auroral_vortex", "certainty":"suspected" if i == 3 else "clear", "note":"合成测试框"}]
        proposals.append({"image_id":image_id, "index":i, "status":status, "boxes":boxes,
                          "source_sha256":sha, "notes":"仅用于验证审查界面；这不是实际极光图像。"})
    write_json(root / "data" / "manifest.json", {"is_synthetic_fixture":True,"records":records,"first_batch_indices":[1,2,3]})
    write_json(root / "proposals" / "synthetic.json", {"records":proposals})
    (root / "ui").mkdir(exist_ok=True)
    for name in ("index.html", "app.js", "styles.css", "geometry.mjs"):
        shutil.copyfile(UI / name, root / "ui" / name)
    return root


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="synthetic_", dir=UI / ".test_runs")
        self.root = build_fixture(Path(self.tmp.name))
        self.store = module.ReviewStore(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def payload(self, image_id="synthetic_1", **changes):
        detail = self.store.detail(image_id)
        payload = {"source_sha256":detail["image"]["sha256"], "proposal_fingerprint":detail["proposal_version"]["fingerprint"] if detail["proposal_version"] else None,
                   "base_revision":detail["latest_review"]["revision"] if detail["latest_review"] else 0,
                   "decision":"target_present", "full_image_checked":False, "no_target_explicit":False,
                   "boxes":detail["proposal"]["boxes"] if detail["proposal"] else [], "notes":"合成测试", "reviewer":"合成测试程序"}
        payload.update(changes)
        return payload

    def rejects(self, image_id, payload, code=400):
        with self.assertRaises(module.ReviewError) as caught:
            self.store.save(image_id, payload)
        self.assertEqual(caught.exception.status, code)

    def test_initially_no_approved_data(self):
        self.assertEqual(self.store.export()["records"], [])
        self.assertEqual(self.store.summary()["total"], 3)
        self.assertFalse((self.root / "human_reviews").exists())

    def test_accepting_boxes_does_not_complete_full_image(self):
        review = self.store.save("synthetic_1", self.payload())
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(self.store.export()["count"], 0)

    def test_clear_boxes_and_explicit_full_check_are_approved(self):
        review = self.store.save("synthetic_1", self.payload(full_image_checked=True))
        self.assertEqual(review["status"], "approved_complete")
        exported = self.store.export()
        self.assertEqual(exported["count"], 1)
        self.assertEqual(exported["records"][0]["image_id"], "synthetic_1")

    def test_suspected_boxes_cannot_complete(self):
        review = self.store.save("synthetic_3", self.payload("synthetic_3", full_image_checked=True))
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(self.store.export()["count"], 0)

    def test_empty_and_unreviewed_are_not_negative(self):
        self.rejects("synthetic_2", self.payload("synthetic_2"))
        review = self.store.save("synthetic_2", self.payload("synthetic_2", decision="unreviewed"))
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(self.store.export()["records"], [])

    def test_no_target_requires_both_explicit_confirmation_and_full_check(self):
        self.rejects("synthetic_2", self.payload("synthetic_2", decision="no_target", full_image_checked=True))
        review = self.store.save("synthetic_2", self.payload("synthetic_2", decision="no_target", no_target_explicit=True))
        self.assertEqual(review["status"], "needs_review")
        review = self.store.save("synthetic_2", self.payload("synthetic_2", decision="no_target", no_target_explicit=True, full_image_checked=True))
        self.assertEqual(review["status"], "approved_complete")
        self.assertEqual(self.store.export()["count"], 1)

    def test_uncertain_with_no_boxes_is_never_negative(self):
        review = self.store.save("synthetic_2", self.payload("synthetic_2", decision="uncertain", full_image_checked=True))
        self.assertEqual(review["status"], "needs_review")
        self.assertEqual(self.store.export()["count"], 0)

    def test_revisions_and_journal_append_preserving_proposal(self):
        proposal_path = self.root / "proposals" / "synthetic.json"
        original = proposal_path.read_bytes()
        self.store.save("synthetic_1", self.payload(full_image_checked=True))
        revision1 = self.root / "human_reviews" / "synthetic_1" / "revision_0001.json"
        before = revision1.read_bytes()
        self.store.save("synthetic_1", self.payload(decision="uncertain"))
        self.assertEqual(revision1.read_bytes(), before)
        self.assertTrue((revision1.parent / "revision_0002.json").is_file())
        self.assertEqual(proposal_path.read_bytes(), original)
        journal = (self.root / "human_reviews" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(x)["revision"] for x in journal], [1,2])
        self.assertEqual(self.store.export()["count"], 0, "latest pending review supersedes old approval")

    def test_stale_review_revision_rejected(self):
        payload = self.payload()
        self.store.save("synthetic_1", payload)
        self.rejects("synthetic_1", payload, 409)

    def test_source_hash_and_changed_source_rejected(self):
        self.rejects("synthetic_1", self.payload(source_sha256="bad"), 409)
        source = self.store.source_path(self.store.item("synthetic_1"))
        source.write_bytes(source.read_bytes()+b"changed")
        self.rejects("synthetic_1", self.payload(), 409)

    def test_proposal_refresh_and_stale_fingerprint_rejected(self):
        payload = self.payload()
        path = self.root / "proposals" / "synthetic.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["records"][0]["notes"] = "新版本"
        write_json(path, data)
        self.rejects("synthetic_1", payload, 409)
        self.assertEqual(self.store.detail("synthetic_1")["proposal"]["notes"], "新版本")

    def test_conflicting_proposal_cannot_be_saved(self):
        proposal = self.store.detail("synthetic_1")["proposal"].copy()
        proposal["notes"] = "冲突版本"
        write_json(self.root / "proposals" / "z_conflict.json", {"records":[proposal]})
        self.assertTrue(self.store.detail("synthetic_1")["proposal_conflict"])
        self.rejects("synthetic_1", self.payload(), 409)

    def test_wrong_proposal_source_is_rejected(self):
        path=self.root / "proposals" / "synthetic.json"
        data=json.loads(path.read_text(encoding="utf-8"))
        data["records"][0]["source_sha256"]="bad"
        write_json(path,data)
        self.assertFalse(self.store.detail("synthetic_1")["proposal_source_matches"])
        self.rejects("synthetic_1",self.payload(),409)

    def test_invalid_coordinates_rejected_and_edges_accepted(self):
        for coords in ([-1,0,10,10], [0,0,201,20], [20,10,10,20], [0,0,0,10], [0,0,float("nan"),10], [0,0,10,float("inf")], [True,0,10,10]):
            box={"xyxy":coords,"label":"auroral_vortex","certainty":"clear","note":""}
            self.rejects("synthetic_1",self.payload(boxes=[box]))
        box={"xyxy":[0,0,200,120],"label":"auroral_vortex","certainty":"clear","note":""}
        self.assertEqual(self.store.save("synthetic_1",self.payload(boxes=[box]))["boxes"][0]["xyxy"],[0,0,200,120])

    def test_manual_review_allowed_without_arrived_proposal(self):
        (self.root / "proposals" / "synthetic.json").unlink()
        box={"xyxy":[30,20,80,60],"label":"auroral_vortex","certainty":"clear","note":"人工画框"}
        review=self.store.save("synthetic_1",self.payload(boxes=[box],full_image_checked=True))
        self.assertIsNone(review["proposal_snapshot"])
        self.assertEqual(review["status"],"approved_complete")

    def test_export_rechecks_original_content(self):
        self.store.save("synthetic_1",self.payload(full_image_checked=True))
        source=self.store.source_path(self.store.item("synthetic_1"))
        source.write_bytes(b"changed")
        self.assertEqual(self.store.export()["count"],0)


class HttpTests(StoreTests):
    def setUp(self):
        super().setUp()
        self.server=module.make_server(self.root,0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.url=f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        super().tearDown()

    def request(self,path,data=None,headers=None):
        request=urllib.request.Request(self.url+path,data=json.dumps(data).encode() if data is not None else None,headers=headers or ({"Content-Type":"application/json"} if data is not None else {}))
        return urllib.request.urlopen(request)

    def test_http_roundtrip_and_allowlisted_images(self):
        with self.request("/") as response:
            self.assertIn("候选框审查",response.read().decode())
            self.assertIn("default-src 'self'",response.headers["Content-Security-Policy"])
        with self.request("/api/image/synthetic_1") as response:
            self.assertEqual(response.headers["Content-Type"],"image/png")
            self.assertTrue(response.read().startswith(b"\x89PNG"))
        for path in ("/api/image/../../data/manifest.json","/api/image/%2e%2e%2fdata%2fmanifest.json","/data/manifest.json"):
            with self.assertRaises(urllib.error.HTTPError) as caught:self.request(path)
            self.assertEqual(caught.exception.code,404)
        with self.request("/api/reviews/synthetic_1",self.payload(full_image_checked=True)) as response:
            self.assertEqual(response.status,201)
            self.assertEqual(json.load(response)["review"]["status"],"approved_complete")
        with self.request("/api/export") as response:
            self.assertEqual(json.load(response)["count"],1)
            self.assertIn("attachment",response.headers["Content-Disposition"])

    def test_external_origin_and_host_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/reviews/synthetic_1",self.payload(),{"Content-Type":"application/json","Origin":"https://unrelated.invalid"})
        self.assertEqual(caught.exception.code,403)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/manifest",headers={"Host":"unrelated.invalid"})
        self.assertEqual(caught.exception.code,403)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--serve-fixture",action="store_true")
    parser.add_argument("--port",type=int,default=17957)
    args=parser.parse_args()
    if args.serve_fixture:
        root=build_fixture(UI / "synthetic_fixture")
        print(f"SYNTHETIC FIXTURE ONLY: http://127.0.0.1:{args.port}/",flush=True)
        module.make_server(root,args.port).serve_forever()
        return
    (UI / ".test_runs").mkdir(exist_ok=True)
    suite=unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(StoreTests))
    # Only HTTP-specific tests here; inherited store tests already ran above.
    suite.addTests(HttpTests(name) for name in ("test_http_roundtrip_and_allowlisted_images","test_external_origin_and_host_rejected"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write_json(UI / "tests" / "validation_result.json", {"synthetic_only":True,"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"successful":result.wasSuccessful(),"real_data_modified":False})
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=="__main__":main()
