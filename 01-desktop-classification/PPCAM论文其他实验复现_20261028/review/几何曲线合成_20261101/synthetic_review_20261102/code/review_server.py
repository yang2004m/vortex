"""Loopback-only review of immutable procedural pilot; no model dependencies."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PILOT = ROOT.parent / "pilot_v2_seed26"
FIRST = ["S_001", "S_002", "S_005", "S_009", "S_013", "S_016", "S_020", "S_023", "SP_001", "SP_004", "SP_008", "SP_010", "SP_013", "SP_016", "SP_020", "SP_023"]
FAMILIES = {"s_curve": "S形/局部折返", "spiral_curve": "开口卷入/螺旋", "ordinary_arc": "普通弧（几何对照）", "crossing_curves": "交叉曲线（几何对照）", "disconnected_bend": "断裂弯曲（几何对照）"}
ISSUES = {"shape", "turns", "width", "brightness", "background", "box", "too_regular", "other"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ReviewError(Exception):
    def __init__(self, message, status=400):
        self.status = status
        super().__init__(message)


class Store:
    def __init__(self, pilot=PILOT, root=ROOT, review_origin="user_submitted_local_review"):
        self.pilot, self.root = Path(pilot).resolve(), Path(root).resolve()
        self.lock = threading.RLock()
        self.review_origin = review_origin
        self.manifest_file = self.pilot / "geometry_manifest.json"
        raw = self.manifest_file.read_bytes()
        self.manifest_sha = sha(raw)
        self.records = json.loads(raw.decode("utf-8"))["records"]
        self.byid = {r["id"]: r for r in self.records}
        if len(self.byid) != len(self.records):
            raise ReviewError("合成清单存在重复编号。", 500)

    def record(self, ident):
        if ident not in self.byid:
            raise ReviewError("样本不在本次清单中。", 404)
        return self.byid[ident]

    def latest(self, ident):
        self.record(ident)
        files = sorted((self.root / "reviews" / ident).glob("revision_[0-9][0-9][0-9][0-9].json"))
        return json.loads(files[-1].read_text(encoding="utf-8")) if files else None

    def summary(self):
        rows = []
        for i, rec in enumerate(self.records, 1):
            review = self.latest(rec["id"])
            rows.append({"id": rec["id"], "index": i, "family": rec["curve_family"], "family_label": FAMILIES[rec["curve_family"]], "decision": review["decision"] if review else None})
        return {"total": len(rows), "reviewed": sum(r["decision"] is not None for r in rows), "records": rows, "first_ids": [x for x in FIRST if x in self.byid], "dataset_sha256": self.manifest_sha}

    def detail(self, ident):
        rec = self.record(ident)
        return {"id": ident, "family_label": FAMILIES[rec["curve_family"]], "curve_family": rec["curve_family"], "width": rec["width"], "height": rec["height"], "original_bbox": rec["bbox_xyxy_continuous"], "centerline_xy": rec["centerline_xy"], "shape_target_present": rec["shape_target_present"], "latest": self.latest(ident), "manifest_sha256": self.manifest_sha}

    def image(self, ident, domain):
        rec = self.record(ident)
        if domain not in ("clean", "auroral"):
            raise ReviewError("图片版本不正确。", 404)
        path = (self.pilot / rec["views"][domain]["path"]).resolve()
        if not path.is_relative_to(self.pilot):
            raise ReviewError("图片路径无效。", 500)
        raw = path.read_bytes()
        if sha(raw) != rec["views"][domain]["sha256"]:
            raise ReviewError("图片内容发生变化，暂停读取。", 409)
        return raw

    def save(self, ident, payload):
        with self.lock:
            rec = self.record(ident)
            if payload.get("manifest_sha256") != self.manifest_sha or sha(self.manifest_file.read_bytes()) != self.manifest_sha:
                raise ReviewError("样本清单版本变化，请先刷新。", 409)
            self.image(ident, "clean")
            self.image(ident, "auroral")
            old = self.latest(ident)
            base = old["revision"] if old else 0
            if payload.get("base_revision") != base:
                raise ReviewError("这张样本已有新的审查记录，请刷新后再保存。", 409)
            decision = payload.get("decision")
            if decision not in ("keep", "revise", "exclude"):
                raise ReviewError("请先选择保留、需要调整或剔除。")
            issues = payload.get("issues", [])
            if not isinstance(issues, list) or any(x not in ISSUES for x in issues) or len(issues) != len(set(issues)):
                raise ReviewError("调整项无效。")
            notes = payload.get("notes", "")
            if not isinstance(notes, str) or len(notes) > 5000:
                raise ReviewError("备注格式不正确或过长。")
            box_review = payload.get("box_review")
            if box_review not in ("unreviewed", "acceptable", "needs_change", "not_applicable"):
                raise ReviewError("框范围结论无效。")
            bbox = payload.get("suggested_bbox")
            if bbox is not None:
                if not isinstance(bbox, list) or len(bbox) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in bbox):
                    raise ReviewError("坐标应为四个有限数字。")
                x1, y1, x2, y2 = bbox
                if not (0 <= x1 < x2 <= rec["width"] and 0 <= y1 < y2 <= rec["height"]):
                    raise ReviewError("坐标必须在图片范围内并有正面积。")
            if box_review == "acceptable" and bbox != rec["bbox_xyxy_continuous"]:
                raise ReviewError("坐标已改动，请把框结论改为需要调整。")
            if base >= 9999:
                raise ReviewError("审查版本已达上限。", 409)
            result = {"schema": "synthetic_morphology_review_v1", "image_id": ident, "revision": base + 1, "previous_revision": base, "saved_utc": now(), "decision": decision, "issues": issues, "notes": notes, "box_review": box_review, "original_bbox": rec["bbox_xyxy_continuous"], "suggested_bbox": bbox, "bbox_changed": bbox != rec["bbox_xyxy_continuous"], "manifest_sha256": self.manifest_sha, "image_sha256": {k: v["sha256"] for k, v in rec["views"].items()}, "review_origin": self.review_origin, "purpose": "prototype selection and generator calibration, not physical-aurora ground truth or training permission"}
            folder = self.root / "reviews" / ident
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f'revision_{base+1:04d}.json'
            raw = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
            try:
                with target.open("xb") as f:
                    f.write(raw)
                    f.flush()
                    import os
                    os.fsync(f.fileno())
            except FileExistsError:
                raise ReviewError("已有相同版本，请刷新后再保存。", 409)
            with (self.root / "reviews" / "journal.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"saved_utc": result["saved_utc"], "image_id": ident, "revision": base + 1, "decision": decision, "path": str(target.relative_to(self.root)), "sha256": sha(raw)}, ensure_ascii=False) + "\n")
                f.flush()
                import os
                os.fsync(f.fileno())
            return result

    def export(self):
        return {"schema": "synthetic_morphology_review_export_v1", "created_utc": now(), "manifest_sha256": self.manifest_sha, "total": len(self.records), "records": [r for ident in self.byid if (r := self.latest(ident)) is not None], "training_started_by_export": False}


def make_handler(store, token, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, data, kind="application/json; charset=utf-8", attachment=False):
            if isinstance(data, (dict, list)):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            elif isinstance(data, str):
                data = data.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if attachment:
                self.send_header("Content-Disposition", 'attachment; filename="synthetic_review_export.json"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path == "/":
                    self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif path == "/api/manifest":
                    self.send(200, store.summary() | {"csrf_token": token})
                elif path == "/api/export":
                    self.send(200, store.export(), attachment=True)
                elif path.startswith("/api/item/"):
                    self.send(200, store.detail(path.removeprefix("/api/item/")))
                elif path.startswith("/image/"):
                    parts = path.split("/")
                    if len(parts) != 4:
                        raise ReviewError("图片地址无效。", 404)
                    self.send(200, store.image(parts[2], parts[3]), "image/png")
                else:
                    raise ReviewError("页面不存在。", 404)
            except ReviewError as e:
                self.send(e.status, {"error": str(e)})
            except Exception as e:
                self.log_error("%s", str(e))
                self.send(500, {"error": "读取失败，审查记录未修改。"})

        def do_POST(self):
            try:
                path = urlsplit(self.path).path
                if not path.startswith("/api/review/"):
                    raise ReviewError("接口不存在。", 404)
                if self.headers.get("X-Review-Token") != token:
                    raise ReviewError("页面会话已变化，请刷新。", 403)
                origin = self.headers.get("Origin")
                if origin is not None and origin != f"http://127.0.0.1:{port}":
                    raise ReviewError("只允许本地审查页提交。", 403)
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ReviewError("提交格式无效。", 415)
                length = int(self.headers.get("Content-Length", "0"))
                if not (0 < length <= 65536):
                    raise ReviewError("提交内容大小无效。", 413)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ReviewError("提交内容无效。")
                saved = store.save(path.removeprefix("/api/review/"), payload)
                self.send(200, {"saved": saved, "summary": store.summary()})
            except ReviewError as e:
                self.send(e.status, {"error": str(e)})
            except (ValueError, json.JSONDecodeError):
                self.send(400, {"error": "提交数据无法读取。"})
            except Exception as e:
                self.log_error("%s", str(e))
                self.send(500, {"error": "保存发生错误，请刷新核对最新记录。"})
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17961)
    args = parser.parse_args()
    store = Store()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, secrets.token_urlsafe(32), args.port))
    print(json.dumps({"event": "review_server_started", "url": f"http://127.0.0.1:{args.port}/", "samples": len(store.records), "pid": __import__("os").getpid(), "started_utc": now()}, ensure_ascii=False), flush=True)
    server.serve_forever()
