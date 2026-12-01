"""Loopback-only, stdlib human review server. Never writes proposal/source data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class ReviewError(Exception):
    def __init__(self, message, status=400):
        self.status = status
        super().__init__(message)


class ReviewStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.manifest_path = self.root / "data" / "manifest.json"

    def manifest(self):
        doc = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        records = doc.get("records", [])
        ids = [str(x["id"]) for x in records]
        if len(ids) != len(set(ids)):
            raise ReviewError("图片清单存在重复编号。", 500)
        for rec in records:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(rec["id"])):
                raise ReviewError("图片编号格式不受支持。", 500)
        return doc

    def item(self, image_id):
        for rec in self.manifest()["records"]:
            if str(rec["id"]) == image_id:
                return rec
        raise ReviewError("图片编号不在本次清单中。", 404)

    def source_path(self, rec):
        path = Path(rec["image_path"])
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        return path.resolve()

    def proposals(self):
        by_id = {}
        errors = []
        for path in sorted((self.root / "proposals").glob("*.json")):
            try:
                raw = path.read_bytes()
                doc = json.loads(raw.decode("utf-8-sig"))
                for rec in doc.get("records", []):
                    image_id = str(rec["image_id"])
                    entry = {"record": rec, "version": {"file": path.name, "file_sha256": digest(raw), "record_sha256": digest(canonical(rec))}}
                    entry["version"]["fingerprint"] = digest(canonical(entry["version"]))
                    if image_id in by_id:
                        if canonical(by_id[image_id]["record"]) != canonical(rec):
                            by_id[image_id]["conflict"] = True
                    else:
                        by_id[image_id] = entry
            except (ValueError, KeyError, OSError) as exc:
                errors.append({"file": path.name, "error": str(exc)})
        return by_id, errors

    def review_dir(self, image_id, validate=True):
        if validate:
            self.item(image_id)
        return self.root / "human_reviews" / image_id

    def latest(self, image_id, validate=True):
        paths = sorted(self.review_dir(image_id, validate).glob("revision_[0-9][0-9][0-9][0-9].json"))
        if not paths:
            return None
        try:
            return json.loads(paths[-1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ReviewError("已有审查记录无法读取，请先检查文件。", 500)

    def detail(self, image_id):
        rec = self.item(image_id)
        proposals, errors = self.proposals()
        entry = proposals.get(image_id)
        public = {k: rec[k] for k in ("id", "index", "filename", "width", "height", "sha256")}
        return {"image": public, "proposal": entry["record"] if entry else None,
                "proposal_version": entry["version"] if entry else None,
                "proposal_conflict": bool(entry and entry.get("conflict")),
                "proposal_source_matches": not entry or entry["record"].get("source_sha256", rec["sha256"]) == rec["sha256"],
                "latest_review": self.latest(image_id), "proposal_load_errors": errors}

    def summary(self):
        doc = self.manifest()
        proposals, errors = self.proposals()
        out = []
        for rec in doc["records"]:
            image_id = str(rec["id"])
            latest = self.latest(image_id, validate=False)
            entry = proposals.get(image_id)
            proposal = entry["record"] if entry else None
            uncertain = bool(proposal and (proposal.get("status") == "uncertain" or any(b.get("certainty") == "suspected" for b in proposal.get("boxes", []))))
            uncertain = uncertain or bool(latest and latest.get("decision") == "uncertain")
            out.append({k: rec[k] for k in ("id", "index", "filename", "width", "height", "sha256")} | {
                "has_proposal": proposal is not None,
                "proposal_status": proposal.get("status") if proposal else None,
                "uncertain": uncertain,
                "review_status": latest.get("status", "unreviewed") if latest else "unreviewed",
                "revision": latest.get("revision", 0) if latest else 0,
            })
        return {"records": out, "total": len(out), "first_batch_indices": doc.get("first_batch_indices", list(range(1, 21))),
                "approved_complete": sum(x["review_status"] == "approved_complete" for x in out),
                "proposal_count": sum(x["has_proposal"] for x in out), "proposal_load_errors": errors,
                "is_synthetic_fixture": doc.get("is_synthetic_fixture") is True}

    @staticmethod
    def validate_boxes(boxes, width, height):
        if not isinstance(boxes, list) or len(boxes) > 200:
            raise ReviewError("候选框列表不正确。")
        cleaned = []
        for box in boxes:
            if not isinstance(box, dict) or box.get("label") != "auroral_vortex":
                raise ReviewError("目标类别不正确。")
            xyxy = box.get("xyxy")
            if not isinstance(xyxy, list) or len(xyxy) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in xyxy):
                raise ReviewError("框坐标必须是四个有限数字。")
            x1, y1, x2, y2 = xyxy
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ReviewError("框坐标必须位于原图内，且宽高大于零。")
            if box.get("certainty") not in ("clear", "suspected"):
                raise ReviewError("请说明目标是否清晰。")
            note = box.get("note", "")
            if not isinstance(note, str) or len(note) > 4000:
                raise ReviewError("单框备注过长。")
            cleaned.append({"xyxy": list(xyxy), "label": "auroral_vortex", "certainty": box["certainty"], "note": note})
        return cleaned

    def save(self, image_id, payload):
        with self.lock:
            rec = self.item(image_id)
            if payload.get("source_sha256") != rec["sha256"]:
                raise ReviewError("原图版本不匹配，请刷新后重新审查。", 409)
            source = self.source_path(rec)
            if not source.is_file() or digest(source.read_bytes()) != rec["sha256"]:
                raise ReviewError("原图内容与清单不一致，已暂停保存。", 409)
            proposals, errors = self.proposals()
            entry = proposals.get(image_id)
            version = entry["version"] if entry else None
            expected = version.get("fingerprint") if version else None
            if payload.get("proposal_fingerprint") != expected:
                raise ReviewError("候选已更新，请刷新并重新核对。", 409)
            if entry and entry.get("conflict"):
                raise ReviewError("该图存在相互冲突的候选，请先解决候选冲突。", 409)
            if entry and entry["record"].get("source_sha256", rec["sha256"]) != rec["sha256"]:
                raise ReviewError("候选所用原图版本与当前清单不一致。", 409)
            previous = self.latest(image_id)
            previous_revision = previous.get("revision", 0) if previous else 0
            if payload.get("base_revision") != previous_revision:
                raise ReviewError("该图已有更新的人工审查，请刷新后再保存。", 409)
            boxes = self.validate_boxes(payload.get("boxes"), rec["width"], rec["height"])
            decision = payload.get("decision")
            if decision not in ("unreviewed", "target_present", "no_target", "uncertain"):
                raise ReviewError("请选择审查结论。")
            complete = payload.get("full_image_checked")
            no_target = payload.get("no_target_explicit")
            if not isinstance(complete, bool) or not isinstance(no_target, bool):
                raise ReviewError("整图检查与无目标确认必须明确选择。")
            if decision == "target_present" and not boxes:
                raise ReviewError("确认有目标时至少保留一个框。")
            if decision == "no_target" and (boxes or not no_target):
                raise ReviewError("无目标结论需要明确确认，并清空框。")
            if decision != "no_target" and no_target:
                raise ReviewError("无目标确认与当前结论冲突。")
            if decision == "unreviewed" and complete:
                raise ReviewError("整图已查漏后还需要明确审查结论。")
            notes = payload.get("notes", "")
            reviewer = payload.get("reviewer", "人工审查")
            if not isinstance(notes, str) or len(notes) > 12000 or not isinstance(reviewer, str) or not (1 <= len(reviewer.strip()) <= 120):
                raise ReviewError("审查备注或审查者名称不正确。")
            approved = complete and ((decision == "target_present" and all(b["certainty"] == "clear" for b in boxes)) or (decision == "no_target" and no_target))
            status = "approved_complete" if approved else "needs_review"
            revision = previous_revision + 1
            if revision > 9999:
                raise ReviewError("审查版本数超出支持范围。", 409)
            changes = {"boxes_changed_from_proposal": boxes != (entry["record"].get("boxes", []) if entry else []),
                       "boxes_added": len(boxes) - len(entry["record"].get("boxes", []) if entry else []),
                       "changed_fields_from_previous": [key for key in ("boxes", "decision", "full_image_checked", "no_target_explicit", "notes", "reviewer")
                                                        if previous is None or previous.get(key) != payload.get(key)]}
            saved = {"schema": "aurora_human_review_v1", "image_id": image_id, "index": rec["index"], "filename": rec["filename"],
                     "width": rec["width"], "height": rec["height"], "source_sha256": rec["sha256"], "source_sha": rec["sha256"],
                     "coordinate_system": "original continuous pixel xyxy, top-left origin, no +1 area",
                     "revision": revision, "previous_revision": previous_revision, "reviewed_at": utc_now(), "reviewer": reviewer.strip(),
                     "review_origin": "human", "status": status, "decision": decision, "full_image_checked": complete,
                     "no_target_explicit": no_target, "boxes": boxes, "notes": notes, "proposal_version": version,
                     "proposal_snapshot": copy.deepcopy(entry["record"]) if entry else None, "changes": changes}
            target_dir = self.review_dir(image_id)
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"revision_{revision:04d}.json"
            # Exclusive creation: even a second process cannot overwrite a revision.
            raw = json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
            try:
                with target.open("xb") as fh:
                    fh.write(raw)
                    fh.flush()
                    os.fsync(fh.fileno())
            except FileExistsError:
                raise ReviewError("审查记录已被更新，请刷新后重试。", 409)
            journal = {"event": "human_review_saved", "image_id": image_id, "index": rec["index"], "revision": revision,
                       "reviewed_at": saved["reviewed_at"], "status": status, "source_sha256": rec["sha256"],
                       "proposal_version": version, "revision_file": str(target.relative_to(self.root)).replace("\\", "/"),
                       "revision_sha256": digest(raw), "changes": changes}
            with (self.root / "human_reviews" / "journal.jsonl").open("ab") as fh:
                fh.write(canonical(journal) + b"\n")
                fh.flush()
                os.fsync(fh.fileno())
            return saved

    def export(self):
        with self.lock:
            records = []
            for rec in self.manifest()["records"]:
                review = self.latest(str(rec["id"]))
                if not review or review.get("status") != "approved_complete":
                    continue
                # Recheck eligibility, never trust a status string on its own.
                boxes = self.validate_boxes(review.get("boxes"), rec["width"], rec["height"])
                eligible = review.get("full_image_checked") is True and review.get("review_origin") == "human" and review.get("source_sha256") == rec["sha256"]
                eligible = eligible and ((review.get("decision") == "target_present" and bool(boxes) and all(b["certainty"] == "clear" for b in boxes)) or
                                         (review.get("decision") == "no_target" and review.get("no_target_explicit") is True and not boxes))
                source = self.source_path(rec)
                if eligible and source.is_file() and digest(source.read_bytes()) == rec["sha256"]:
                    records.append(copy.deepcopy(review))
            return {"schema": "aurora_approved_complete_export_v1", "created_at": utc_now(), "scope_total": len(self.manifest()["records"]),
                    "count": len(records), "qualification": "latest human review; explicit decision; full image checked; only clear boxes or explicitly confirmed no target",
                    "records": records}


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "LocalReview/1.0"

    def log_message(self, fmt, *args):
        print(f"[{utc_now()}] {fmt % args}", flush=True)

    def send_bytes(self, content, content_type, status=200, download=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=200, download=None):
        self.send_bytes(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", status, download)

    def check_host(self):
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host", "") not in allowed:
            raise ReviewError("仅允许通过本机地址访问。", 403)
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{x}" for x in allowed}:
            raise ReviewError("不接受来自其他网页的请求。", 403)

    def do_GET(self):
        try:
            self.check_host()
            path = unquote(urlsplit(self.path).path)
            store = self.server.store
            if path == "/api/manifest":
                self.send_json(store.summary())
            elif path.startswith("/api/item/"):
                self.send_json(store.detail(path.removeprefix("/api/item/")))
            elif path.startswith("/api/image/"):
                rec = store.item(path.removeprefix("/api/image/"))
                source = store.source_path(rec)
                if not source.is_file():
                    raise ReviewError("原图暂时无法读取。", 404)
                mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
                if mime not in {"image/png", "image/jpeg", "image/bmp", "image/gif", "image/webp"}:
                    raise ReviewError("原图格式不受支持。", 415)
                self.send_bytes(source.read_bytes(), mime)
            elif path == "/api/export":
                self.send_json(store.export(), download="approved_complete_reviews.json")
            elif path in {"/", "/index.html", "/app.js", "/styles.css", "/geometry.mjs"}:
                file = store.root / "ui" / ("index.html" if path == "/" else path[1:])
                if not file.is_file():
                    raise ReviewError("界面文件不存在。", 404)
                mime = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css"}[file.suffix]
                self.send_bytes(file.read_bytes(), mime + "; charset=utf-8")
            else:
                raise ReviewError("页面不存在。", 404)
        except ReviewError as exc:
            self.send_json({"error": str(exc)}, exc.status)
        except Exception as exc:
            self.log_message("read failed: %s", exc)
            self.send_json({"error": "读取失败，请检查本地服务记录。"}, 500)

    def do_POST(self):
        try:
            self.check_host()
            path = unquote(urlsplit(self.path).path)
            if not path.startswith("/api/reviews/"):
                raise ReviewError("保存地址不存在。", 404)
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                raise ReviewError("请使用审查页保存。", 415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ReviewError("请求长度不正确。")
            if not 0 < length <= 1_000_000:
                raise ReviewError("请求内容为空或过大。", 413)
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError):
                raise ReviewError("保存内容不正确。")
            if not isinstance(payload, dict):
                raise ReviewError("保存内容不正确。")
            self.send_json({"review": self.server.store.save(path.removeprefix("/api/reviews/"), payload)}, 201)
        except ReviewError as exc:
            self.send_json({"error": str(exc)}, exc.status)
        except Exception as exc:
            self.log_message("save failed: %s", exc)
            self.send_json({"error": "保存失败，请保留当前页面并检查本地服务记录。"}, 500)


def make_server(root, port=7957):
    server = ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
    server.store = ReviewStore(root)
    return server


def main():
    parser = argparse.ArgumentParser(description="本机候选框人工审查；不修改原图、候选或旧标注。")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--port", type=int, default=7957)
    args = parser.parse_args()
    server = make_server(args.root, args.port)
    server.store.manifest()
    print(f"审查入口：http://127.0.0.1:{server.server_port}/", flush=True)
    print("按 Ctrl+C 关闭。人工确认前，候选不属于已批准结果。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
