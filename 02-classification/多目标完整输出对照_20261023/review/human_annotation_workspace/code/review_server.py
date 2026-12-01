"""Local human annotation UI. Reads source images; writes only this bridge's review data.

Run: python -B code/review_server.py --port 7931
No annotation is completed automatically by this server.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import signal
import socket
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

import bridge_common
from bridge_common import ROOT, atomic_json, load_protocol, sha256, validate_annotation

HOST = "127.0.0.1"
MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_IMAGE_BYTES = 100 * 1024 * 1024
STATUSES = ("unreviewed", "draft", "complete", "uncertain")
LOG = logging.getLogger("human_annotation")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class APIError(Exception):
    def __init__(self, status, message, **details):
        super().__init__(message)
        self.status = status
        self.details = details


class ReviewStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.candidates_path = ROOT / "data" / "candidates.json"
        self.annotations_path = ROOT / "data" / "annotations.json"
        self.history_dir = ROOT / "review" / "annotation_history"
        self.definition_version = load_protocol()["annotation"]["definition_version"]
        self.candidates_document = read_json(self.candidates_path)
        if self.candidates_document.get("schema_version") != 1:
            raise ValueError("Unsupported candidate schema version")
        rows = self.candidates_document.get("records")
        if not isinstance(rows, list):
            raise ValueError("Candidate records must be a list")
        self.candidates = {}
        for row in rows:
            item_id = row.get("id")
            if (not isinstance(item_id, str) or not item_id or len(item_id) > 200
                    or any(c in item_id for c in "/\\\x00\r\n")):
                raise ValueError("Invalid candidate ID")
            if item_id in self.candidates:
                raise ValueError("Duplicate candidate ID")
            if any(isinstance(row.get(k), bool) or not isinstance(row.get(k), int)
                   or row[k] <= 0 for k in ("width", "height")):
                raise ValueError("Invalid original image dimensions")
            if not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", "")):
                raise ValueError("Invalid candidate SHA256")
            source = Path(row["path"])
            if not source.is_absolute():
                source = ROOT / source
            # These paths come only from the prepared, trusted ID mapping. Some
            # read-only source folders allow reading but deny Windows realpath.
            # File existence, size and actual content hash are verified below.
            if not source.is_file() or source.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Invalid or oversized candidate image: " + item_id)
            if sha256(source) != row["sha256"]:
                raise ValueError("Candidate image changed: " + item_id)
            self.candidates[item_id] = {**row, "path": source}
        self._read_annotations()

    def _read_annotations(self):
        """Reload every operation so edits from another process cannot be lost."""
        document = read_json(self.annotations_path)
        if document.get("schema_version") != 1:
            raise ValueError("Unsupported annotation schema version")
        if document.get("definition_version") != self.definition_version:
            raise ValueError("Annotation definition version differs from the protocol")
        rows = document.get("records")
        if not isinstance(rows, list):
            raise ValueError("Annotation records must be a list")
        annotations = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("id") not in self.candidates:
                raise ValueError("Unknown annotation ID in saved data")
            if row["id"] in annotations:
                raise ValueError("Duplicate annotation ID in saved data")
            annotations[row["id"]] = validate_annotation(row, self.candidates[row["id"]])
        if set(annotations) != set(self.candidates):
            raise ValueError("Annotations must correspond exactly to candidate IDs")
        self.document = document
        self.annotations = annotations
        # A file fingerprint catches external edits that reuse a revision number.
        self.document_sha256 = sha256(self.annotations_path)

    def _progress(self):
        counts = {s: sum(a["status"] == s for a in self.annotations.values()) for s in STATUSES}
        completed = [a for a in self.annotations.values() if a["status"] == "complete"]
        return {"total": len(self.candidates), **counts, **self.freeze_status(),
                "completed_positive": sum(bool(a["boxes"]) for a in completed),
                "completed_negative": sum(not a["boxes"] for a in completed),
                "boxes": sum(len(a["boxes"]) for a in completed)}

    def freeze_status(self):
        results = ROOT / "results"
        bound = ((results / "run_binding.json").is_file()
                 or (results / "formal" / "run_binding.json").is_file()
                 or (results / "final_lock.json").is_file()
                 or any((results / "runs").glob("*/run_binding.json")))
        return {"read_only": bool(bound), "read_only_reason":
                "本标注队列已绑定正式运行，现为只读。新增或更正标签请建立新版本。" if bound else ""}

    def progress(self):
        with self.lock:
            self._read_annotations()
            return self._progress()

    def items(self):
        with self.lock:
            self._read_annotations()
            return {"schema_version": 1, "definition_version": self.definition_version,
                    "items": [{"id": item_id, "width": row["width"], "height": row["height"],
                               "url": "/image/" + quote(item_id, safe=""),
                               "annotation": copy.deepcopy(self.annotations[item_id])}
                              for item_id, row in self.candidates.items()],
                    "progress": self._progress()}

    def export(self):
        with self.lock:
            self._read_annotations()
            return copy.deepcopy(self.document)

    def image(self, item_id):
        row = self.candidates.get(item_id)
        if row is None:
            raise APIError(404, "Unknown image ID")
        try:
            if row["path"].stat().st_size > MAX_IMAGE_BYTES:
                raise APIError(409, "Source image is too large or has changed")
            data = row["path"].read_bytes()
        except OSError as exc:
            raise APIError(409, "Source image is missing or unreadable") from exc
        # Verify the actual response bytes rather than a separate earlier read.
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise APIError(409, "Source image SHA256 changed; refusing to display it")
        # Avoid mimetypes' implicit Windows registry access in the sandbox.
        kind = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
                ".tif": "image/tiff", ".tiff": "image/tiff"}.get(
                    row["path"].suffix.lower(), "application/octet-stream")
        return data, kind

    def save(self, payload):
        freeze = self.freeze_status()
        if freeze["read_only"]:
            raise APIError(409, freeze["read_only_reason"], **freeze)
        if not isinstance(payload, dict):
            raise APIError(400, "Request must be a JSON object")
        item_id = payload.get("id")
        if not isinstance(item_id, str) or item_id not in self.candidates:
            raise APIError(400, "Unknown annotation ID")
        revision = payload.get("expected_revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise APIError(400, "expected_revision must be a nonnegative integer")
        proposed = payload.get("annotation")
        if not isinstance(proposed, dict):
            raise APIError(400, "annotation must be a JSON object")
        if proposed.get("id", item_id) != item_id:
            raise APIError(400, "Annotation ID differs from request ID")
        proposed = {**proposed, "id": item_id}
        with self.lock:
            freeze = self.freeze_status()
            if freeze["read_only"]:
                raise APIError(409, freeze["read_only_reason"], **freeze)
            self._read_annotations()
            previous = self.annotations[item_id]
            if previous["revision"] != revision:
                raise APIError(409, "Annotation was changed elsewhere; reload before saving",
                               current_annotation=copy.deepcopy(previous))
            proposed["revision"] = revision + 1
            proposed["updated_utc"] = utc_now()
            try:
                clean = validate_annotation(proposed, self.candidates[item_id],
                                            require_complete=proposed.get("status") == "complete")
            except (ValueError, TypeError, KeyError) as exc:
                raise APIError(400, str(exc)) from exc
            if clean["status"] == "complete" and clean["curves"] and not clean["boxes"]:
                raise APIError(400, "完成标注含有结构曲线却没有定位框；请补框或标为不确定。")
            new_document = copy.deepcopy(self.document)
            new_document["records"] = [clean if row["id"] == item_id else row
                                       for row in new_document["records"]]
            # Save the full previous file before replacing it. Each filename is
            # unique, and no source images or original project labels are written.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            backup = self.history_dir / (stamp + "_" + uuid4().hex + ".json")
            atomic_json(backup, self.document)
            freeze = self.freeze_status()
            if freeze["read_only"]:
                raise APIError(409, freeze["read_only_reason"], **freeze)
            if sha256(self.annotations_path) != self.document_sha256:
                raise APIError(409, "Annotation file changed during save; reload before saving")
            atomic_json(self.annotations_path, new_document)
            self.document = new_document
            self.annotations[item_id] = clean
            self.document_sha256 = sha256(self.annotations_path)
            LOG.info("saved id=%s revision=%s status=%s", item_id, clean["revision"], clean["status"])
            return {"annotation": copy.deepcopy(clean), "progress": self._progress()}


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 16

    def __init__(self, address, store):
        self.store = store
        super().__init__(address, ReviewHandler)

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(15)
        return request, address

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "LocalHumanReview/1.0"

    def log_message(self, fmt, *args):
        LOG.info("%s %s", self.client_address[0], fmt % args)

    def _check_host(self):
        expected = f"{HOST}:{self.server.server_port}"
        if self.headers.get_all("Host", []) != [expected]:
            raise APIError(400, "Host must match this local review server")

    def _check_post_origin(self):
        self._check_host()
        expected = f"http://{HOST}:{self.server.server_port}"
        origins = self.headers.get_all("Origin", [])
        # No Origin is permitted for local CLI clients; browser origins must match.
        if origins and origins != [expected]:
            raise APIError(400, "Origin must match this local review page")
        if self.headers.get("Sec-Fetch-Site", "") not in ("", "same-origin", "none"):
            raise APIError(400, "Cross-origin requests are not accepted")

    def _send(self, status, body, kind="application/json; charset=utf-8", **headers):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, value, **headers):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, **headers)

    def _error(self, error):
        try:
            self._json(error.status, {"error": str(error), **error.details})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        try:
            self._check_host()
            parsed = urlsplit(self.path)
            if parsed.query or parsed.fragment:
                raise APIError(400, "Query parameters are not supported")
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send(200, (ROOT / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/items":
                self._json(200, self.server.store.items())
            elif path == "/api/progress":
                self._json(200, self.server.store.progress())
            elif path == "/api/export":
                self._json(200, self.server.store.export(),
                           Content_Disposition='attachment; filename="human_annotations.json"')
            elif path.startswith("/image/"):
                item_id = unquote(path[len("/image/"):], errors="strict")
                data, kind = self.server.store.image(item_id)
                self._send(200, data, kind)
            else:
                raise APIError(404, "Unknown endpoint")
        except APIError as exc:
            self._error(exc)
        except (ValueError, KeyError, UnicodeError) as exc:
            self._error(APIError(400, "Invalid data: " + str(exc)))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOG.exception("GET failed")
            self._error(APIError(500, "Server could not read local review data; inspect review/server.log"))

    def do_POST(self):
        try:
            self._check_post_origin()
            if self.path != "/api/annotation":
                raise APIError(404, "Unknown endpoint")
            if self.headers.get_content_type() != "application/json":
                raise APIError(400, "Content-Type must be application/json")
            if self.headers.get("Transfer-Encoding") is not None:
                raise APIError(400, "Transfer-Encoding is not accepted")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
                raise APIError(400, "A single valid Content-Length is required")
            length = int(lengths[0])
            if not 0 < length <= MAX_BODY_BYTES:
                raise APIError(400, "JSON body must be between 1 byte and 2 MiB")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise APIError(400, "Incomplete request body")
            try:
                payload = json.loads(raw.decode("utf-8"),
                                     parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON number")))
            except (ValueError, UnicodeError) as exc:
                raise APIError(400, "Body must be valid UTF-8 JSON") from exc
            self._json(200, self.server.store.save(payload))
        except APIError as exc:
            self.close_connection = True
            self._error(exc)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, KeyError, TypeError) as exc:
            self._error(APIError(400, "Invalid local annotation data: " + str(exc)))
        except Exception:
            LOG.exception("POST failed")
            self._error(APIError(500, "Save failed; inspect review/server.log before retrying"))

    def do_OPTIONS(self):
        self._error(APIError(400, "Cross-origin requests are not supported"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7931)
    # Also accept the compact spelling shown in the project handoff.
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = [part for arg in argv for part in (["--port", arg[6:]]
            if re.fullmatch(r"--port[0-9]+", arg) else [arg])]
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Check first, then rely on the server's exclusive bind to close races.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex((HOST, args.port)) == 0:
            print(f"Port {args.port} already has a listener. No duplicate server was started.", file=sys.stderr)
            return 2
    verifier = getattr(bridge_common, "verify_sources", None)
    if callable(verifier):
        verifier()
    store = ReviewStore()
    try:
        server = ReviewServer((HOST, args.port), store)
    except OSError as exc:
        print(f"Cannot bind {HOST}:{args.port}; no duplicate server was started: {exc}", file=sys.stderr)
        return 2
    (ROOT / "review").mkdir(parents=True, exist_ok=True)
    LOG.setLevel(logging.INFO)
    handler = logging.FileHandler(ROOT / "review" / "server.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    process_path = ROOT / "review" / "server_process.json"
    process = {"pid": os.getpid(), "host": HOST, "port": args.port,
               "url": f"http://{HOST}:{args.port}/", "started_utc": utc_now(), "state": "running"}
    atomic_json(process_path, process)
    LOG.info("starting human review server pid=%s port=%s", os.getpid(), args.port)
    print(f"Human annotation UI: {process['url']}", flush=True)
    print("Only named human confirmation can mark an annotation complete.", flush=True)
    def stop(_signum, _frame):
        # HTTPServer.shutdown must run from a different thread than serve_forever.
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        process.update(state="stopped", stopped_utc=utc_now())
        try:
            if read_json(process_path).get("pid") == os.getpid():
                atomic_json(process_path, process)
        finally:
            LOG.info("review server stopped")
            handler.close()
            LOG.removeHandler(handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
