"""Audit only the current figure manifest; never render or alter report artifacts.

Run after report rebuilding has finished. PDF fonts are inspected by the real
MiKTeX pdffonts executable. A technical pass leaves actual visual QA pending.
Only a new, timestamped JSON audit is written beside this script.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

REVIEW = Path(__file__).resolve().parent
DEFAULT_REPORT = REVIEW.parent / "reports"
DEFAULT_PDFFONTS = Path(r"C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe")
FONT_ROW = re.compile(
    r"^(?P<name>\S+)\s+(?P<type>.+?)\s+(?P<encoding>\S+)\s+"
    r"(?P<emb>yes|no)\s+(?P<sub>yes|no)\s+(?P<uni>yes|no)\s+"
    r"(?P<object_id>\d+)\s+(?P<generation>\d+)\s*$", re.I)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def parse_fonts(stdout):
    """Parse the real pdffonts table from the right, allowing multiword types."""
    rows, unexpected, header_seen, separator_seen = [], [], False, False
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower().startswith("name ") and "object" in line.lower():
            header_seen = True
            continue
        if header_seen and set(line) <= {"-", " "}:
            separator_seen = True
            continue
        if not separator_seen:
            continue
        match = FONT_ROW.fullmatch(line)
        if not match:
            unexpected.append(raw)
            continue
        row = match.groupdict()
        for key in ("emb", "sub", "uni"):
            row[key] = row[key].lower()
        row["raw"] = raw
        rows.append(row)
    return rows, unexpected, header_seen and separator_seen


class Auditor:
    def __init__(self, report_dir, pdffonts, timeout):
        self.report_dir = Path(report_dir).resolve()
        self.pdffonts = Path(pdffonts).resolve()
        self.timeout = timeout
        self.errors, self.files, self.figures = [], {}, []
        self.check_count = 0

    def check(self, valid, check, path, detail=None):
        self.check_count += 1
        if not valid:
            self.errors.append({"check": check, "path": str(path), "detail": detail})
        return bool(valid)

    def path(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("Missing manifest path")
        path = Path(value)
        path = (path if path.is_absolute() else self.report_dir / path).resolve()
        if not path.is_relative_to(self.report_dir):
            raise ValueError("Manifest artifact is outside the selected report directory: " + str(path))
        return path

    def file(self, value, role):
        path = self.path(value)
        key = str(path)
        if key in self.files:
            if role not in self.files[key]["roles"]:
                self.files[key]["roles"].append(role)
            return path
        record = {"path": key, "roles": [role], "exists": path.is_file()}
        self.files[key] = record
        if not self.check(path.is_file(), "referenced file exists", path):
            return None
        record.update(size_bytes=path.stat().st_size, sha256=sha256(path))
        self.check(record["size_bytes"] > 0, "referenced file is nonempty", path)
        return path

    def png(self, path, size_inches=None, required_dpi=None, grayscale=False):
        from PIL import Image, ImageChops
        with Image.open(path) as image:
            info = {"format": image.format, "mode": image.mode,
                    "size_px": list(image.size), "dpi": image.info.get("dpi")}
            self.check(image.format == "PNG", "actual PNG format", path)
            if required_dpi is not None:
                dpi = info["dpi"]
                valid = isinstance(dpi, (list, tuple)) and len(dpi) == 2
                valid = valid and all(math.isfinite(float(v)) and abs(float(v) - required_dpi) <= .02 for v in dpi)
                self.check(valid, "600 DPI PNG metadata (PNG quantization tolerance 0.02)", path, dpi)
            if size_inches is not None:
                target = [float(v) * required_dpi for v in size_inches]
                self.check(all(abs(a-b) <= 1.0 for a, b in zip(image.size, target)),
                           "PNG pixels match declared inches times DPI (one-pixel tolerance)", path,
                           {"actual": list(image.size), "expected": target})
                info["declared_size_inches"] = size_inches
                if isinstance(info["dpi"], (list, tuple)) and all(float(v) > 0 for v in info["dpi"]):
                    info["actual_size_inches"] = [image.size[i] / float(info["dpi"][i]) for i in (0, 1)]
            if grayscale:
                rgb = image.convert("RGB")
                red, green, blue = rgb.split()
                is_gray = (ImageChops.difference(red, green).getbbox() is None
                           and ImageChops.difference(red, blue).getbbox() is None)
                info["grayscale_channels_equal"] = is_gray
                self.check(is_gray, "grayscale companion channels are equal", path)
        # Grayscale channel inspection loads pixels; PNG.verify must instead
        # run on a fresh image handle whose file pointer has not been closed.
        with Image.open(path) as verifier:
            verifier.verify()
        return info

    def svg(self, path, size_inches):
        document = ET.parse(path).getroot()
        self.check(document.tag == "{http://www.w3.org/2000/svg}svg", "actual SVG root", path)
        texts = [node for node in document.iter("{http://www.w3.org/2000/svg}text")
                 if "".join(node.itertext()).strip()]
        self.check(bool(texts), "SVG retains nonempty editable text elements", path)
        info = {"editable_text_element_count": len(texts), "width": document.get("width"),
                "height": document.get("height"), "viewBox": document.get("viewBox")}
        units = {"in": 1., "pt": 1/72, "pc": 1/6, "px": 1/96, "mm": 1/25.4, "cm": 1/2.54}
        actual = []
        for dimension in ("width", "height"):
            match = re.fullmatch(r"([\d.eE+-]+)\s*(in|pt|pc|px|mm|cm)", document.get(dimension, ""))
            actual.append(float(match[1]) * units[match[2]] if match else None)
        info["size_inches"] = actual
        self.check(all(a is not None and abs(a-b) <= .002 for a, b in zip(actual, size_inches)),
                   "SVG canvas matches declared inches", path, {"actual": actual, "expected": size_inches})
        return info

    def pdf(self, path):
        with path.open("rb") as stream:
            self.check(stream.read(5) == b"%PDF-", "actual PDF signature", path)
        command = [str(self.pdffonts), str(path)]
        result = {"command": command, "exitcode": None, "stdout": "", "stderr": "", "fonts": []}
        try:
            completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=self.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
            result.update(exitcode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
            fonts, unexpected, parsed_table = parse_fonts(completed.stdout)
            result.update(fonts=fonts, unparsed_table_lines=unexpected, table_header_parsed=parsed_table)
            self.check(completed.returncode == 0, "pdffonts process exited with code 0", path, completed.returncode)
            self.check(parsed_table and bool(fonts) and not unexpected,
                       "pdffonts table parsed with at least one real font", path, unexpected)
            self.check(all(font["emb"] == "yes" for font in fonts), "all PDF fonts embedded", path,
                       [font for font in fonts if font["emb"] != "yes"])
            self.check(all(not re.search(r"type\s*3", font["type"], re.I) for font in fonts),
                       "no PDF Type 3 fonts", path, [font for font in fonts if re.search(r"type\s*3", font["type"], re.I)])
        except subprocess.TimeoutExpired as error:
            def decoded(value):
                return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
            result.update(stdout=decoded(error.stdout), stderr=decoded(error.stderr), exception=repr(error), timeout=True)
            self.check(False, "pdffonts completed before timeout", path, self.timeout)
        except Exception as error:
            result["exception"] = repr(error)
            self.check(False, "pdffonts execution", path, repr(error))
        return result

    def attempt(self, name, path, function):
        try:
            return function()
        except Exception as error:
            self.check(False, name, path, {"exception": repr(error), "traceback": traceback.format_exc()})
            return None

    def run(self):
        manifest_path = self.file("figure_audit.json", "active figure manifest")
        contracts_path = self.file("figure_contracts.json", "figure contracts")
        if manifest_path is None or contracts_path is None:
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contracts = json.loads(contracts_path.read_text(encoding="utf-8"))
        figures = manifest.get("figures") if isinstance(manifest, dict) else None
        if not self.check(isinstance(figures, list) and bool(figures), "nonempty manifest figure list", manifest_path):
            return
        if not self.check(isinstance(contracts, list), "contract document is a list", contracts_path):
            return
        self.check(not manifest.get("errors"), "manifest reports no render errors", manifest_path, manifest.get("errors"))
        names, used_outputs = set(), set()
        for figure in figures:
            self.attempt("manifest figure audit", manifest_path,
                         lambda figure=figure: self.figure(figure, contracts, contracts_path, names, used_outputs))
        self.contracts_without_manifest_figures = [c.get("id") for c in contracts if isinstance(c, dict) and c.get("id") not in names]
        self.manifest_visual_status = {"review_status": manifest.get("review_status"),
                                       "visual_review_required": manifest.get("visual_review_required")}
        for path, record in list(self.files.items()):
            if record.get("exists"):
                self.check(Path(path).is_file() and sha256(path) == record["sha256"],
                           "manifest and artifacts unchanged during audit", path)

    def figure(self, figure, contracts, contracts_path, names, used_outputs):
        name = figure["name"]
        self.check(isinstance(name, str) and bool(name) and name not in names, "unique figure name", contracts_path, name)
        names.add(name)
        matches = [(i, c) for i, c in enumerate(contracts) if isinstance(c, dict) and c.get("id") == name]
        self.check(len(matches) == 1, "one matching contract for current figure", contracts_path, name)
        contract_index, contract = matches[0] if len(matches) == 1 else (None, {})
        export = contract.get("export", {})
        size, dpi = export.get("size_inches"), export.get("dpi")
        try:
            valid_size = isinstance(size, (list, tuple)) and len(size) == 2 and all(math.isfinite(float(v)) and float(v) > 0 for v in size)
        except (ValueError, TypeError):
            valid_size = False
        self.check(valid_size and dpi == 600, "contract declares positive size and 600 DPI", contracts_path, export)
        self.check(set(export.get("formats", [])) >= {"png", "pdf", "svg"} and export.get("editable_svg_text") is True,
                   "contract declares all required formats and editable SVG", contracts_path, name)
        record = {"name": name, "contract": {"path": str(contracts_path), "json_pointer": f"/{contract_index}",
                  "id": contract.get("id"), "export": export}, "files": [], "visual_qa": "pending",
                  "manifest_ai_visual_review": figure.get("ai_visual_review")}
        self.figures.append(record)
        files = figure.get("files", [])
        if not self.check(isinstance(files, list) and bool(files), "figure has manifest file paths", contracts_path, name):
            return
        roles = {"pdf": [], "svg": [], "color_png": [], "grayscale_png": []}
        for value in files:
            path = self.file(value, "figure:" + name)
            if path is None:
                continue
            self.check(str(path) not in used_outputs, "figure output path is unique", path)
            used_outputs.add(str(path))
            role = ("grayscale_png" if path.name.lower().endswith("_grayscale.png") else "color_png") if path.suffix.lower() == ".png" else path.suffix.lower().lstrip(".")
            if role not in roles:
                self.check(False, "supported figure export extension", path)
                continue
            roles[role].append(str(path))
            entry = {"path": str(path), "role": role, "sha256": self.files[str(path)]["sha256"]}
            record["files"].append(entry)
            if role == "pdf":
                entry["pdffonts"] = self.pdf(path)
            elif role == "svg":
                entry["metadata"] = self.attempt("SVG metadata", path, lambda: self.svg(path, size)) if valid_size else None
            else:
                entry["metadata"] = self.attempt("PNG metadata", path,
                    lambda: self.png(path, size if valid_size else None, 600, role == "grayscale_png"))
        for role, paths in roles.items():
            self.check(len(paths) == 1, "exactly one " + role + " in manifest files", contracts_path, {"figure": name, "paths": paths})
        preview = self.file(figure.get("preview"), "preview:" + name)
        if preview is not None:
            record["preview"] = {"path": str(preview), "metadata": self.attempt("preview PNG", preview, lambda: self.png(preview))}
        source = self.file(figure.get("source_csv"), "source CSV:" + name)
        if source is not None:
            self.check(source.suffix.lower() == ".csv", "source data uses CSV", source)
            self.check(self.path(contract.get("source_csv")) == source, "contract source CSV link matches manifest", source)
            with source.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader, [])
                row_count = sum(1 for _ in reader)
            self.check(bool(header), "source CSV has header", source)
            self.check(row_count == contract.get("source_row_count"), "source CSV row count matches contract", source,
                       {"actual": row_count, "declared": contract.get("source_row_count")})
            record["source_csv"] = {"path": str(source), "row_count": row_count, "columns": header}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--pdffonts", type=Path, default=DEFAULT_PDFFONTS)
    parser.add_argument("--font-timeout", type=float, default=60.)
    args = parser.parse_args()
    if not math.isfinite(args.font_timeout) or args.font_timeout <= 0:
        parser.error("--font-timeout must be positive")
    audit = Auditor(args.report_dir, args.pdffonts, args.font_timeout)
    started = now()
    audit.check(audit.pdffonts.is_file(), "pdffonts executable exists", audit.pdffonts)
    tool_hash = sha256(audit.pdffonts) if audit.pdffonts.is_file() else None
    audit.attempt("report manifest audit", audit.report_dir, audit.run)
    result = {"status": "passed" if not audit.errors else "failed", "scope": "file metadata, links and actual PDF font execution only",
              "started_at": started, "finished_at": now(), "report_directory": str(audit.report_dir),
              "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
              "pdffonts_executable": str(audit.pdffonts), "pdffonts_executable_sha256": tool_hash,
              "manifest_driven": True, "directory_glob_used_to_decide_success": False,
              "cached_manifest_file_audit_is_trusted": False, "check_count": audit.check_count,
              "figure_count": len(audit.figures), "errors": audit.errors, "figures": audit.figures,
              "files": list(audit.files.values()),
              "contracts_without_manifest_figures": getattr(audit, "contracts_without_manifest_figures", []),
              "manifest_visual_status": getattr(audit, "manifest_visual_status", {}),
              "visual_qa": "pending", "visual_review_required": True,
              "programmatic_checks_do_not_replace_actual_image_inspection": True,
              "no_gpu_or_training": True, "numerical_results_or_figures_modified": False}
    output = REVIEW / ("final_report_file_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"status": result["status"], "figure_count": result["figure_count"],
                      "errors": len(audit.errors), "audit": str(output), "visual_qa": "pending"}, ensure_ascii=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
