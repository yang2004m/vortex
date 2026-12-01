"""Read-only file/source audit and actual PDF font inspection; no visual verdict."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
SKILL = Path("C:/Users/DeepLearningGroup/.codex/skills/math-modeling")
PDFFONTS = Path("C:/Program Files/MiKTeX/miktex/bin/x64/pdffonts.exe")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    manifest_path = REVIEW / "figures_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    expected = {"raw": 3, "process": 3, "result": 3, "flow": 1, "case": 6}
    failures, checked, fonts, export_paths = [], [], [], []
    counts = dict(Counter(row["category"] for row in manifest["figures"]))
    if counts != expected:
        failures.append(f"Logical category counts differ: {counts}")
    if manifest.get("pending"):
        failures.append(f"Pending figures: {manifest['pending']}")

    def check_file(row):
        path = local(row["path"])
        actual = sha(path)
        if actual != row["sha256"]:
            failures.append(f"SHA mismatch: {path}")
        checked.append({"path": str(path), "sha256": actual, "bytes": path.stat().st_size})
        return path

    font_directory = REVIEW / "p2_pdf_fonts"
    font_directory.mkdir(exist_ok=True)
    for figure in manifest["figures"]:
        name = figure["id"]
        for source in figure["source_files"]:
            check_file(source)
        suffixes = Counter()
        for entry in figure["exports"]:
            path = check_file(entry)
            export_paths.append(str(path))
            suffixes[path.suffix.lower()] += 1
            if path.suffix.lower() == ".png":
                with Image.open(path) as image:
                    if any(round(float(value)) < 300 for value in image.info.get("dpi", (0, 0))):
                        failures.append(f"PNG resolution below300dpi: {path}")
                    image.verify()
            elif path.suffix.lower() == ".svg":
                tree = ET.parse(path)
                if not list(tree.iter("{http://www.w3.org/2000/svg}text")):
                    failures.append(f"SVG has no editable text: {path}")
            elif path.suffix.lower() == ".pdf":
                process = subprocess.run([str(PDFFONTS), str(path)], capture_output=True,
                                         text=True, encoding="utf-8", errors="replace")
                log = font_directory / (name + ".txt")
                log.write_text(process.stdout + "\nSTDERR\n" + process.stderr, encoding="utf-8")
                rows = [line for line in process.stdout.splitlines()[2:] if line.strip()]
                accepted = (process.returncode == 0 and bool(rows) and "Type 3" not in process.stdout
                            and all(re.search(r"(?:CID\s+TrueType|TrueType)\s+\S+\s+yes\s+", line)
                                    for line in rows))
                fonts.append({"id": name, "path": str(path), "sha256": sha(path),
                              "returncode": process.returncode, "accepted_embedded_truetype": bool(accepted),
                              "actual_font_rows": rows, "log": str(log), "log_sha256": sha(log)})
                if not accepted:
                    failures.append(f"Actual pdffonts inspection failed: {name}")
        if suffixes != Counter({".png": 2, ".pdf": 1, ".svg": 1}):
            failures.append(f"Expected color PNG/PDF/SVG plus grayscale PNG: {name}, {dict(suffixes)}")
        color, gray = local(figure["color_path"]), local(figure["grayscale_path"])
        png_paths = {local(row["path"]).resolve() for row in figure["exports"]
                     if local(row["path"]).suffix.lower() == ".png"}
        if png_paths != {color.resolve(), gray.resolve()}:
            failures.append(f"PNG exports do not match color/grayscale paths: {name}")
        with Image.open(color) as image_color, Image.open(gray) as image_gray:
            if image_color.size != image_gray.size:
                failures.append(f"Color/grayscale dimensions differ: {name}")
            rgb = image_gray.convert("RGB")
            red, green, blue = rgb.split()
            if red.tobytes() != green.tobytes() or red.tobytes() != blue.tobytes():
                failures.append(f"Preview is not grayscale: {name}")
        checked.append({"path": str(gray), "sha256": sha(gray), "bytes": gray.stat().st_size})

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    commands = [
        ("p2_check_figure.log", [sys.executable, "-B", str(ROOT / "utils/figure_tools/check_figure.py"),
                                 *export_paths, "--strict"]),
        ("p2_figure_audit.log", [sys.executable, "-B",
                                 str(SKILL / "references/roles/编程手/scripts/figure_audit.py"),
                                 str(ROOT / "figures"), "--questions", "q1", "q2", "--strict"]),
    ]
    command_results = []
    for filename, command in commands:
        log = REVIEW / filename
        with log.open("wb") as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
        command_results.append({"command": command, "exitcode": process.returncode,
                                "log": str(log), "log_sha256": sha(log)})
        if process.returncode:
            failures.append(f"Strict skill audit failed: {filename}")
    result = {"status": "PASS" if not failures else "FAIL",
              "checked_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha(__file__), "figure_manifest_sha256": sha(manifest_path),
              "logical_counts": counts, "export_files": len(export_paths),
              "formal_png_pdf_svg_files": 48, "grayscale_previews": 16,
              "actual_pdf_inspections": fonts, "checked_files": checked,
              "strict_skill_commands": command_results, "failures": failures,
              "actual_visual_review": "Separate direct color/grayscale observations with final file SHA required; not replaced by this audit."}
    (REVIEW / "p2_artifact_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "exports": len(export_paths),
                      "pdfs": len(fonts), "failures": failures}, ensure_ascii=False))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
