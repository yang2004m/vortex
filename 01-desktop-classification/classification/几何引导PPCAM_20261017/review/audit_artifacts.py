"""Read-only export/font audit. This is not a substitute for actual image review."""
from __future__ import annotations
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FONT_TOOL = Path(r"C:\Program Files\MiKTeX\miktex\bin\x64\pdffonts.exe")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fonts(path):
    result = subprocess.run([str(FONT_TOOL), str(path)], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=45)
    rows = []
    started = False
    for line in result.stdout.splitlines():
        if line.startswith("---"):
            started = True
            continue
        if not started or not line.strip():
            continue
        columns = line.rsplit(None, 6)
        if len(columns) != 7:
            raise ValueError("Unparsed real font table: " + line)
        name, kind = columns[0].split(None, 1)
        rows.append(dict(name=name, type=kind, encoding=columns[1], embedded=columns[2],
                         subset=columns[3], unicode=columns[4]))
    passed = result.returncode == 0 and bool(rows) and all(
        row["embedded"] == "yes" and "Type 3" not in row["type"] for row in rows)
    return dict(path=str(path), sha256=sha(path), returncode=result.returncode,
                fonts=rows, stdout=result.stdout, stderr=result.stderr, passed=passed)


def main():
    manifest_path = ROOT / "reports" / "figure_manifest.json"
    plates_path = ROOT / "results" / "evaluation" / "case_plates" / "manifest.json"
    figures, plates = read(manifest_path), read(plates_path)
    assert len(figures) == 10 and len(plates) == 24, (len(figures), len(plates))
    assert read(ROOT / "reports" / "report_status.json")["read_or_render_errors"] == []
    paths, snapshots = {}, {}
    for entry in figures:
        assert entry["layout_issues"] == [], entry["stem"]
        for item in entry["files"]:
            paths[item["path"]] = item["sha256"]
        for field, hash_field in (("source_csv", "source_csv_sha256"),
                                 ("color_preview", "color_preview_sha256"),
                                 ("grayscale_preview", "grayscale_preview_sha256")):
            assert sha(entry[field]) == entry[hash_field], (entry["stem"], field)
            snapshots[entry[field]] = entry[hash_field]
    for item in plates:
        if item["role"] == "grayscale visual QA":
            gray_path = Path(item["path"])
            color_path = gray_path.with_name(gray_path.name.replace("_grayscale.png", ".png"))
            with Image.open(color_path) as color, Image.open(gray_path) as gray:
                assert color.size == gray.size and color.convert("L").tobytes() == gray.convert("L").tobytes(), gray_path
        else:
            assert item["layout_issues"] == [], item["path"]
        paths[item["path"]] = item["sha256"]
        for source in item.get("source_maps", []):
            assert sha(source["path"]) == source["sha256"], source["path"]
            snapshots[source["path"]] = source["sha256"]
    assert len(paths) == 54, len(paths)
    checks = []
    for name, expected in paths.items():
        path = Path(name)
        assert path.resolve().is_relative_to(ROOT), name
        assert sha(path) == expected, name
        check = dict(path=name, sha256=expected, size_bytes=path.stat().st_size)
        if path.suffix.lower() == ".png":
            with Image.open(path) as image:
                image.load()
                dpi = image.info.get("dpi", (0, 0))
                assert min(dpi) >= 299, (name, dpi)
                check.update(pixels=list(image.size), dpi=list(dpi))
        if path.suffix.lower() == ".svg":
            text = path.read_text(encoding="utf-8")
            assert "<text" in text, name
            check.update(editable_text=True, image_embedding_allowed_for_image_material="<image" in text)
        checks.append(check)
    pdf_paths = [Path(path) for path in paths if path.endswith(".pdf")]
    assert len(pdf_paths) == 16 and FONT_TOOL.is_file()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        font_results = list(pool.map(fonts, pdf_paths))
    assert all(item["passed"] for item in font_results), font_results
    binding = read(ROOT / "results" / "binding.json")
    assert all(sha(path) == value for path, value in binding["source_sha256"].items())
    assert sha(ROOT / "review" / "p1_acceptance.json") == binding["p1_sha256"]
    output = dict(status="PASS", at=datetime.now(timezone.utc).isoformat(),
        scope="file format/source SHA and actual PDF font program audit; actual visual QA separately required",
        formal_file_count=54, logical_report_figures=10, logical_case_plates=6,
        actual_pdf_font_tables=16, type3_fonts=0, font_executable=str(FONT_TOOL),
        font_executable_sha256=sha(FONT_TOOL), files=checks, font_results=font_results,
        source_snapshots=snapshots, report_manifest_sha256=sha(manifest_path),
        case_manifest_sha256=sha(plates_path), frozen_sources_unchanged=True,
        script_sha256=sha(__file__))
    target = ROOT / "review" / "file_font_acceptance.json"
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("status", "formal_file_count", "actual_pdf_font_tables", "type3_fonts")}))


if __name__ == "__main__":
    main()
