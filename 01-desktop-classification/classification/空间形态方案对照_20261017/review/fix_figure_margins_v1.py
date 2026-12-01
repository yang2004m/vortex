"""Post-training render-only fix: preserve data; add right margin to two figures.

Loads the signed, unmodified report implementation and invokes only its
process_training renderer with a scoped writer. No training, inference, model
loading, result recomputation, or report-time selection occurs. Original exports
and associated metadata are archived before any replacement. Visual review is
left pending. Run with the experiment Python; --check-only performs no writes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
BASE = ROOT / "code/report_morphology.py"
BASE_SHA = "97e5773a852f85ff2dda5747265213bf464bb97c6b89feb7efdcae1ae2ed37c8"
BINDING = ROOT / "results/binding.json"
BINDING_SHA = "8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33"
STEMS = ("process_q1_validation_trajectory", "process_q1_training_ce")
OLD_LIMITS, NEW_LIMITS = (0.0, 12.0), (0.0, 12.35)
ARCHIVE = REVIEW / "fix_figure_margins_v1_archive"
RENDER_BINDING = REVIEW / "fix_figure_margins_v1_binding.json"
RESULT = REVIEW / "fix_figure_margins_v1_result.json"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MPLCONFIGDIR"] = str(REVIEW / "fix_figure_margins_v1_matplotlib_cache")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".marginfix.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def runner_exited():
    # CIM and native OpenProcess are unavailable in the child sandbox. This
    # separate read-only OS query must explicitly report ObjectNotFound; access
    # denial or an unexpected query failure is never interpreted as exit.
    script = ("try { $p = Get-Process -Id 74560 -ErrorAction Stop; "
              "[pscustomobject]@{pid=74560;exists=$true;name=$p.ProcessName} | ConvertTo-Json -Compress } "
              "catch { [pscustomobject]@{pid=74560;exists=$false;error_id=$_.FullyQualifiedErrorId;"
              "error_category=$_.CategoryInfo.Category.ToString()} | ConvertTo-Json -Compress }")
    completed = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                               capture_output=True, text=True, encoding="utf-8", check=True)
    state = json.loads(completed.stdout)
    if state.get("exists") is not False or state.get("error_category") != "ObjectNotFound" or not state.get("error_id", "").startswith("NoProcessFoundForGivenId,"):
        raise RuntimeError("Runner exit is not confirmed: " + repr(state))
    process = read(ROOT / "process.json")
    if process.get("pid") != 74560 or process.get("status") != "computations_complete_pending_independent_p2":
        raise RuntimeError("Unexpected runner completion record")
    return dict(method="PowerShell Get-Process explicit NoProcessFoundForGivenId", os_result=state,
                completion_record_sha256=sha(ROOT / "process.json"),
                parent_confirmation="Root independently confirmed PID74560 absent via external CIM before authorizing this repair")


def frozen_guard():
    if sha(BASE) != BASE_SHA or sha(BINDING) != BINDING_SHA:
        raise RuntimeError("Frozen report or training binding changed")
    binding = read(BINDING)
    if len(binding["source_sha256"]) != 66 or len(binding["asset_sha256"]) != 25:
        raise RuntimeError("Frozen source/asset coverage differs")
    for name in ("source_sha256", "asset_sha256"):
        for path, expected in binding[name].items():
            if sha(path) != expected:
                raise RuntimeError("Frozen input changed: " + path)
    if sha(REVIEW / "p1_acceptance.json") != binding["p1_sha256"]:
        raise RuntimeError("Frozen P1 evidence changed")
    return dict(binding_sha256=BINDING_SHA, base_report_sha256=BASE_SHA, source_files_checked=66,
                assets_checked=25, p1_sha256=binding["p1_sha256"], source_mismatches=[], asset_mismatches=[])


def artifact_paths(entry):
    return [*(Path(row["path"]) for row in entry["files"]),
            Path(entry["color_preview"]), Path(entry["grayscale_preview"]), Path(entry["source_csv"])]


def check_entry(entry):
    checks = [(row["path"], row["sha256"]) for row in entry["files"]]
    checks += [(entry["color_preview"], entry["color_preview_sha256"]),
               (entry["grayscale_preview"], entry["grayscale_preview_sha256"]),
               (entry["source_csv"], entry["source_csv_sha256"])]
    checks += [(row["path"], row["sha256"]) for row in entry["source_files"]]
    for path, expected in checks:
        if sha(path) != expected:
            raise RuntimeError("Existing figure/input hash mismatch: " + path)


def main(check_only=False):
    guard, exit_evidence = frozen_guard(), runner_exited()
    if check_only:
        print(json.dumps(dict(status="check_only_PASS", frozen=guard, runner_exit=exit_evidence), ensure_ascii=False))
        return
    if ARCHIVE.exists() or RENDER_BINDING.exists() or RESULT.exists():
        raise RuntimeError("Repair evidence already exists; preserve it rather than overwrite or re-run")
    manifest_path = ROOT / "reports/figure_manifest.json"
    contracts_path = ROOT / "reports/figure_contracts.json"
    manifest, contracts = read(manifest_path), read(contracts_path)
    if len(manifest["figures"]) != 16 or len(contracts) != 16:
        raise RuntimeError("Expected the complete16 logical figures before targeted repair")
    entries = {row["stem"]: row for row in manifest["figures"]}
    for entry in entries.values():
        check_entry(entry)
    targets = [entries[stem] for stem in STEMS]
    metadata = [manifest_path, contracts_path, ROOT / "reports/figure_contracts.md", ROOT / "reports/data_profile.json",
                ROOT / "reports/report_source_manifest.json", ROOT / "reports/空间形态方案对照报告.md"]
    report_sources = read(ROOT / "reports/report_source_manifest.json")
    comparison_tables = [Path(row["path"]) for row in report_sources["tables"]]
    for row in report_sources["tables"]:
        if sha(row["path"]) != row["sha256"]:
            raise RuntimeError("Comparison source CSV changed")
    archive_paths = list(dict.fromkeys([path for entry in targets for path in artifact_paths(entry)] + metadata + comparison_tables))
    # All archive destinations are checked against the explicitly authorized
    # new experiment/review directory. No delete or move is used.
    archive_rows = []
    for source in archive_paths:
        source = source.resolve()
        if not source.is_relative_to(ROOT):
            raise RuntimeError("Archive source escaped experiment root")
        destination = (ARCHIVE / source.relative_to(ROOT)).resolve()
        if not destination.is_relative_to(ARCHIVE.resolve()):
            raise RuntimeError("Archive destination escaped review archive")
        destination.parent.mkdir(parents=True, exist_ok=True)
        before = sha(source)
        shutil.copy2(source, destination)
        if sha(destination) != before:
            raise RuntimeError("Archive copy failed hash verification")
        archive_rows.append(dict(original_absolute_path=str(source), archive_absolute_path=str(destination), sha256=before))
    archive_manifest = ARCHIVE / "archive_manifest.json"
    write(archive_manifest, dict(status="verified_copy", entries=archive_rows))
    binding_record = dict(status="bound_render_only", created_utc=datetime.now(timezone.utc).isoformat(),
        helper=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        base_report=dict(path=str(BASE), sha256=BASE_SHA), training_binding=dict(path=str(BINDING), sha256=BINDING_SHA),
        frozen_guard_before=guard, runner_exit=exit_evidence,
        patch=dict(stems=list(STEMS), before_x_limits=list(OLD_LIMITS), after_x_limits=list(NEW_LIMITS),
                   x_ticks="Capture and preserve original ticks", data="No changes to sourceCSV, line arrays, line styles or any metrics"),
        archive_manifest=dict(path=str(archive_manifest), sha256=sha(archive_manifest)))
    write(RENDER_BINDING, binding_record)
    provenance = dict(helper=binding_record["helper"], binding_path=str(RENDER_BINDING), binding_sha256=sha(RENDER_BINDING),
                      original_report_code_sha256=BASE_SHA, original_training_binding_sha256=BINDING_SHA,
                      patch=binding_record["patch"], actual_visual_review="pending", result_path=str(RESULT))
    protected = {str(path.resolve()): sha(path) for entry in manifest["figures"] if entry["stem"] not in STEMS for path in artifact_paths(entry)}
    protected.update({str(path.resolve()): sha(path) for path in comparison_tables + [ROOT / "reports/data_profile.json"]})
    protected.update({entry["source_csv"]: entry["source_csv_sha256"] for entry in targets})
    spec = importlib.util.spec_from_file_location("signed_report_margin_base", BASE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.setup_style()
    changes, replacements = [], {}

    class ScopedMarginWriter(base.FigureWriter):
        def save(self, fig, stem, category, claim, records, sources, chart, caveat="", dpi=600):
            if stem not in STEMS or stem in replacements or category != "process" or dpi != 600:
                raise RuntimeError("Scoped writer attempted an unregistered render")
            previous = entries[stem]
            comparison = ARCHIVE / "render_source_equivalence" / (stem + ".csv")
            base.write_csv(comparison, records)
            if sha(comparison) != previous["source_csv_sha256"]:
                raise RuntimeError("Frozen source CSV is not byte-identical to regenerated data")
            fig.canvas.draw()
            axes_before = []
            for ax in fig.axes:
                if tuple(ax.get_xlim()) != OLD_LIMITS:
                    raise RuntimeError("Unexpected pre-fix domain")
                axes_before.append(dict(x_ticks=ax.get_xticks().tolist(), y_limits=list(ax.get_ylim()),
                    line_signatures=[dict(x=base.array_sha(base.np.asarray(line.get_xdata())), y=base.array_sha(base.np.asarray(line.get_ydata())),
                        color=line.get_color(), marker=line.get_marker(), markersize=line.get_markersize(),
                        linestyle=line.get_linestyle(), linewidth=line.get_linewidth()) for line in ax.lines]))
            for ax, old in zip(fig.axes, axes_before):
                ax.set_xlim(*NEW_LIMITS)
                ax.set_xticks(old["x_ticks"])
            fig.set_dpi(150); fig.canvas.draw()
            clearance = []
            for ax, old in zip(fig.axes, axes_before):
                if tuple(ax.get_xlim()) != NEW_LIMITS or list(ax.get_ylim()) != old["y_limits"] or ax.get_xticks().tolist() != old["x_ticks"]:
                    raise RuntimeError("A domain/tick change exceeded the registered repair")
                for line, signature in zip(ax.lines, old["line_signatures"]):
                    current = dict(x=base.array_sha(base.np.asarray(line.get_xdata())), y=base.array_sha(base.np.asarray(line.get_ydata())),
                        color=line.get_color(), marker=line.get_marker(), markersize=line.get_markersize(),
                        linestyle=line.get_linestyle(), linewidth=line.get_linewidth())
                    if current != signature:
                        raise RuntimeError("A plotted line or style changed")
                    x_value, y_value = float(line.get_xdata()[-1]), float(line.get_ydata()[-1])
                    if x_value != 12:
                        raise RuntimeError("Expected final epoch12 marker")
                    right_edge = ax.transData.transform((x_value, y_value))[0] + (line.get_markersize() + line.get_linewidth()) / 2 * 150 / 72
                    clearance.append(float(ax.bbox.x1 - right_edge))
            if min(clearance) <= 0:
                raise RuntimeError("Epoch12 marker still intersects the right boundary")
            issues = self.qa.audit_layout(fig)
            if any(level == "FAIL" for level, _ in issues):
                raise RuntimeError("Layout/glyph check failed")
            size = tuple(fig.get_size_inches()); fig.set_dpi(600)
            paths = [Path(path) for path in self.exporter.export_figure(fig, str(self.figures / stem), formats=["png", "pdf", "svg"],
                     dpi=600, size_inches=size, tight=False, pad_inches=0, grayscale_preview=False)]
            color, gray = Path(previous["color_preview"]), Path(previous["grayscale_preview"])
            fig.savefig(color, dpi=150, facecolor="white")
            with base.Image.open(color) as image:
                image.convert("L").save(gray, dpi=(150, 150))
            base.plt.close(fig)
            with base.Image.open(self.figures / (stem + ".png")) as image:
                pixels = list(image.size)
                if min(image.info.get("dpi", [0, 0])) < 599:
                    raise RuntimeError("600dpi metadata missing")
            if "<text" not in (self.figures / (stem + ".svg")).read_text(encoding="utf-8"):
                raise RuntimeError("Editable SVG text missing")
            pdf = (self.figures / (stem + ".pdf")).read_bytes()
            if b"/CIDFontType2" not in pdf or b"/Subtype /Type3" in pdf:
                raise RuntimeError("TrueType PDF check failed")
            updated = deepcopy(previous)
            updated.update(files=[dict(path=str(path), sha256=sha(path)) for path in paths],
                color_preview_sha256=sha(color), grayscale_preview_sha256=sha(gray), png_dimensions=pixels,
                layout_issues=issues, actual_visual_review="pending", post_training_render_fix=provenance)
            replacements[stem] = updated
            changes.append(dict(stem=stem, axes_before=axes_before, after_x_limits=list(NEW_LIMITS),
                minimum_epoch12_marker_clearance_pixels_at_150dpi=min(clearance), source_csv_sha256_before=previous["source_csv_sha256"],
                source_csv_sha256_after=sha(previous["source_csv"]), regenerated_source_csv_sha256=sha(comparison),
                source_csv_byte_identical=True, layout_issues=issues, actual_visual_review="pending"))

    writer = ScopedMarginWriter(ROOT)
    base.process_training(ROOT, writer)
    if set(replacements) != set(STEMS) or writer.pending:
        raise RuntimeError("Exactly two registered plots must be re-rendered")
    manifest["figures"] = [replacements.get(entry["stem"], entry) for entry in manifest["figures"]]
    manifest["post_training_render_fixes"] = [*manifest.get("post_training_render_fixes", []), provenance]
    manifest["actual_visual_review"] = "pending"
    for contract in contracts:
        if contract["stem"] in STEMS:
            contract["post_training_render_fix"] = provenance
    write(contracts_path, contracts)
    contract_note = ("\n\n## Post-training render margin correction v1\n\n"
        "Only process_q1_validation_trajectory and process_q1_training_ce: xlim(0,12) -> xlim(0,12.35), preserving original ticks, every line array/style, sourceCSV bytes and all metrics.\n\n"
        "Signed helper: " + str(Path(__file__).resolve()) + " SHA256=" + sha(__file__) + "\n\n"
        "Original frozen report SHA256=" + BASE_SHA + "; render binding=" + str(RENDER_BINDING) + ". Actual review of the four affected color/grayscale previews remains pending.\n")
    contracts_md = ROOT / "reports/figure_contracts.md"
    contracts_md.write_text(contracts_md.read_text(encoding="utf-8") + contract_note, encoding="utf-8")
    report_path = Path(report_sources["report"])
    report_note = ("\n\n## 绘图边距修复记录 v1\n\n仅重新渲染两幅训练过程图，将横轴右界12扩至12.35，使epoch12标记完整显示；原刻度、全部曲线数据/样式、源CSV字节及实验指标均未改变。"
        "冻结训练/P1绑定和原报告代码保持原SHA；原导出与关联元数据已逐文件归档。受影响的四个彩色/灰度预览尚待实际重读，未自动置为PASS。\n\n"
        "修复helper：`" + str(Path(__file__).resolve()) + "`；SHA256：`" + sha(__file__) + "`。渲染绑定：`" + str(RENDER_BINDING) + "`。\n")
    report_path.write_text(report_path.read_text(encoding="utf-8") + report_note, encoding="utf-8")
    report_sources["report_sha256"] = sha(report_path)
    report_sources["post_training_render_fixes"] = [*report_sources.get("post_training_render_fixes", []), provenance]
    write(ROOT / "reports/report_source_manifest.json", report_sources)
    manifest["comparison_report"]["sha256"] = sha(report_path)
    write(manifest_path, manifest)
    for path, expected in protected.items():
        if sha(path) != expected:
            raise RuntimeError("Protected data, original CSV, or unrelated artifact changed: " + path)
    after_guard, after_exit = frozen_guard(), runner_exited()
    for entry in manifest["figures"]:
        check_entry(entry)
    changed_paths = [path for entry in targets for path in artifact_paths(entry) if path.suffix.lower() != ".csv"]
    changed_paths += [manifest_path, contracts_path, contracts_md, report_path, ROOT / "reports/report_source_manifest.json"]
    write(RESULT, dict(status="render_complete_pending_actual_visual_review", helper_sha256=sha(__file__),
        render_binding=dict(path=str(RENDER_BINDING), sha256=sha(RENDER_BINDING)), changes=changes,
        archived_files=len(archive_rows), archive_manifest_sha256=sha(archive_manifest), frozen_guard_after=after_guard,
        runner_exit_after=after_exit, protected_files_verified=len(protected), total_logical_figures=len(manifest["figures"]),
        artifact_hashes=[dict(path=str(path), sha256=sha(path)) for path in changed_paths],
        actual_visual_review="pending", metrics_changed=False, source_csv_changed=False,
        original_report_code_changed=False, training_binding_changed=False, p1_changed=False))
    print(json.dumps(dict(status="render_complete_pending_actual_visual_review", result=str(RESULT),
                         helper_sha256=sha(__file__), figures=16, source_csv_byte_identical=True), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    main(parser.parse_args().check_only)
