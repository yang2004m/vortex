"""CE-only range repair; unchanged data and prior v1 x-margin are retained."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
STEM = "process_q1_training_ce"
ARCHIVE = REVIEW / "fix_ce_range_v3_archive"
BINDING = REVIEW / "fix_ce_range_v3_binding.json"
RESULT = REVIEW / "fix_ce_range_v3_result.json"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    v1 = load(REVIEW / "fix_figure_margins_v1.py", "ce_v3_signed_v1")
    sha, read, write = v1.sha, v1.read, v1.write
    if sha(v1.__file__) != "104f400b6de8b1328863ba0956664d5dbc8ccbedbfaf2bce65ed99253b594f85":
        raise RuntimeError("v1 helper changed")
    v2_helper = REVIEW / "fix_zero_markers_v2.py"
    if sha(v2_helper) != "eb2e2edc791563b6287eec102428249032e5045b688e22c87b4af3d12897867b":
        raise RuntimeError("v2 helper changed")
    guard, exited = v1.frozen_guard(), v1.runner_exited()
    if ARCHIVE.exists() or BINDING.exists() or RESULT.exists():
        raise RuntimeError("Preserve existing v3 evidence; refuse rerun")
    v2_result_path, v2_binding_path = REVIEW / "fix_zero_markers_v2_result.json", REVIEW / "fix_zero_markers_v2_binding.json"
    v2_result, v2_binding = read(v2_result_path), read(v2_binding_path)
    if sha(v2_binding_path) != v2_result["render_binding"]["sha256"]:
        raise RuntimeError("v2 binding changed")
    for row in v2_result["artifact_hashes"]:
        if sha(row["path"]) != row["sha256"]:
            raise RuntimeError("v2 artifact changed before v3: " + row["path"])
    manifest_path, contracts_path = ROOT / "reports/figure_manifest.json", ROOT / "reports/figure_contracts.json"
    sources_path = ROOT / "reports/report_source_manifest.json"
    manifest, contracts, sources = read(manifest_path), read(contracts_path), read(sources_path)
    entries = {row["stem"]: row for row in manifest["figures"]}
    if len(entries) != 16 or len(contracts) != 16:
        raise RuntimeError("Expected16 figures/contracts")
    for entry in entries.values():
        v1.check_entry(entry)
    previous = entries[STEM]
    metadata = [manifest_path, contracts_path, ROOT / "reports/figure_contracts.md", ROOT / "reports/data_profile.json", sources_path, Path(sources["report"])]
    tables = [Path(row["path"]) for row in sources["tables"]]
    archive_rows = []
    for source in dict.fromkeys(v1.artifact_paths(previous) + metadata + tables):
        source = source.resolve(); destination = (ARCHIVE / source.relative_to(ROOT)).resolve()
        if not source.is_relative_to(ROOT) or not destination.is_relative_to(ARCHIVE.resolve()):
            raise RuntimeError("Archive boundary violated")
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(source); shutil.copy2(source, destination)
        if sha(destination) != digest:
            raise RuntimeError("Archive copy failed")
        archive_rows.append(dict(original_absolute_path=str(source), archive_absolute_path=str(destination), sha256=digest))
    archive_manifest = ARCHIVE / "archive_manifest.json"
    write(archive_manifest, dict(status="verified_copy", entries=archive_rows))
    protected = {str(path.resolve()): sha(path) for entry in manifest["figures"] if entry["stem"] != STEM for path in v1.artifact_paths(entry)}
    protected.update({str(path.resolve()): sha(path) for path in tables + [ROOT / "reports/data_profile.json", Path(previous["source_csv"])]})
    for prefix in ("fix_figure_margins_v1", "fix_zero_markers_v2"):
        for path in REVIEW.glob(prefix + "*"):
            if path.is_file():
                protected[str(path.resolve())] = sha(path)
            elif path.is_dir() and path.name.endswith("_archive"):
                protected.update({str(child.resolve()): sha(child) for child in path.rglob("*") if child.is_file()})
    record = dict(status="bound_render_only", at=datetime.now(timezone.utc).isoformat(), helper=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        base_report=dict(path=str(v1.BASE), sha256=v1.BASE_SHA), training_binding=dict(path=str(v1.BINDING), sha256=v1.BINDING_SHA),
        previous_repair=dict(binding_path=str(v2_binding_path), binding_sha256=sha(v2_binding_path), result_path=str(v2_result_path), result_sha256=sha(v2_result_path)),
        frozen_guard_before=guard, runner_exit=exited,
        patch=dict(stem=STEM, xlim=[0, 12.35], ylim_before=[0, .28882452662347513], ylim_after=[0, .31],
                   ticks="Preserve original ticks; allow existing/explicit0.30", data="No changes to any of96 line point values, styles, or sourceCSV bytes"),
        archive_manifest=dict(path=str(archive_manifest), sha256=sha(archive_manifest)))
    write(BINDING, record)
    provenance = dict(helper=record["helper"], binding_path=str(BINDING), binding_sha256=sha(BINDING),
        original_report_code_sha256=v1.BASE_SHA, original_training_binding_sha256=v1.BINDING_SHA, patch=record["patch"],
        previous_repair_binding_sha256=sha(v2_binding_path), actual_visual_review="pending", result_path=str(RESULT))
    base = load(v1.BASE, "frozen_ce_v3_renderer"); base.setup_style()
    changes, replacement = [], []

    def data_signature(ax):
        return [dict(x=base.array_sha(base.np.asarray(line.get_xdata())), y=base.array_sha(base.np.asarray(line.get_ydata())),
                     color=line.get_color(), marker=line.get_marker(), markersize=line.get_markersize(), linestyle=line.get_linestyle(),
                     linewidth=line.get_linewidth(), clip_on=line.get_clip_on(), zorder=line.get_zorder()) for line in ax.lines]

    class Writer(base.FigureWriter):
        def save(self, fig, stem, category, claim, records, input_paths, chart, caveat="", dpi=600):
            if stem != STEM:
                base.plt.close(fig); return
            if replacement:
                raise RuntimeError("Duplicate CE render")
            equivalence = ARCHIVE / "render_source_equivalence" / (stem + ".csv")
            base.write_csv(equivalence, records)
            if sha(equivalence) != previous["source_csv_sha256"]:
                raise RuntimeError("CE source CSV not byte-identical")
            fig.set_dpi(150); fig.canvas.draw()
            before = [dict(xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), x_ticks=ax.get_xticks().tolist(), y_ticks=ax.get_yticks().tolist(), lines=data_signature(ax)) for ax in fig.axes]
            points = [float(value) for ax in fig.axes for line in ax.lines for value in line.get_ydata()]
            if len(points) != 96 or max(points) <= before[0]["ylim"][1] or max(points) >= .31:
                raise RuntimeError("CE clipping/range evidence differs from authorized repair")
            for ax, old in zip(fig.axes, before):
                if abs(old["ylim"][1] - .28882452662347513) > 1e-15:
                    raise RuntimeError("Unexpected original CE ylim")
                ax.set_xlim(0, 12.35); ax.set_xticks(old["x_ticks"])
                ax.set_ylim(0, .31); ax.set_yticks(old["y_ticks"])
            fig.canvas.draw()
            after, clearance = [], []
            for ax, old in zip(fig.axes, before):
                new = dict(xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), x_ticks=ax.get_xticks().tolist(), y_ticks=ax.get_yticks().tolist(), lines=data_signature(ax))
                if new["xlim"] != [0.0, 12.35] or new["ylim"] != [0.0, .31] or new["lines"] != old["lines"] or new["x_ticks"] != old["x_ticks"] or new["y_ticks"] != old["y_ticks"]:
                    raise RuntimeError("CE scope exceeded ylim and retained v1 x-margin")
                after.append(new)
                for line in ax.lines:
                    radius = (line.get_markersize() + line.get_linewidth()) / 2 * 150 / 72
                    for x, y in zip(line.get_xdata(), line.get_ydata()):
                        display = ax.transData.transform((float(x), float(y)))
                        clearance.extend([float(ax.bbox.y1 - display[1] - radius), float(display[1] - ax.bbox.y0 - radius), float(ax.bbox.x1 - display[0] - radius)])
            if min(clearance) <= 0:
                raise RuntimeError("A CE marker still intersects top/bottom/right boundary")
            issues = self.qa.audit_layout(fig)
            if any(level == "FAIL" for level, _ in issues):
                raise RuntimeError("CE layout/glyph gate failed")
            size = tuple(fig.get_size_inches()); fig.set_dpi(600)
            files = [Path(path) for path in self.exporter.export_figure(fig, str(self.figures / stem), formats=["png", "pdf", "svg"], dpi=600,
                size_inches=size, tight=False, pad_inches=0, grayscale_preview=False)]
            color, gray = Path(previous["color_preview"]), Path(previous["grayscale_preview"])
            fig.savefig(color, dpi=150, facecolor="white")
            with base.Image.open(color) as image:
                image.convert("L").save(gray, dpi=(150, 150))
            base.plt.close(fig)
            with base.Image.open(self.figures / (stem + ".png")) as image:
                pixels = list(image.size)
                if min(image.info.get("dpi", [0, 0])) < 599: raise RuntimeError("600dpi missing")
            pdf = (self.figures / (stem + ".pdf")).read_bytes()
            if b"/CIDFontType2" not in pdf or b"/Subtype /Type3" in pdf: raise RuntimeError("TrueType PDF check failed")
            if "<text" not in (self.figures / (stem + ".svg")).read_text(encoding="utf-8"): raise RuntimeError("SVG editable text missing")
            new_entry = deepcopy(previous)
            new_entry.update(files=[dict(path=str(path), sha256=sha(path)) for path in files], color_preview_sha256=sha(color), grayscale_preview_sha256=sha(gray),
                png_dimensions=pixels, layout_issues=issues, actual_visual_review="pending", post_training_render_fix=provenance)
            replacement.append(new_entry)
            changes.append(dict(stem=stem, before=before, after=after, point_count=96, maximum_ce=max(points), minimum_marker_clearance_pixels_at_150dpi=min(clearance),
                source_csv_sha256_before=previous["source_csv_sha256"], source_csv_sha256_after=sha(previous["source_csv"]), regenerated_source_csv_sha256=sha(equivalence),
                source_csv_byte_identical=True, line_arrays_and_styles_identical=True, ticks_identical=True, layout_issues=issues, actual_visual_review="pending"))

    writer = Writer(ROOT); base.process_training(ROOT, writer)
    if len(replacement) != 1 or writer.pending:
        raise RuntimeError("Exactly one CE target expected")
    manifest["figures"] = [replacement[0] if row["stem"] == STEM else row for row in manifest["figures"]]
    manifest["post_training_render_fixes"] = [*manifest.get("post_training_render_fixes", []), provenance]
    manifest["actual_visual_review"] = "pending"
    for contract in contracts:
        if contract["stem"] == STEM: contract["post_training_render_fix"] = provenance
    write(contracts_path, contracts)
    contracts_md = ROOT / "reports/figure_contracts.md"
    contracts_md.write_text(contracts_md.read_text(encoding="utf-8") + "\n\n## CE range correction v3\n\nOnly process_q1_training_ce shared ylim changes to[0,.31], retaining v1 xlim[0,12.35], all ticks,96 point values/styles and original CSV bytes. Both previews await actual re-review. Helper SHA256=" + sha(__file__) + "; binding=" + str(BINDING) + ".\n", encoding="utf-8")
    report = Path(sources["report"])
    report.write_text(report.read_text(encoding="utf-8") + "\n\n## CE坐标范围修复记录 v3\n\n原共享CE纵轴上界0.28882452662347513低于Ridge BCE epoch3的真实CE值，现仅将两面板共享ylim设为0–0.31，保留v1横轴0–12.35、原刻度、96个点和全部线/标记样式、源CSV字节。其余15图与v1/v2全部证据不变。CE彩色/灰度预览等待独立重读。helper SHA256：`" + sha(__file__) + "`；绑定：`" + str(BINDING) + "`。\n", encoding="utf-8")
    sources["report_sha256"] = sha(report); sources["post_training_render_fixes"] = [*sources.get("post_training_render_fixes", []), provenance]
    write(sources_path, sources); manifest["comparison_report"]["sha256"] = sha(report); write(manifest_path, manifest)
    for path, expected in protected.items():
        if sha(path) != expected: raise RuntimeError("Protected v1/v2/unrelated artifact changed: " + path)
    for entry in manifest["figures"]: v1.check_entry(entry)
    changed = [path for path in v1.artifact_paths(previous) if path.suffix.lower() != ".csv"] + [manifest_path, contracts_path, contracts_md, report, sources_path]
    write(RESULT, dict(status="render_complete_pending_actual_visual_review", helper_sha256=sha(__file__), render_binding=dict(path=str(BINDING), sha256=sha(BINDING)),
        changes=changes, archived_files=len(archive_rows), archive_manifest_sha256=sha(archive_manifest), frozen_guard_after=v1.frozen_guard(), runner_exit_after=v1.runner_exited(),
        protected_files_verified=len(protected), prior_v1_v2_preserved=True, total_logical_figures=16,
        artifact_hashes=[dict(path=str(path), sha256=sha(path)) for path in changed], actual_visual_review="pending",
        metrics_changed=False, source_csv_changed=False, original_report_code_changed=False, training_binding_changed=False, p1_changed=False))
    print(json.dumps(dict(status="render_complete_pending_actual_visual_review", result=str(RESULT), helper_sha256=sha(__file__), figures=16, source_csv_byte_identical=True), ensure_ascii=False))


if __name__ == "__main__": main()
