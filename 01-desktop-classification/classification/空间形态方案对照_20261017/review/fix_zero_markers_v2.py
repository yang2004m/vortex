"""Scoped marker-only repair using the unchanged frozen report renderer.

Two result figures: scatter clip_on=False, zorder=3; mechanism panel b: line
clip_on=False, zorder=3 after a measured2.05px top overflow. All ranges, ticks,
data, line/marker shapes/colors/sizes and original CSV bytes remain unchanged.
Archives precede replacements; actual visual QA remains pending.
"""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
V1 = REVIEW / "fix_figure_margins_v1.py"
V1_SHA = "104f400b6de8b1328863ba0956664d5dbc8ccbedbfaf2bce65ed99253b594f85"
STEMS = ("result_q1_internal_confirmation", "result_q1_four_maps", "process_q1_fixed_strength")
ARCHIVE = REVIEW / "fix_zero_markers_v2_archive"
BINDING = REVIEW / "fix_zero_markers_v2_binding.json"
RESULT = REVIEW / "fix_zero_markers_v2_result.json"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    v1 = load(V1, "signed_margin_v1_dependency")
    sha, read, write = v1.sha, v1.read, v1.write
    if sha(V1) != V1_SHA:
        raise RuntimeError("Prior repair helper changed")
    before_guard, exit_evidence = v1.frozen_guard(), v1.runner_exited()
    if ARCHIVE.exists() or BINDING.exists() or RESULT.exists():
        raise RuntimeError("v2 archive/binding/result exists; preserve rather than overwrite")
    v1_result_path, v1_binding_path = REVIEW / "fix_figure_margins_v1_result.json", REVIEW / "fix_figure_margins_v1_binding.json"
    v1_result, v1_binding = read(v1_result_path), read(v1_binding_path)
    if sha(v1_binding_path) != v1_result["render_binding"]["sha256"]:
        raise RuntimeError("Prior render binding changed")
    # Before this repair all v1 artifacts, including metadata, must still match.
    for row in v1_result["artifact_hashes"]:
        if sha(row["path"]) != row["sha256"]:
            raise RuntimeError("Prior render artifact changed before v2: " + row["path"])
    manifest_path, contracts_path = ROOT / "reports/figure_manifest.json", ROOT / "reports/figure_contracts.json"
    source_manifest_path = ROOT / "reports/report_source_manifest.json"
    manifest, contracts, sources = read(manifest_path), read(contracts_path), read(source_manifest_path)
    entries = {row["stem"]: row for row in manifest["figures"]}
    if len(entries) != 16 or len(contracts) != 16:
        raise RuntimeError("Expected16 complete figures/contracts")
    for entry in entries.values():
        v1.check_entry(entry)
    targets = [entries[stem] for stem in STEMS]
    metadata = [manifest_path, contracts_path, ROOT / "reports/figure_contracts.md", ROOT / "reports/data_profile.json",
                source_manifest_path, Path(sources["report"])]
    comparison_tables = [Path(row["path"]) for row in sources["tables"]]
    archive_paths = list(dict.fromkeys([p for entry in targets for p in v1.artifact_paths(entry)] + metadata + comparison_tables))
    archive_rows = []
    for source in archive_paths:
        source = source.resolve()
        if not source.is_relative_to(ROOT):
            raise RuntimeError("Archive source escaped experiment root")
        destination = (ARCHIVE / source.relative_to(ROOT)).resolve()
        if not destination.is_relative_to(ARCHIVE.resolve()):
            raise RuntimeError("Archive destination escaped review")
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(source); shutil.copy2(source, destination)
        if sha(destination) != digest:
            raise RuntimeError("Archive verification failed")
        archive_rows.append(dict(original_absolute_path=str(source), archive_absolute_path=str(destination), sha256=digest))
    archive_manifest = ARCHIVE / "archive_manifest.json"
    write(archive_manifest, dict(status="verified_copy", entries=archive_rows))
    protected = {str(p.resolve()): sha(p) for entry in manifest["figures"] if entry["stem"] not in STEMS for p in v1.artifact_paths(entry)}
    protected.update({str(p.resolve()): sha(p) for p in comparison_tables + [ROOT / "reports/data_profile.json", V1, v1_result_path, v1_binding_path]})
    protected.update({str(p.resolve()): sha(p) for p in v1.ARCHIVE.rglob("*") if p.is_file()})
    protected.update({entry["source_csv"]: entry["source_csv_sha256"] for entry in targets})
    record = dict(status="bound_render_only", at=datetime.now(timezone.utc).isoformat(), helper=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        base_report=dict(path=str(v1.BASE), sha256=v1.BASE_SHA), training_binding=dict(path=str(v1.BINDING), sha256=v1.BINDING_SHA),
        previous_repair=dict(helper_sha256=V1_SHA, binding_path=str(v1_binding_path), binding_sha256=sha(v1_binding_path),
                             result_path=str(v1_result_path), result_sha256=sha(v1_result_path)),
        frozen_guard_before=before_guard, runner_exit=exit_evidence,
        patch=dict(stems=list(STEMS), result_figures="Only scatter clip_on=False and zorder=3", mechanism="Only panel b line clip_on=False and zorder=3",
                   mechanism_overflow_before_pixels_150dpi=2.049763297872346,
                   unchanged="All xlim/ylim/ticks/arrays/marker and line shapes/colors/sizes/sourceCSV bytes; no new negative ticks"),
        archive_manifest=dict(path=str(archive_manifest), sha256=sha(archive_manifest)))
    write(BINDING, record)
    provenance = dict(helper=record["helper"], binding_path=str(BINDING), binding_sha256=sha(BINDING),
        original_report_code_sha256=v1.BASE_SHA, original_training_binding_sha256=v1.BINDING_SHA, patch=record["patch"],
        previous_repair_binding_sha256=sha(v1_binding_path), actual_visual_review="pending", result_path=str(RESULT))
    base = load(v1.BASE, "frozen_zero_marker_renderer"); base.setup_style()
    replacements, changes = {}, []

    def signature(ax):
        def arr(value):
            return base.array_sha(base.np.asarray(value))
        return dict(xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()), x_ticks=ax.get_xticks().tolist(), y_ticks=ax.get_yticks().tolist(),
            lines=[dict(x=arr(line.get_xdata()), y=arr(line.get_ydata()), color=line.get_color(), linestyle=line.get_linestyle(),
                        marker=line.get_marker(), markersize=line.get_markersize(), linewidth=line.get_linewidth()) for line in ax.lines],
            scatter=[dict(offsets=arr(col.get_offsets()), sizes=arr(col.get_sizes()), facecolors=arr(col.get_facecolors()),
                          edgecolors=arr(col.get_edgecolors()), linewidths=arr(col.get_linewidths()), alpha=col.get_alpha(),
                          marker_paths=[dict(vertices=arr(path.vertices), codes=arr(path.codes) if path.codes is not None else None) for path in col.get_paths()]) for col in ax.collections])

    class ScopedWriter(base.FigureWriter):
        def save(self, fig, stem, category, claim, records, input_paths, chart, caveat="", dpi=600):
            if stem not in STEMS:
                base.plt.close(fig); return
            if stem in replacements or dpi != 600:
                raise RuntimeError("Unexpected/duplicate target render")
            previous = entries[stem]
            equivalent_csv = ARCHIVE / "render_source_equivalence" / (stem + ".csv")
            base.write_csv(equivalent_csv, records)
            if sha(equivalent_csv) != previous["source_csv_sha256"]:
                raise RuntimeError("Regenerated source CSV differs")
            fig.set_dpi(150); fig.canvas.draw()
            original = [signature(ax) for ax in fig.axes]
            clipping_evidence = []
            if stem == "process_q1_fixed_strength":
                ax = fig.axes[1]
                for line in ax.lines:
                    x, y = float(line.get_xdata()[-1]), float(line.get_ydata()[-1])
                    radius = (line.get_markersize() + line.get_linewidth()) / 2 * 150 / 72
                    point = ax.transData.transform((x, y))
                    clearance = float(ax.bbox.y1 - point[1] - radius)
                    if x != .75 or clearance >= 0 or not line.get_clip_on():
                        raise RuntimeError("Mechanism highest-marker clipping not reproduced; refuse assumed fix")
                    clipping_evidence.append(dict(panel="b", x=x, y=y, original_clip_on=True, original_zorder=line.get_zorder(),
                                                  top_clearance_pixels_150dpi=clearance, marker_radius_pixels_150dpi=radius))
                    line.set_clip_on(False); line.set_zorder(3)
            else:
                for panel, ax in enumerate(fig.axes):
                    if list(ax.get_ylim()) != [0.0, 1.0]:
                        raise RuntimeError("Result figure must retain ylim0..1")
                    for col in ax.collections:
                        offsets = base.np.asarray(col.get_offsets())
                        clipping_evidence.append(dict(panel=panel, zero_value_count=int((offsets[:, 1] == 0).sum()),
                            original_clip_on=col.get_clip_on(), original_zorder=col.get_zorder()))
                        col.set_clip_on(False); col.set_zorder(3)
            fig.canvas.draw()
            after = [signature(ax) for ax in fig.axes]
            if original != after:
                raise RuntimeError("Ranges/ticks/arrays/line or marker styles changed beyond clip/zorder")
            modified = [line for line in fig.axes[1].lines] if stem == "process_q1_fixed_strength" else [col for ax in fig.axes for col in ax.collections]
            if not modified or any(artist.get_clip_on() or artist.get_zorder() != 3 for artist in modified):
                raise RuntimeError("Marker clip/zorder repair not applied")
            issues = self.qa.audit_layout(fig)
            if any(level == "FAIL" for level, _ in issues):
                raise RuntimeError("Layout or glyph gate failed")
            size = tuple(fig.get_size_inches()); fig.set_dpi(600)
            files = [Path(path) for path in self.exporter.export_figure(fig, str(self.figures / stem), formats=["png", "pdf", "svg"],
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
                raise RuntimeError("SVG editable text missing")
            pdf = (self.figures / (stem + ".pdf")).read_bytes()
            if b"/CIDFontType2" not in pdf or b"/Subtype /Type3" in pdf:
                raise RuntimeError("TrueType PDF check failed")
            updated = deepcopy(previous)
            updated.update(files=[dict(path=str(path), sha256=sha(path)) for path in files], color_preview_sha256=sha(color), grayscale_preview_sha256=sha(gray),
                png_dimensions=pixels, layout_issues=issues, actual_visual_review="pending", post_training_render_fix=provenance)
            replacements[stem] = updated
            changes.append(dict(stem=stem, before=original, after=after, clipping_evidence=clipping_evidence,
                applied_clip_on=False, applied_zorder=3, axes_ticks_arrays_and_styles_identical=True,
                source_csv_sha256_before=previous["source_csv_sha256"], source_csv_sha256_after=sha(previous["source_csv"]),
                regenerated_source_csv_sha256=sha(equivalent_csv), source_csv_byte_identical=True, layout_issues=issues, actual_visual_review="pending"))

    writer = ScopedWriter(ROOT)
    base.prepare_results(ROOT, writer); base.prepare_mechanism(ROOT, writer)
    if set(replacements) != set(STEMS) or writer.pending:
        raise RuntimeError("Expected exactly three registered target renders")
    manifest["figures"] = [replacements.get(entry["stem"], entry) for entry in manifest["figures"]]
    manifest["post_training_render_fixes"] = [*manifest.get("post_training_render_fixes", []), provenance]
    manifest["actual_visual_review"] = "pending"
    for contract in contracts:
        if contract["stem"] in STEMS:
            contract["post_training_render_fix"] = provenance
    write(contracts_path, contracts)
    note = ("\n\n## Marker visibility correction v2\n\nTwo result figures: scatter clip_on=False, zorder=3; mechanism panel b line: same change after measured alpha.75 top overflow. All axis limits/ticks/arrays/styles/CSV bytes preserved.\n\n"
            "Helper SHA256=" + sha(__file__) + "; binding=" + str(BINDING) + ". Six affected actual previews remain pending. Prior v1 evidence unchanged.\n")
    contracts_md = ROOT / "reports/figure_contracts.md"
    contracts_md.write_text(contracts_md.read_text(encoding="utf-8") + note, encoding="utf-8")
    report = Path(sources["report"])
    report.write_text(report.read_text(encoding="utf-8") + "\n\n## 标记显示修复记录 v2\n\n两幅结果图的零值散点被边界裁切，另固定强度图面板b的alpha0.75标记有2.05px顶部溢出。此次仅关闭对应scatter/line的clip并将zorder设为3，保持ylim、xlim、刻度、数组、形状、大小、颜色和全部源CSV字节不变；未新增负刻度，未改变任何实验指标。v1全部证据保留。六个受影响彩色/灰度预览等待独立实际重读。\n\nhelper SHA256：`" + sha(__file__) + "`；绑定：`" + str(BINDING) + "`。\n", encoding="utf-8")
    sources["report_sha256"] = sha(report)
    sources["post_training_render_fixes"] = [*sources.get("post_training_render_fixes", []), provenance]
    write(source_manifest_path, sources)
    manifest["comparison_report"]["sha256"] = sha(report)
    write(manifest_path, manifest)
    for path, expected in protected.items():
        if sha(path) != expected:
            raise RuntimeError("Protected prior repair/unrelated artifact/sourceCSV changed: " + path)
    after_guard, after_exit = v1.frozen_guard(), v1.runner_exited()
    for entry in manifest["figures"]:
        v1.check_entry(entry)
    changed = [path for entry in targets for path in v1.artifact_paths(entry) if path.suffix.lower() != ".csv"]
    changed += [manifest_path, contracts_path, contracts_md, report, source_manifest_path]
    write(RESULT, dict(status="render_complete_pending_actual_visual_review", helper_sha256=sha(__file__),
        render_binding=dict(path=str(BINDING), sha256=sha(BINDING)), changes=changes, archived_files=len(archive_rows),
        archive_manifest_sha256=sha(archive_manifest), frozen_guard_after=after_guard, runner_exit_after=after_exit,
        protected_files_verified=len(protected), prior_v1_preserved=True, total_logical_figures=16,
        artifact_hashes=[dict(path=str(path), sha256=sha(path)) for path in changed], actual_visual_review="pending",
        metrics_changed=False, source_csv_changed=False, original_report_code_changed=False, training_binding_changed=False, p1_changed=False))
    print(json.dumps(dict(status="render_complete_pending_actual_visual_review", helper_sha256=sha(__file__), result=str(RESULT), figures=16,
                          source_csv_byte_identical=True, prior_v1_preserved=True), ensure_ascii=False))


if __name__ == "__main__":
    main()
