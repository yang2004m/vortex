"""Verify completed P2 evidence, then optionally update three delivery files.

Default and --check-only are strictly read-only. --apply is for the root agent
after all named audits are final PASS. This is a delivery-metadata integrity
operation, not the final independent acceptance gate. It never changes frozen
code/config, P1, models, results, tables, figures, pipeline/process state, or
final_acceptance. Existing archives/update records are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
MANIFEST = ROOT / "reports/figure_manifest.json"
SOURCES = ROOT / "reports/report_source_manifest.json"
REPORT = ROOT / "reports/空间形态方案对照报告.md"
BINDING = ROOT / "results/binding.json"
BINDING_SHA = "8cb9139d1dcb2d7723ce85d62249c3d5356912c686e6297da638d3b2075beb33"
BASE_SHA = "97e5773a852f85ff2dda5747265213bf464bb97c6b89feb7efdcae1ae2ed37c8"
ARCHIVE = REVIEW / "final_delivery_archive"
UPDATE = REVIEW / "final_delivery_update.json"
EXPECTED_COUNTS = {"raw": 3, "process": 3, "result": 3, "flow": 1, "case": 6}
CHECKS = {"glyphs", "cropping", "text_overlap", "panel_alignment", "panel_spacing",
          "color_or_grayscale", "data_coverage", "cross_panel_scales"}
ARMS = {"baseline", "highres", "dsconv", "c4", "graph", "ridge_bce", "cldice", "dino"}


class GateError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def sha(path):
    path = Path(path)
    require(path.is_file(), "Missing required file: " + str(path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(2 ** 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read(path):
    path = Path(path)
    require(path.is_file(), "Missing required JSON: " + str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as error:
        raise GateError("Unreadable JSON " + str(path) + ": " + str(error)) from error


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def file_records(records, label):
    require(isinstance(records, list), label + " must be a list of path/SHA records")
    for row in records:
        require(isinstance(row, dict) and isinstance(row.get("path"), str) and isinstance(row.get("sha256"), str),
                "Bad path/SHA schema: " + label)
        require(sha(row["path"]) == row["sha256"], "Stale hash in " + label + ": " + row["path"])


def archived_repair_records(records, later_archive_rows, authorized_replaced_paths=()):
    """A later render repair may replace shared metadata, never old evidence.

    Only shared metadata or explicitly authorized later figure replacements
    may resolve to their exact original bytes in a verified later archive.
    """
    shared = {str(path.resolve()) for path in (MANIFEST, SOURCES, REPORT, ROOT / "reports/figure_contracts.json", ROOT / "reports/figure_contracts.md")}
    shared.update(str(Path(path).resolve()) for path in authorized_replaced_paths)
    indexed = {(str(Path(row["original_absolute_path"]).resolve()), row["sha256"]): row["archive_absolute_path"] for row in later_archive_rows}
    for row in records:
        current = str(Path(row["path"]).resolve())
        if sha(current) == row["sha256"]:
            continue
        require(current in shared, "A prior repair artifact changed without an authorized successor: " + current)
        archive = indexed.get((current, row["sha256"]))
        require(archive is not None and sha(archive) == row["sha256"], "Prior repair artifact lacks exact verified later archive copy: " + current)


def evidence_map(value, key, label):
    mapping = value.get(key)
    require(isinstance(mapping, dict) and bool(mapping), "Missing nonempty " + key + " in " + label)
    for path, expected in mapping.items():
        require(isinstance(path, str) and isinstance(expected, str) and len(expected) == 64,
                "Bad evidence hash map in " + label)
        require(sha(path) == expected, "Stale evidence file in " + label + ": " + path)
    return mapping


def pass_audit(name):
    path = REVIEW / name
    value = read(path)
    require(value.get("status") == "PASS", name + " is not PASS: " + str(value.get("status")))
    require(value.get("failures") == [], name + " must contain failures: []")
    if "failure_count" in value:
        require(value["failure_count"] == 0, name + " has nonzero failure_count")
    return value


def frozen_guard():
    require(sha(BINDING) == BINDING_SHA, "Frozen training binding SHA differs")
    binding = read(BINDING)
    require(isinstance(binding.get("source_sha256"), dict) and len(binding["source_sha256"]) == 66, "Expected66 frozen source files")
    require(isinstance(binding.get("asset_sha256"), dict) and len(binding["asset_sha256"]) == 25, "Expected25 frozen assets")
    for key in ("source_sha256", "asset_sha256"):
        for path, expected in binding[key].items():
            require(sha(path) == expected, "Frozen " + key + " changed: " + path)
    require(sha(ROOT / "code/report_morphology.py") == BASE_SHA, "Frozen report code SHA differs")
    require(sha(REVIEW / "p1_acceptance.json") == binding["p1_sha256"], "Frozen P1 SHA differs")
    config = read(ROOT / "config.json")
    require(config["source_checkpoint_sha256"] == binding["source_checkpoint_sha256"], "Source checkpoint contract differs")
    require(sha(config["source_checkpoint"]) == binding["source_checkpoint_sha256"], "Source checkpoint bytes changed")
    return binding


def primary(result, fold):
    rows = [row for row in result["localization_summaries"]
            if row["map"] == "M3_PSA_x_SAF" and row["gate"] == "ungated" and row["fold"] == fold]
    require(len(rows) == 1 and rows[0].get("status") == "evaluated", "Primary metric missing/withheld: " + fold)
    row = rows[0]
    for key in ("f1", "tp", "fp", "fn"):
        require(isinstance(row[key], (int, float)) and math.isfinite(float(row[key])), "Nonfinite primary metric")
    denominator = 2 * row["tp"] + row["fp"] + row["fn"]
    recomputed = 2 * row["tp"] / denominator if denominator else 0.0
    require(abs(float(row["f1"]) - recomputed) <= 1e-15, "Primary F1/count mismatch")
    return row


def negative_conclusion():
    selection = read(ROOT / "results/selection.json")
    ranked = selection.get("ranked_adaptations", [])
    require(selection.get("locked") is True and selection.get("selection_scope") == "development", "Selection is not stage1 development-locked")
    require({row["arm"] for row in ranked} == ARMS - {"baseline"} and len(ranked) == 7, "Selection coverage differs")
    require(all(row.get("qualified") is False for row in ranked), "Conclusion expected no qualified adaptation")
    require(selection.get("fallback_unqualified_candidate") is True and selection.get("candidate_arms") == ["c4"]
            and selection.get("diagnostic_arm") == "c4", "Conclusion expected the locked C4 fallback")
    screen = read(ROOT / "results/screen_summary.json")
    confirmation = read(ROOT / "results/confirmation_summary.json")
    require(isinstance(screen, list) and isinstance(confirmation, list), "Expected direct summary result lists")
    def one(values, arm, seed):
        matches = [row for row in values if row["arm"] == arm and int(row["seed"]) == seed]
        require(len(matches) == 1 and matches[0].get("status") == "complete", "Missing completed result: " + arm + "/" + str(seed))
        stored = read(matches[0]["paths"]["result"])
        require(stored == matches[0], "Summary/result payload mismatch")
        return matches[0]
    c4_screen = primary(one(screen, "c4", 2026), "development")
    base_screen = primary(one(screen, "baseline", 2026), "development")
    c4_dev = [primary(one(confirmation, "c4", seed), "development") for seed in (2026, 26, 42)]
    base_dev = [primary(one(confirmation, "baseline", seed), "development") for seed in (2026, 26, 42)]
    c4_conf = [primary(one(confirmation, "c4", seed), "confirmation") for seed in (2026, 26, 42)]
    mean = lambda rows: math.fsum(float(row["f1"]) for row in rows) / len(rows)
    values = dict(c4_screen_dev_f1=c4_screen["f1"], baseline_screen_dev_f1=base_screen["f1"],
        c4_three_seed_dev_f1_mean=mean(c4_dev), baseline_three_seed_dev_f1_mean=mean(base_dev),
        c4_confirmation_f1_mean=mean(c4_conf), c4_confirmation_f1_min=min(row["f1"] for row in c4_conf),
        c4_confirmation_f1_max=max(row["f1"] for row in c4_conf), c4_confirmation_tp=[row["tp"] for row in c4_conf])
    expected = {"c4_screen_dev_f1": "4.84", "baseline_screen_dev_f1": "4.72", "c4_three_seed_dev_f1_mean": "4.60",
                "baseline_three_seed_dev_f1_mean": "5.00", "c4_confirmation_f1_mean": "4.64"}
    for key, percentage in expected.items():
        require(f'{values[key] * 100:.2f}' == percentage, "Requested conclusion no longer matches data: " + key)
    require(values["c4_confirmation_f1_min"] == 0 and abs(values["c4_confirmation_f1_max"] - .1) <= 1e-15
            and values["c4_confirmation_tp"] == [1, 2, 0], "C4 confirmation range/TP differs")
    text = ("本轮八臂比较中没有适配达到预注册工程门槛，C4仅作为未达门槛的fallback继续复核。"
        "stage1单seed开发F1为C4 4.84%、baseline 4.72%；三seed开发均值为C4 4.60%、baseline 5.00%。"
        "C4内部confirmation F1均值4.64%，范围0–10%，三个seed的TP仅1/2/0，结果不稳定。"
        "本轮预算内未发现可确认的空间形态改善，不支持独立泛化、shortcut消除或泄漏已修复的结论。")
    return text, values


def preflight():
    require(not ARCHIVE.exists() and not UPDATE.exists(), "Final delivery archive/update already exists; refuse overwrite")
    binding = frozen_guard()
    manifest, sources = read(MANIFEST), read(SOURCES)
    require(dict(Counter(row["category"] for row in manifest["figures"])) == EXPECTED_COUNTS and len(manifest["figures"]) == 16,
            "Expected16 figures: raw3/process3/result3/flow1/case6")
    require(manifest.get("pending") == [], "Figure generation still has pending items")
    training = pass_audit("p2_training_audit.json")
    cache = pass_audit("p2_cache_audit.json")
    training_evidence = evidence_map(training, "evidence_sha256", "p2_training_audit.json")
    cache_evidence = evidence_map(cache, "evidence_files_sha256", "p2_cache_audit.json")
    artifact = pass_audit("p2_artifact_audit.json")
    require(artifact.get("figure_manifest_sha256") == sha(MANIFEST), "Artifact audit is stale for the current figure_manifest")
    require(artifact.get("logical_counts") == EXPECTED_COUNTS and artifact.get("exports") == 48 and artifact.get("preview_views") == 32,
            "Artifact audit coverage differs")
    file_records(artifact.get("checked_files"), "artifact checked_files")
    fonts = artifact.get("actual_pdf_fonts")
    require(isinstance(fonts, list) and len(fonts) == 16 and all(row.get("embedded_truetype_no_type3") is True for row in fonts),
            "Actual PDF font audit incomplete")
    for row in fonts:
        require(sha(row["pdf"]) == row["sha256"] and sha(row["log"]) == row["log_sha256"], "PDF font evidence stale")
    skill = artifact.get("strict_skill_audits")
    require(isinstance(skill, list) and len(skill) == 2 and all(row.get("returncode") == 0 for row in skill), "Strict figure skill audits incomplete")
    for row in skill:
        require(sha(row["log"]) == row["log_sha256"], "Skill audit log stale")
    figures = {row["stem"]: row for row in manifest["figures"]}
    require(len(figures) == 16, "Duplicate figure stem")
    expected_views = {(stem, kind) for stem in figures for kind in ("color", "grayscale")}
    seen, per_figure, visual_evidence = set(), {}, []
    for name, expected_count, case_only in (("p2_report_visual_review.json", 20, False), ("p2_case_visual_review.json", 12, True)):
        path = REVIEW / name; audit = read(path)
        require(audit.get("status") == "PASS" and audit.get("actual_views") == expected_count, name + " is not a complete actual-view PASS")
        items = audit.get("items")
        require(isinstance(items, list) and len(items) == expected_count, name + " items coverage differs")
        for item in items:
            stem, kind = item.get("stem"), item.get("kind")
            key = (stem, kind)
            require(key in expected_views and key not in seen, "Unexpected/duplicate actual view: " + repr(key))
            require((figures[stem]["category"] == "case") is case_only, "Actual-view evidence belongs to wrong category")
            require(item.get("status") == "PASS" and isinstance(item.get("checks"), dict) and set(item["checks"]) == CHECKS
                    and all(value == "PASS" for value in item["checks"].values()), "Eight visual checks not all PASS: " + repr(key))
            require(isinstance(item.get("actual_view_method"), str) and bool(item["actual_view_method"].strip()), "Actual viewing method missing")
            expected_path, expected_sha = figures[stem][kind + "_preview"], figures[stem][kind + "_preview_sha256"]
            require(Path(item["path"]).resolve() == Path(expected_path).resolve() and item["sha256"] == expected_sha and sha(item["path"]) == expected_sha,
                    "Actual-view path/SHA is stale: " + repr(key))
            seen.add(key)
            per_figure.setdefault(stem, []).append(dict(kind=kind, preview_path=expected_path, preview_sha256=expected_sha,
                evidence_path=str(path), evidence_sha256=sha(path), checks=item["checks"], actual_view_method=item["actual_view_method"]))
        visual_evidence.append(path)
    require(seen == expected_views and len(seen) == 32, "Actual views do not cover all32 unique stem/kind pairs")
    repair_path = REVIEW / "fix_figure_margins_v1_result.json"
    v2_path = REVIEW / "fix_zero_markers_v2_result.json"
    v2 = read(v2_path)
    require(v2.get("status") == "render_complete_pending_actual_visual_review" and v2.get("prior_v1_preserved") is True,
            "v2 marker repair is incomplete or did not preserve v1")
    for key in ("metrics_changed", "source_csv_changed", "original_report_code_changed", "training_binding_changed", "p1_changed"):
        require(v2.get(key) is False, "v2 did not preserve " + key)
    expected_v2 = {"result_q1_internal_confirmation", "result_q1_four_maps", "process_q1_fixed_strength"}
    require(v2.get("total_logical_figures") == 16 and {row["stem"] for row in v2.get("changes", [])} == expected_v2
            and len(v2["changes"]) == 3, "v2 expected exactly the three authorized marker repairs")
    for row in v2["changes"]:
        require(row.get("source_csv_byte_identical") is True and row.get("axes_ticks_arrays_and_styles_identical") is True
                and row.get("applied_clip_on") is False and row.get("applied_zorder") == 3
                and row["before"] == row["after"], "v2 exceeded marker clip/zorder-only scope")
        require(row["source_csv_sha256_before"] == row["source_csv_sha256_after"] == row["regenerated_source_csv_sha256"]
                == sha(figures[row["stem"]]["source_csv"]), "v2 source CSV bytes changed")
    v3_path = REVIEW / "fix_ce_range_v3_result.json"
    v3 = read(v3_path)
    require(v3.get("status") == "render_complete_pending_actual_visual_review" and v3.get("prior_v1_v2_preserved") is True,
            "v3 CE repair incomplete or earlier evidence not preserved")
    for key in ("metrics_changed", "source_csv_changed", "original_report_code_changed", "training_binding_changed", "p1_changed"):
        require(v3.get(key) is False, "v3 did not preserve " + key)
    require(v3.get("total_logical_figures") == 16 and len(v3.get("changes", [])) == 1, "v3 must repair exactly one CE figure")
    ce = v3["changes"][0]
    require(ce.get("stem") == "process_q1_training_ce" and ce.get("point_count") == 96 and ce.get("ticks_identical") is True
            and ce.get("line_arrays_and_styles_identical") is True and ce.get("source_csv_byte_identical") is True
            and ce.get("minimum_marker_clearance_pixels_at_150dpi", 0) > 0, "v3 CE data/marker scope differs")
    require(ce["source_csv_sha256_before"] == ce["source_csv_sha256_after"] == ce["regenerated_source_csv_sha256"]
            == sha(figures[ce["stem"]]["source_csv"]), "v3 CE source CSV bytes changed")
    require(len(ce["before"]) == len(ce["after"]) == 2, "v3 CE panel coverage differs")
    for before, after in zip(ce["before"], ce["after"]):
        require(after["xlim"] == [0.0, 12.35] and after["ylim"] == [0.0, .31] and before["lines"] == after["lines"]
                and before["x_ticks"] == after["x_ticks"] and before["y_ticks"] == after["y_ticks"], "v3 exceeded CE ylim-only repair with retained v1 x-margin")
    file_records(v3.get("artifact_hashes"), "v3 repair current artifact_hashes")
    v3_binding_path = Path(v3["render_binding"]["path"])
    require(sha(v3_binding_path) == v3["render_binding"]["sha256"], "v3 binding SHA stale")
    v3_binding = read(v3_binding_path)
    require(sha(v3_binding["helper"]["path"]) == v3["helper_sha256"] == v3_binding["helper"]["sha256"], "v3 helper changed")
    require(v3_binding["base_report"]["sha256"] == BASE_SHA and v3_binding["training_binding"]["sha256"] == BINDING_SHA,
            "v3 did not use original frozen report/binding")
    v3_archive_manifest = Path(v3_binding["archive_manifest"]["path"])
    require(sha(v3_archive_manifest) == v3_binding["archive_manifest"]["sha256"] == v3["archive_manifest_sha256"], "v3 archive manifest stale")
    v3_archive_rows = read(v3_archive_manifest)["entries"]
    for row in v3_archive_rows:
        require(sha(row["archive_absolute_path"]) == row["sha256"], "Pre-v3 evidence archive changed")
    archived_repair_records(v2.get("artifact_hashes"), v3_archive_rows)
    v2_binding_path = Path(v2["render_binding"]["path"])
    require(sha(v2_binding_path) == v2["render_binding"]["sha256"], "v2 binding SHA stale")
    v2_binding = read(v2_binding_path)
    require(sha(v2_binding["helper"]["path"]) == v2["helper_sha256"] == v2_binding["helper"]["sha256"], "v2 helper changed")
    require(v2_binding["base_report"]["sha256"] == BASE_SHA and v2_binding["training_binding"]["sha256"] == BINDING_SHA,
            "v2 did not use original frozen report/binding")
    v2_archive_manifest = Path(v2_binding["archive_manifest"]["path"])
    require(sha(v2_archive_manifest) == v2_binding["archive_manifest"]["sha256"] == v2["archive_manifest_sha256"], "v2 archive manifest stale")
    v2_archive_rows = read(v2_archive_manifest)["entries"]
    for row in v2_archive_rows:
        require(sha(row["archive_absolute_path"]) == row["sha256"], "Pre-v2 evidence archive changed")
    repair = read(repair_path)
    require(repair.get("status") == "render_complete_pending_actual_visual_review", "Unknown render repair result state")
    for key in ("metrics_changed", "source_csv_changed", "original_report_code_changed", "training_binding_changed", "p1_changed"):
        require(repair.get(key) is False, "Repair did not preserve " + key)
    require(repair.get("total_logical_figures") == 16 and len(repair.get("changes", [])) == 2, "Repair coverage differs")
    for row in repair["changes"]:
        require(row.get("source_csv_byte_identical") is True and row["source_csv_sha256_before"] == row["source_csv_sha256_after"]
                == sha(figures[row["stem"]]["source_csv"]), "Repair source CSV changed")
    ce_superseded = [row["path"] for row in figures["process_q1_training_ce"]["files"]]
    ce_superseded += [figures["process_q1_training_ce"][kind + "_preview"] for kind in ("color", "grayscale")]
    archived_repair_records(repair.get("artifact_hashes"), v2_archive_rows + v3_archive_rows, ce_superseded)
    render_binding_path = Path(repair["render_binding"]["path"])
    require(sha(render_binding_path) == repair["render_binding"]["sha256"], "Repair binding SHA stale")
    render_binding = read(render_binding_path)
    require(sha(render_binding["helper"]["path"]) == repair["helper_sha256"] == render_binding["helper"]["sha256"], "Repair helper changed")
    require(render_binding["base_report"]["sha256"] == BASE_SHA and render_binding["training_binding"]["sha256"] == BINDING_SHA,
            "Repair did not use original frozen binding/base")
    require(sha(render_binding["archive_manifest"]["path"]) == render_binding["archive_manifest"]["sha256"], "Repair archive manifest stale")
    for row in read(render_binding["archive_manifest"]["path"])["entries"]:
        require(sha(row["archive_absolute_path"]) == row["sha256"], "Archived pre-repair evidence changed")
    previous = v2_binding["previous_repair"]
    require(Path(previous["result_path"]).resolve() == repair_path.resolve() and sha(repair_path) == previous["result_sha256"]
            and Path(previous["binding_path"]).resolve() == render_binding_path.resolve()
            and sha(render_binding_path) == previous["binding_sha256"]
            and previous["helper_sha256"] == repair["helper_sha256"], "v2 -> v1 repair chain differs")
    v3_previous = v3_binding["previous_repair"]
    require(Path(v3_previous["result_path"]).resolve() == v2_path.resolve() and sha(v2_path) == v3_previous["result_sha256"]
            and Path(v3_previous["binding_path"]).resolve() == v2_binding_path.resolve()
            and sha(v2_binding_path) == v3_previous["binding_sha256"], "v3 -> v2 repair chain differs")
    fixes = manifest.get("post_training_render_fixes", [])
    require(len(fixes) == 3 and {row["binding_sha256"] for row in fixes} == {sha(render_binding_path), sha(v2_binding_path), sha(v3_binding_path)},
            "Manifest does not retain the complete three-repair provenance chain")
    require(Path(sources["report"]).resolve() == REPORT.resolve() and sha(REPORT) == sources["report_sha256"]
            == manifest["comparison_report"]["sha256"], "Comparison report hashes disagree")
    file_records(sources.get("tables"), "report tables")
    file_records(sources.get("input_sources"), "report input_sources")
    for entry in figures.values():
        file_records(entry["files"], "figure exports")
        require(len(entry["files"]) == 3 and {Path(row["path"]).suffix for row in entry["files"]} == {".png", ".pdf", ".svg"}, "Figure export coverage differs")
        require(sha(entry["source_csv"]) == entry["source_csv_sha256"], "Figure CSV changed")
        file_records(entry["source_files"], "figure source_files")
    text, conclusion_values = negative_conclusion()
    evidence_paths = [REVIEW / name for name in ("p2_training_audit.json", "p2_cache_audit.json", "p2_artifact_audit.json")]
    evidence_paths += visual_evidence + [repair_path, render_binding_path, Path(render_binding["archive_manifest"]["path"]),
        v2_path, v2_binding_path, v2_archive_manifest, v3_path, v3_binding_path, v3_archive_manifest,
        Path(render_binding["helper"]["path"]), Path(v2_binding["helper"]["path"]), Path(v3_binding["helper"]["path"]), REVIEW / "p1_acceptance.json", BINDING,
        ROOT / "results/selection.json", ROOT / "results/screen_summary.json", ROOT / "results/confirmation_summary.json"]
    protected = {str(Path(path).resolve()): expected for mapping in (training_evidence, cache_evidence, binding["source_sha256"], binding["asset_sha256"]) for path, expected in mapping.items()}
    for entry in figures.values():
        for row in entry["files"] + entry["source_files"]:
            protected[str(Path(row["path"]).resolve())] = row["sha256"]
        for kind in ("color", "grayscale"):
            protected[str(Path(entry[kind + "_preview"]).resolve())] = entry[kind + "_preview_sha256"]
        protected[str(Path(entry["source_csv"]).resolve())] = entry["source_csv_sha256"]
    for row in sources["tables"] + sources["input_sources"]:
        protected[str(Path(row["path"]).resolve())] = row["sha256"]
    for path in (ROOT / "results").rglob("*"):
        if path.is_file():
            protected[str(path.resolve())] = sha(path)
    for path in evidence_paths + [ROOT / "process.json", ROOT / "reports/data_profile.json", ROOT / "reports/figure_contracts.json", ROOT / "reports/figure_contracts.md"]:
        protected[str(path.resolve())] = sha(path)
    for archive_path in (render_binding["archive_manifest"]["path"], v2_archive_manifest, v3_archive_manifest):
        for path in Path(archive_path).parent.rglob("*"):
            if path.is_file():
                protected[str(path.resolve())] = sha(path)
    for intended in (REPORT, MANIFEST, SOURCES):
        protected.pop(str(intended.resolve()), None)
    artifact_snapshot_inputs = [dict(path=str(REVIEW / "p2_artifact_audit.json"), sha256=sha(REVIEW / "p2_artifact_audit.json"))]
    artifact_snapshot_inputs += [dict(path=row["log"], sha256=row["log_sha256"]) for row in fonts + skill]
    return dict(manifest=manifest, sources=sources, per_figure=per_figure, conclusion=text, conclusion_values=conclusion_values,
                evidence=[dict(path=str(path), sha256=sha(path)) for path in evidence_paths], protected=protected,
                artifact_snapshot_inputs=artifact_snapshot_inputs)


def snapshot_artifact_evidence(state, old_manifest_sha):
    """Freeze the pre-update audit and18 logs; never bind a mutable live audit.

    JSON and logs are copied byte-for-byte. The index maps original log paths
    embedded in the audit JSON to their immutable copies. The final live audit
    will be rerun by root after metadata changes and bound by the reproduction
    manifest, without any reverse rewrite of this report/figure manifest.
    """
    directory = ARCHIVE / "pre_finalization_artifact"
    require(not directory.exists(), "Pre-finalization artifact snapshot already exists")
    rows = []
    require(len(state["artifact_snapshot_inputs"]) == 19, "Expected artifact JSON +16 font +2 strict logs")
    for row in state["artifact_snapshot_inputs"]:
        source = Path(row["path"]).resolve()
        require(source.is_relative_to(REVIEW), "Artifact snapshot source escaped review directory")
        target = (directory / source.relative_to(REVIEW)).resolve()
        require(target.is_relative_to(directory.resolve()) and not target.exists(), "Artifact snapshot path escaped or exists")
        require(sha(source) == row["sha256"], "Live artifact evidence changed before snapshot: " + str(source))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        require(sha(target) == row["sha256"], "Artifact snapshot byte verification failed")
        rows.append(dict(original_path=str(source), snapshot_path=str(target), sha256=row["sha256"]))
    index = directory / "snapshot_manifest.json"
    index.write_bytes(encoded(dict(status="immutable_verified_copy", source_figure_manifest_sha256=old_manifest_sha,
        note="Original audit JSON/log bytes retained; resolve original log paths with this mapping. Final live audit will be rerun after report metadata updates and bound separately by root.", files=rows)))
    live_artifact = (REVIEW / "p2_artifact_audit.json").resolve()
    evidence = [row for row in state["evidence"] if Path(row["path"]).resolve() != live_artifact]
    evidence += [dict(path=row["snapshot_path"], sha256=row["sha256"]) for row in rows]
    evidence.append(dict(path=str(index), sha256=sha(index)))
    # These exact19 live audit outputs are intentionally allowed to change in
    # the root's subsequent export audit. Their immutable copies replace them
    # in this operation's evidence and protected-file records.
    for row in rows:
        state["protected"].pop(row["original_path"], None)
        state["protected"][row["snapshot_path"]] = row["sha256"]
    state["protected"][str(index)] = sha(index)
    state["evidence"] = evidence
    return dict(manifest_path=str(index), manifest_sha256=sha(index), files=rows,
                live_audit_policy="Root reruns live artifact audit after three-file update and binds it in reproduction manifest; no reverse manifest update")


def main(apply=False):
    state = preflight()
    if not apply:
        print(json.dumps(dict(status="preflight_PASS_read_only", views=32, figures=16, protected_files=len(state["protected"]),
                              conclusion=state["conclusion"], next_step="Root may explicitly run --apply after final evidence is ready"), ensure_ascii=False))
        return
    old_paths = (REPORT, MANIFEST, SOURCES)
    old_hashes = {str(path): sha(path) for path in old_paths}
    old_text = REPORT.read_text(encoding="utf-8")
    old_status = "状态：`pending_actual_P2`。报告由真实落盘结果生成，尚缺的评估、训练、图板或独立质检保持pending。"
    require(old_text.count(old_status) == 1, "Expected original pending report status exactly once")
    new_status = ("状态：`verified_P2_evidence`。训练、缓存、导出及32个实际视图的P2证据已通过核验；最终独立验收与复现清单由根另行生成。 " + state["conclusion"])
    new_text = old_text.replace(old_status, new_status, 1)
    require(new_text.count("实际视觉质检=pending") == 16, "Expected16 pending per-figure report status labels")
    new_text = new_text.replace("实际视觉质检=pending", "实际视觉质检=PASS")
    final_pending = "最终结论状态仍为`pending_actual_P2`；缺失结果不填充、不外推。"
    require(new_text.count(final_pending) == 1, "Expected original final pending statement")
    new_text = new_text.replace(final_pending, "本报告P2证据状态为`verified_P2_evidence`；最终验收与复现清单由根另行完成。未纳入锁定计划的比较仍保持not_scheduled_in_locked_plan，缺失数值不填充、不外推。", 1)
    new_text += ("\n\n## 交付元数据核验记录\n\n32个彩色/灰度视图已逐项通过八项实际检查并绑定当前preview SHA；三轮修复涉及的五幅图也已重读。"
                 "本次仅更新报告和清单的状态、阴性结论说明及证据链接；所有表格行、CSV、图像、模型和实验指标保持原字节。"
                 "历史修复记录中的pending描述保留其当时状态。本操作不生成最终独立验收或复现清单。\n\n"
                 "脚本：`" + str(Path(__file__).resolve()) + "`；SHA256：`" + sha(__file__) + "`；变更记录：`" + str(UPDATE) + "`。\n")
    require([line for line in old_text.splitlines() if line.startswith("|")] == [line for line in new_text.splitlines() if line.startswith("|")],
            "A Markdown table row would change")
    require("pending_actual_P2" not in new_text, "Unresolved report status token remains")
    require(not ARCHIVE.exists() and not UPDATE.exists(), "Final delivery archive/update appeared during preflight")
    archive_rows = []
    for path in old_paths:
        target = (ARCHIVE / path.relative_to(ROOT)).resolve()
        require(target.is_relative_to(ARCHIVE.resolve()), "Archive path escaped authorized directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        require(sha(target) == old_hashes[str(path)], "Archive verification failed")
        archive_rows.append(dict(original_path=str(path), archive_path=str(target), sha256=old_hashes[str(path)]))
    (ARCHIVE / "archive_manifest.json").write_bytes(encoded(dict(status="verified_copy", files=archive_rows)))
    artifact_snapshot = snapshot_artifact_evidence(state, old_hashes[str(MANIFEST)])
    provenance = dict(scope="delivery_metadata_integrity_only_not_final_independent_gate", script_path=str(Path(__file__).resolve()),
        script_sha256=sha(__file__), update_record_path=str(UPDATE), input_evidence=state["evidence"],
        old_figure_manifest_sha256=old_hashes[str(MANIFEST)], total_views=32, total_figures=16,
        pre_finalization_artifact_snapshot=artifact_snapshot,
        numerical_conclusion=state["conclusion_values"], final_acceptance="not_written; root responsible")
    manifest, sources = deepcopy(state["manifest"]), deepcopy(state["sources"])
    for entry in manifest["figures"]:
        entry["actual_visual_review"] = "PASS"
        entry["actual_visual_review_evidence"] = state["per_figure"][entry["stem"]]
    manifest["actual_visual_review"] = "PASS"
    manifest["status"] = "verified_P2_evidence_pending_root_final_gate"
    manifest["delivery_finalization"] = provenance
    report_bytes = new_text.encode("utf-8")
    report_hash = hashlib.sha256(report_bytes).hexdigest()
    manifest["comparison_report"].update(sha256=report_hash, status="verified_P2_evidence")
    sources.update(status="verified_P2_evidence", report_sha256=report_hash, delivery_finalization=provenance)
    output_bytes = {REPORT: report_bytes, MANIFEST: encoded(manifest), SOURCES: encoded(sources)}
    # Stage all three replacements before touching live report metadata.
    temporary = {}
    for path, value in output_bytes.items():
        staged = ARCHIVE / (path.name + ".staged")
        staged.write_bytes(value)
        temporary[path] = staged
    for path, expected in state["protected"].items():
        require(sha(path) == expected, "Protected input changed before replacement: " + path)
    for path, expected in old_hashes.items():
        require(sha(path) == expected, "A delivery target changed during preflight: " + path)
    for path, staged in temporary.items():
        live_temp = path.with_name(path.name + ".final_delivery.tmp")
        require(not live_temp.exists(), "Unexpected existing delivery temporary: " + str(live_temp))
        shutil.copyfile(staged, live_temp)
        live_temp.replace(path)
    frozen_guard()
    for path, expected in state["protected"].items():
        require(sha(path) == expected, "Protected file changed after replacement: " + path)
    current_manifest, current_sources = read(MANIFEST), read(SOURCES)
    require(current_manifest["comparison_report"]["sha256"] == sha(REPORT) == current_sources["report_sha256"], "Final report hash cycle unresolved")
    for path, value in output_bytes.items():
        require(sha(path) == hashlib.sha256(value).hexdigest(), "Replacement bytes mismatch: " + str(path))
    update = dict(status="PASS", pass_scope="three_output_delivery_metadata_integrity_only", at=datetime.now(timezone.utc).isoformat(),
        script=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)), input_evidence=state["evidence"],
        pre_finalization_artifact_snapshot=artifact_snapshot,
        output_changes=[dict(path=str(path), old_sha256=old_hashes[str(path)], new_sha256=sha(path)) for path in old_paths],
        archive=archive_rows, archive_manifest_sha256=sha(ARCHIVE / "archive_manifest.json"), protected_files=state["protected"],
        protected_files_checked=len(state["protected"]), figure_exports_unchanged=48, previews_unchanged=32, actual_view_evidence_pairs=32,
        markdown_table_rows_unchanged=True, numerical_conclusion=state["conclusion_values"],
        frozen_binding_unchanged=True, frozen_source_66_unchanged=True, assets_25_unchanged=True, p1_unchanged=True,
        metrics_changed=False, csv_changed=False, final_acceptance_written=False, pipeline_or_process_written=False,
        final_independent_gate="not_claimed; root must perform it separately")
    with UPDATE.open("xb") as handle:
        handle.write(encoded(update))
    print(json.dumps(dict(status="PASS", pass_scope=update["pass_scope"], update=str(UPDATE), script_sha256=sha(__file__),
                          final_acceptance="not_written"), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Root-only explicit delivery update after every required P2 audit is PASS")
    mode.add_argument("--check-only", action="store_true", help="Read-only strict readiness check (also the default)")
    args = parser.parse_args()
    try:
        main(apply=args.apply)
    except (GateError, KeyError, TypeError, ValueError, OSError) as error:
        print("FINAL_DELIVERY_REFUSED: " + str(error), file=sys.stderr)
        sys.exit(2)
