"""A factual stage report. Rendering a report does not imply final acceptance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path, errors: list[dict]) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON token: {value}")))
    except (ValueError, OSError) as exc:
        errors.append({"path": str(path), "error": str(exc)})
        return None


def _csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")


def _number(value: Any, percent: bool = False) -> str:
    if value is None:
        return "未定义"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            return "无效数值"
        return f"{100*value:.2f}%" if percent else f"{value:g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _cell(value: Any) -> str:
    return "—" if value is None else _number(value)


def _progress(run: dict) -> tuple[str, Any, Any]:
    """Optimizer steps take precedence; never relabel steps as epochs."""
    if run.get("planned_steps") is not None or run.get("completed_steps") is not None:
        return "optimizer_steps", run.get("completed_steps"), run.get("planned_steps")
    if run.get("planned_epochs") is not None or run.get("completed_epochs") is not None:
        return "epochs_legacy", run.get("completed_epochs"), run.get("planned_epochs")
    return "unknown", None, None


def _run_complete(run: dict) -> bool:
    _, completed, planned = _progress(run)
    return bool(run.get("status") in ("complete", "completed")
                and isinstance(planned, int) and not isinstance(planned, bool) and planned > 0
                and isinstance(completed, int) and not isinstance(completed, bool) and completed == planned)


def _validate_evaluation(data: dict, path: Path, errors: list[dict]) -> bool:
    aggregate = data.get("aggregate")
    if not isinstance(aggregate, dict) or not isinstance(data.get("per_image"), list):
        errors.append({"path": str(path), "error": "Evaluation requires aggregate dict and per_image list"})
        return False
    for key in ("TP", "FP", "FN"):
        value = aggregate.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append({"path": str(path), "error": f"Invalid aggregate {key}"})
            return False
    tp, fp, fn = (aggregate[k] for k in ("TP", "FP", "FN"))
    expected = {"precision": tp/(tp+fp) if tp+fp else 0.0,
                "recall": tp/(tp+fn) if tp+fn else None,
                "f1": 2*tp/(2*tp+fp+fn) if tp+fn else None}
    for key, value in expected.items():
        actual = aggregate.get(key)
        valid = actual is None if value is None else (
            isinstance(actual, (float, int)) and not isinstance(actual, bool)
            and math.isfinite(actual) and math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12)
        )
        if not valid:
            errors.append({"path": str(path), "error": f"{key} inconsistent with pooled TP/FP/FN"})
            return False
    pooled = {key: 0 for key in ("TP", "FP", "FN")}
    for item in data["per_image"]:
        if item.get("evaluated"):
            metrics = item.get("metrics")
            if not isinstance(metrics, dict) or any(not isinstance(metrics.get(k), int) for k in pooled):
                errors.append({"path": str(path), "error": "Evaluated image lacks integer box counts"})
                return False
            for key in pooled:
                pooled[key] += metrics[key]
        elif item.get("metrics") is not None:
            errors.append({"path": str(path), "error": "Unannotated image must not have localization metrics"})
            return False
    if any(pooled[k] != aggregate[k] for k in pooled):
        errors.append({"path": str(path), "error": "Per-image counts do not sum to aggregate counts"})
        return False
    return True


def build_report(root: Path) -> dict:
    """Read stage artifacts and export Markdown + source CSV without training.

    Schema is specified in review/report_contract.md. Missing source files
    yield an explicit incomplete report; malformed metric files are recorded
    as read_or_render_errors and never silently inserted into results tables.
    """
    root = Path(root).absolute()
    if not root.is_dir():
        raise FileNotFoundError(f"Experiment root is not a directory: {root}")
    output_dir = root / "reports"
    output_dir.mkdir(exist_ok=True)
    source_dir = output_dir / "source"
    source_dir.mkdir(exist_ok=True)
    errors: list[dict] = []
    source_files: list[Path] = []
    training_path = root / "results" / "training_summary.json"
    pipeline_path = root / "results" / "pipeline_status.json"
    training = _read(training_path, errors)
    pipeline = _read(pipeline_path, errors)
    for path in (training_path, pipeline_path):
        if path.is_file():
            source_files.append(path)
    runs = training.get("runs", []) if isinstance(training, dict) else []
    if not isinstance(runs, list) or any(not isinstance(run, dict) for run in runs):
        errors.append({"path": str(training_path), "error": "training_summary.runs must be a list of dicts"})
        runs = []
    evaluations: list[tuple[Path, dict]] = []
    evaluation_dir = root / "results" / "evaluation"
    for path in sorted(evaluation_dir.glob("*.json")) if evaluation_dir.is_dir() else []:
        source_files.append(path)
        value = _read(path, errors)
        if isinstance(value, dict) and _validate_evaluation(value, path, errors):
            evaluations.append((path, value))
        elif value is not None and not isinstance(value, dict):
            errors.append({"path": str(path), "error": "Evaluation root must be a dict"})

    run_columns = ["arm", "seed", "stage", "status", "progress_unit", "completed_steps", "planned_steps",
                   "completed_epochs", "planned_epochs", "primary_checkpoint", "best_epoch", "best_sha256",
                   "final_sha256", "final_sha", "strict_reload"]
    training_rows, history_rows = [], []
    for run in runs:
        row = {k: run.get(k) for k in run_columns}
        unit, completed, _ = _progress(run)
        row["progress_unit"] = unit
        row["final_sha256"] = run.get("final_sha256") or run.get("final_sha")
        if run.get("final_sha256") and run.get("final_sha") and run["final_sha256"] != run["final_sha"]:
            errors.append({"path": str(training_path), "error": f"Conflicting final_sha aliases for {run.get('arm')} / {run.get('seed')}"})
        training_rows.append(row)
        history = run.get("training_history", run.get("history", []))
        if not isinstance(history, list) or any(not isinstance(item, dict) for item in history):
            errors.append({"path": str(training_path), "error": f"History must be a list of dicts for {run.get('arm')} / {run.get('seed')}"})
            continue
        if unit == "optimizer_steps" and isinstance(completed, int) and not isinstance(completed, bool):
            if [item.get("step") for item in history] != list(range(1, completed + 1)):
                errors.append({"path": str(training_path), "error": f"Optimizer-step history coverage differs from completed_steps for {run.get('arm')} / {run.get('seed')}"})
        for item in history:
            values = {k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in item.items()}
            history_rows.append({"arm": run.get("arm"), "seed": run.get("seed"), "stage": run.get("stage"),
                                 "progress_unit": unit, "primary_checkpoint": run.get("primary_checkpoint"), **values})
    history_prefix = ["arm", "seed", "stage", "progress_unit", "primary_checkpoint", "step", "epoch"]
    history_columns = history_prefix + sorted({key for row in history_rows for key in row} - set(history_prefix))
    summary_rows, image_rows, prediction_rows = [], [], []
    for path, value in evaluations:
        meta = {k: value.get(k) for k in ("arm", "seed", "stage", "domain", "group", "checkpoint_sha256")}
        meta.update({"evaluation_file": str(path.relative_to(root)),
                     "evaluation_sha256": _sha(path), "score_threshold": value.get("settings", {}).get("score_threshold")})
        summary_rows.append({**meta, **{k: value["aggregate"].get(k) for k in (
            "input_image_count", "evaluated_image_count", "unannotated_image_count", "positive_image_count", "negative_image_count",
            "n_gt", "n_predictions", "TP", "FP", "FN", "precision", "recall", "f1", "false_positives_per_negative_image")}})
        for item in value["per_image"]:
            image_meta = {**meta, **{k: item.get(k) for k in (
                "image_index", "id", "path", "sha256", "bytes", "width", "height", "annotation_kind", "negative_group", "evaluated")}}
            metrics = item.get("metrics") or {}
            image_rows.append({**image_meta, **{k: metrics.get(k) for k in ("TP", "FP", "FN", "precision", "recall", "f1")},
                               "gt_boxes": json.dumps(item.get("boxes"), ensure_ascii=False), "prediction_count": len(item.get("predictions", []))})
            for index, pred in enumerate(item.get("predictions", [])):
                prediction_rows.append({**image_meta, "prediction_index": index, **pred})

    meta_columns = ["arm", "seed", "stage", "domain", "group", "checkpoint_sha256", "evaluation_file", "evaluation_sha256", "score_threshold"]
    summary_columns = meta_columns + ["input_image_count", "evaluated_image_count", "unannotated_image_count", "positive_image_count", "negative_image_count", "n_gt", "n_predictions", "TP", "FP", "FN", "precision", "recall", "f1", "false_positives_per_negative_image"]
    image_columns = meta_columns + ["image_index", "id", "path", "sha256", "bytes", "width", "height", "annotation_kind", "negative_group", "evaluated", "TP", "FP", "FN", "precision", "recall", "f1", "gt_boxes", "prediction_count"]
    prediction_columns = meta_columns + ["image_index", "id", "path", "sha256", "bytes", "width", "height", "annotation_kind", "negative_group", "evaluated", "prediction_index", "x1", "y1", "x2", "y2", "score"]
    for filename, rows, columns in (
        ("training_runs.csv", training_rows, run_columns),
        ("training_history.csv", history_rows, history_columns),
        ("evaluation_summary.csv", summary_rows, summary_columns),
        ("per_image_metrics.csv", image_rows, image_columns),
        ("prediction_boxes.csv", prediction_rows, prediction_columns),
    ):
        _csv(source_dir / filename, rows, columns)

    now = datetime.now(timezone.utc).isoformat()
    pipeline_status = pipeline.get("status", "未提供") if isinstance(pipeline, dict) else "未提供"
    stage = training.get("stage", "未提供") if isinstance(training, dict) else "未提供"
    done = sum(_run_complete(run) for run in runs)
    completed_steps_total = sum(run["completed_steps"] for run in runs if isinstance(run.get("completed_steps"), int) and not isinstance(run["completed_steps"], bool))
    planned_steps_total = sum(run["planned_steps"] for run in runs if isinstance(run.get("planned_steps"), int) and not isinstance(run["planned_steps"], bool))
    lines = ["# 通用视觉与形态迁移：阶段结果", "", f"生成时间（UTC）：{now}", "",
             f"本文件是当前阶段快照。Pipeline 状态：`{pipeline_status}`；阶段：`{stage}`。报告生成不代表最终验收通过。", ""]
    if not runs or not evaluations:
        lines += ["**实验结果尚未完整生成，当前不能判断哪种方案更好。**", ""]
    if errors:
        lines += [f"**发现 {len(errors)} 项读取或一致性错误；相关文件未进入结果表。**", ""]
    lines += ["## 当前覆盖", "", f"读取到 {len(runs)} 次训练记录，其中 {done} 次状态与相应进度同时满足已完成；读取到 {len(evaluations)} 份通过基本一致性检查的评估文件。", "",
              f"按 optimizer step 计的记录合计：已完成 {completed_steps_total}，计划 {planned_steps_total}。一次 step 是一次优化器更新，不能称为一个 epoch。主权重为预先固定的最后第 1500 step（`final_step1500`），不根据历史真实诊断结果选择 checkpoint。", "",
              "| 方案 | 种子 | 阶段 | 状态 | 进度单位 | 已完成 | 计划 | 主权重 |", "|---|---:|---|---|---|---:|---:|---|"]
    for run in runs:
        unit, completed, planned = _progress(run)
        values = [_cell(run.get(k)) for k in ("arm", "seed", "stage", "status")]
        values += [_cell(unit), _cell(completed), _cell(planned), _cell(run.get("primary_checkpoint"))]
        lines.append("| " + " | ".join(values) + " |")
    if not runs:
        lines.append("| 尚无训练记录 | — | — | 未完成 | — | — | — | — |")
    lines += ["", "## 固定阈值定位结果", "", "以下按数据域、方案、种子与固定阈值分别列出；不从诊断图中挑选最优阈值、权重或方案。阈值是模型输出的绝对 sigmoid 置信度，无逐图 min-max。", "",
              "| 方案 / 种子 | 数据域 / 分组 | 阈值 | 计分图数 | GT框 | TP | FP | FN | Precision | Recall | F1 | 负图FP/图 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        label = f"{_cell(row['arm'])} / {_cell(row['seed'])}"
        domain = f"{_cell(row['domain'])} / {_cell(row['group'])}"
        vals = [label, domain, _cell(row["score_threshold"])]
        vals += [_cell(row[k]) for k in ("evaluated_image_count", "n_gt", "TP", "FP", "FN")]
        vals += [_number(row[k], percent=True) for k in ("precision", "recall", "f1")]
        vals += [_cell(row["false_positives_per_negative_image"])]
        lines.append("| " + " | ".join(vals) + " |")
    if not summary_rows:
        lines.append("| 尚无有效评估结果 | — | — | — | — | — | — | — | — | — | — | — |")
    lines += ["", "## 结果的解释范围", "",
              "- 本轮是迁移可行性首轮：继承官方通用视觉编码器并保持冻结，训练小型细节/解码/定位等分支；公共数据只取有出处的小规模便利样本做无标注重建，不能称为大规模跨领域预训练。",
              "- 定位和几何监督来自合成数据；真实极光只用于无标注掩码重建适配，没有真实极光框参与训练。因此 39 图定位属于历史真实图上的零样本迁移诊断，不能声称真实任务已最终完成。",
              "- 该设计没有检验通用预训练权重相对随机初始化的因果收益，也没有微调整个视觉编码器。",
              "- 连续 xyxy 坐标，不使用像素面积 +1；仅 IoU 严格大于 0.5 的框可匹配。先最大化一对一匹配数量，再最大化总 IoU。汇总 TP/FP/FN 后计算 F1。",
              "- 无 GT 的显式负图只衡量误报；其 Recall 和 F1 未定义，CSV 留空、JSON 为 null。没有空间标注的图不作为负图计分。",
              "- 合成图的准确几何标签用于学习形态；它们不等同真实极光空间真值。真实图的预测需要单独核验。",
              "- 如本轮使用原有 39 图 / 45 框，它们属于历史本地诊断，已被查看，不能作为新的盲测或外部泛化证据。",
              "- 原有 40 张强弧负图由 AI 探索性非专家分组，只提供误报诊断，不能替代专家定义的负集。",
              "- 在完整计划、独立数值审计、真实读图及复现验收完成前，不作稳定改善或消除 shortcut 的结论。", "",
              "## 可追溯源文件", "", "五份 CSV 位于 `reports/source/`，其中 training_history 按 optimizer step 保留原始损失记录；每条评估记录保留源 JSON、权重摘要、输入原图尺寸与 SHA。输入缺失或标签缺失不会补造。", ""]
    report_path = output_dir / "阶段结果.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    exports = [report_path, *sorted(source_dir.glob("*.csv"))]
    status = {
        "schema_version": 1, "created_utc": now,
        "status": "stage_snapshot_with_errors" if errors else ("stage_snapshot" if runs and evaluations else "incomplete_no_results"),
        "is_final_acceptance": False, "pipeline_status": pipeline_status,
        "training_run_count": len(runs), "completed_training_run_count": done,
        "completed_optimizer_steps": completed_steps_total, "planned_optimizer_steps": planned_steps_total,
        "evaluation_file_count": len(evaluations), "read_or_render_errors": errors,
        "inputs": [{"path": str(p.relative_to(root)), "sha256": _sha(p), "bytes": p.stat().st_size} for p in source_files],
        "exports": [{"path": str(p.relative_to(root)), "sha256": _sha(p), "bytes": p.stat().st_size} for p in exports],
        "report_code_sha256": _sha(Path(__file__)),
    }
    (output_dir / "report_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return status


def _self_test(root: Path) -> dict:
    """CPU-only report fixtures live in a temporary subdirectory, never results/."""
    import tempfile
    checks = []
    def check(name: str, condition: bool) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)
    (root / "checks").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root / "checks") as directory:
        fixture = Path(directory)
        empty = build_report(fixture)
        check("empty_results_are_incomplete", empty["status"] == "incomplete_no_results" and empty["evaluation_file_count"] == 0)
        result_dir = fixture / "results"
        (result_dir / "evaluation").mkdir(parents=True)
        summary_path = result_dir / "training_summary.json"
        (result_dir / "pipeline_status.json").write_text(json.dumps({"status": "test_fixture"}), encoding="utf-8")
        run = {"arm": "fixture", "seed": 0, "stage": "screen", "status": "complete",
               "planned_steps": 1500, "completed_steps": 1500, "planned_epochs": None, "completed_epochs": None,
               "primary_checkpoint": "final_step1500", "final_sha256": "a"*64, "strict_reload": True,
               "history": [{"step": step, "loss": 1/step} for step in range(1, 1501)]}
        def save_run(value):
            summary_path.write_text(json.dumps({"stage": "screen", "runs": [value]}), encoding="utf-8")
        save_run(run)
        stage = build_report(fixture)
        check("optimizer_steps_complete_with_null_epoch_fields", stage["completed_training_run_count"] == 1 and stage["completed_optimizer_steps"] == 1500 and stage["planned_optimizer_steps"] == 1500)
        with (fixture / "reports/source/training_history.csv").open(encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
        check("all_step_history_exported", len(history) == 1500 and history[0]["step"] == "1" and history[-1]["step"] == "1500" and history[-1]["epoch"] == "")
        text = (fixture / "reports/阶段结果.md").read_text(encoding="utf-8")
        check("checkpoint_label_and_step_unit_preserved", "final_step1500" in text and "optimizer_steps | 1500 | 1500" in text and "已完成轮数" not in text)
        check("scope_states_historical_zero_shot_pilot", "零样本迁移诊断" in text and "保持冻结" in text and not stage["is_final_acceptance"])
        alias = dict(run)
        alias.pop("final_sha256")
        alias["final_sha"] = "b"*64
        alias["training_history"] = alias.pop("history")
        save_run(alias)
        alias_status = build_report(fixture)
        with (fixture / "reports/source/training_runs.csv").open(encoding="utf-8-sig", newline="") as handle:
            alias_row = list(csv.DictReader(handle))[0]
        check("final_sha_and_training_history_aliases_supported", alias_status["completed_training_run_count"] == 1 and alias_row["final_sha256"] == "b"*64 and not alias_status["read_or_render_errors"])
        legacy = {"arm": "legacy_fixture", "seed": 0, "status": "complete", "planned_epochs": 3, "completed_epochs": 3}
        save_run(legacy)
        legacy_status = build_report(fixture)
        check("legacy_epochs_remain_compatible", legacy_status["completed_training_run_count"] == 1 and legacy_status["completed_optimizer_steps"] == 0)
        mixed = {**legacy, "planned_steps": 1500, "completed_steps": 2, "history": [{"step": 1}, {"step": 2}]}
        save_run(mixed)
        mixed_status = build_report(fixture)
        check("steps_take_precedence_over_completed_legacy_epochs", mixed_status["completed_training_run_count"] == 0 and mixed_status["completed_optimizer_steps"] == 2)
        broken = dict(run, history=[{"step": 1}])
        save_run(broken)
        broken_status = build_report(fixture)
        check("missing_step_history_is_logged", any("history coverage" in item["error"] for item in broken_status["read_or_render_errors"]))
        save_run(run)
        metrics = {"TP": 0, "FP": 1, "FN": 0, "precision": 0., "recall": None, "f1": None}
        evaluation = {"arm": "fixture", "seed": 0, "domain": "synthetic", "group": "negative",
                      "settings": {"score_threshold": .3},
                      "aggregate": {**metrics, "input_image_count": 1, "evaluated_image_count": 1, "n_gt": 0,
                                    "n_predictions": 1, "negative_image_count": 1, "false_positives_per_negative_image": 1.},
                      "per_image": [{"evaluated": True, "metrics": metrics, "boxes": [],
                                     "predictions": [{"x1": 0., "y1": 0., "x2": 1., "y2": 1., "score": .8}],
                                     "annotation_kind": "explicit_negative_group"}]}
        evaluation_path = result_dir / "evaluation/fixture.json"
        evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
        negative = build_report(fixture)
        check("negative_only_result_keeps_nulls", negative["evaluation_file_count"] == 1 and not negative["read_or_render_errors"])
        evaluation["aggregate"]["f1"] = 1.
        evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
        rejected = build_report(fixture)
        check("inconsistent_f1_excluded_and_logged", rejected["evaluation_file_count"] == 0 and len(rejected["read_or_render_errors"]) == 1)
        evaluation_path.write_text('{"aggregate": NaN}', encoding="utf-8")
        rejected = build_report(fixture)
        check("nonfinite_json_excluded_and_logged", rejected["evaluation_file_count"] == 0 and len(rejected["read_or_render_errors"]) == 1)
    result = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "code_sha256": _sha(Path(__file__))}
    (root / "checks/report_test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = _self_test(args.root)
        print(json.dumps({"status": result["status"], "check_count": len(result["checks"]), "code_sha256": result["code_sha256"]}, ensure_ascii=False))
    else:
        result = build_report(args.root)
        print(json.dumps({k: result[k] for k in ("status", "training_run_count", "completed_training_run_count", "evaluation_file_count", "read_or_render_errors")}, ensure_ascii=False))
