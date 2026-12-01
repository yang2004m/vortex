"""CPU-only post-audit artifacts. Never trains, predicts, or certifies visual viewing.

Run from the parent experiment root: python -B code/build_delivery.py CAM
This refuses incomplete runs and refuses to overwrite a previous delivery folder.
"""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import html
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("CAM", "BCAM", "TSCAM", "CATR")
EXITS = ("worker_exit", "worker_process_exit", "audit_exit", "supervisor_exit", "train_wrapper_exit")


def now():
    return datetime.now().astimezone().isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def ready(run):
    """Read durable records first; never inspect live weights or atomic run status."""
    exits = {}
    for name in EXITS:
        path = run / "review" / (name + ".json")
        if not path.exists():
            raise RuntimeError("Delivery blocked: durable " + name + " is not present")
        exits[name] = load(path)
        if exits[name]["exit_code"] != 0:
            raise RuntimeError("Delivery blocked: nonzero " + name)
    audit = load(run / "review/integrity_audit.json")
    if audit["status"] != "PASS":
        raise RuntimeError("Delivery blocked: numerical audit is not PASS")
    return exits, audit


def components8(mask):
    """Independent row-run union-find, not the training OpenCV CC implementation."""
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    assert mask.ndim == 2
    parents, stats, previous = [], [], []

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for y, line in enumerate(mask):
        boundaries = np.flatnonzero(np.diff(np.r_[False, line, False].astype(np.int8)))
        current = []
        for left, right in zip(boundaries[::2], boundaries[1::2]):
            index = len(parents)
            parents.append(index)
            stats.append((int(left), y, int(right), y + 1, int(right - left)))
            current.append((int(left), int(right), index))
            # Runs [left,right) connect across rows even with a diagonal contact.
            for pleft, pright, pindex in previous:
                if pleft > right:
                    break
                if pright >= left:
                    parents[find(pindex)] = find(index)
        previous = current
    merged = {}
    for index, (left, top, right, bottom, area) in enumerate(stats):
        root = find(index)
        if root not in merged:
            merged[root] = [left, top, right, bottom, area]
        else:
            target = merged[root]
            target[:] = [min(target[0], left), min(target[1], top),
                         max(target[2], right), max(target[3], bottom), target[4] + area]
    return sorted(tuple(value) for value in merged.values())


def coordinate_check(array, width, height, record):
    """OpenCV resize semantics retained; normalization/mask/CC independently checked."""
    import cv2
    import numpy as np
    assert record["threshold"] == .2 and record["min_area"] == 1
    raw = np.asarray(array)
    assert raw.ndim == 2 and np.isfinite(raw).all()
    if raw.dtype == np.uint8:
        assert set(np.unique(raw)) <= {0, 1}
        normalized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        resized = cv2.resize(raw.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        low, high = float(resized.min()), float(resized.max())
        normalized = (resized - low) / (high - low) if high > low else np.zeros_like(resized)
    expected = components8(normalized > .2)
    saved = sorted(tuple(b["xyxy"]) + (b["area_pixels"],) for b in record["boxes_xyxy"])
    assert expected == saved, "Saved coordinates differ from independent component reconstruction"
    return len(saved)


def curve_artifacts(run, out, summary):
    import numpy as np
    data = rows(run / "results/learning_curve.csv")
    assert len(data) == 100
    values = {name: np.array([float(item[name]) for item in data]) for name in data[0]}
    assert np.array_equal(values["epoch"], np.arange(1, 101))
    assert all(np.isfinite(value).all() for value in values.values())
    for name in ("train_augmented_accuracy", "validation_accuracy"):
        assert ((values[name] >= 0) & (values[name] <= 1)).all()
    best = int(summary["best_epoch"])
    assert best == int(np.argmax(values["validation_accuracy"]) + 1)
    assert abs(values["validation_accuracy"][-1] - summary["final_validation"]["accuracy_existing_image_labels"]) < 1e-12
    profile = {name: {"n": len(value), "missing": 0, "min": float(value.min()),
               "max": float(value.max()), "mean": float(value.mean()), "median": float(np.median(value)),
               "q25": float(np.quantile(value, .25)), "q75": float(np.quantile(value, .75)),
               "first": float(value[0]), "final": float(value[-1])} for name, value in values.items()}
    write(out / "curve_profile.json", {"source_sha256": sha(run / "results/learning_curve.csv"),
          "epochs_unique_and_complete": True, "seed_replicates": 1, "columns": profile})
    write(out / "figure_contract.json", {
        "question": "How do classification loss and fitting accuracy evolve over all100 epochs?",
        "panels": ["primary class-weighted CE", "classification accuracy"],
        "chart": "unsmoothed epoch trajectories; no duplicated alternative chart",
        "reason": "Epoch is ordered; lines retain every recorded observation",
        "backend": "matplotlib CPU Agg", "size_inches": [7.2, 3.3],
        "exports": ["PNG300dpi", "editable SVG", "grayscale PNG300dpi"],
        "statistics": "one seed; no error bars, significance or seed variance claims",
        "accuracy_axis": [0, 100], "CE_axis": "zero-based; complete range",
        "training_eval_difference": "training has random augmentation; validation does not",
        "validation_origin": "fixed edits of training parents; not independent observations",
        "auxiliary_objective": "separate figure when applicable; not mislabeled as CE",
        "visual_acceptance": "pending actual viewing"})
    import matplotlib
    matplotlib.use("Agg")
    skill_scripts = Path.home() / ".codex/skills/math-modeling/tools/figure/scripts"
    sys.path.insert(0, str(skill_scripts))
    from setup_style import setup_style
    from visual_qa import audit_layout
    import matplotlib.pyplot as plt
    from PIL import Image
    setup_style(journal="general", lang="en", use_sciplots=False)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "svg.fonttype": "none", "pdf.fonttype": 42})

    def export(fig, basename):
        issues = audit_layout(fig)
        fig.savefig(out / (basename + ".svg"), dpi=300)
        png = out / (basename + ".png")
        fig.savefig(png, dpi=300)
        with Image.open(png) as image:
            image.convert("L").save(out / (basename + "_grayscale.png"), dpi=(300, 300))
        plt.close(fig)
        return issues

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
    x = values["epoch"]
    for ax, fields, title, ylabel in [
        (axes[0], ("train_legacy_weighted_CE", "validation_CE"), "a  Primary classification loss", "Class-weighted CE"),
        (axes[1], ("train_augmented_accuracy", "validation_accuracy"), "b  Classification accuracy", "Accuracy (%)")]:
        for field, label, color, style in zip(fields, ("Training (augmented)", "Validation"), ("#0072B2", "#D55E00"), ("-", "--")):
            ax.plot(x, values[field] * (100 if ax is axes[1] else 1), label=label, color=color, ls=style, lw=1.2)
        ax.set(xlabel="Epoch", ylabel=ylabel, title=title, xlim=(1, 100))
        ax.set_ylim(0, 100 if ax is axes[1] else max(values[f].max() for f in fields) * 1.08)
        ax.grid(alpha=.18)
        ax.legend(loc="lower right" if ax is axes[1] else "upper right", frameon=False)
    axes[1].axvline(best, color="0.45", ls=":", lw=.8, label="Selected checkpoint")
    qa = {"learning_curves": export(fig, "learning_curves")}
    objectives = [field for field in values if field.endswith("_objective")]
    for field in objectives:
        fig, ax = plt.subplots(figsize=(3.5, 2.625), constrained_layout=True)
        ax.plot(x, values[field], color="#0072B2", lw=1.2)
        ax.set(xlabel="Epoch", ylabel="Training objective", title=run.name + " combined loss", xlim=(1, 100))
        ax.grid(alpha=.18)
        qa[field] = export(fig, field)
    write(out / "figure_layout_check.json", {"programmatic": qa, "actual_visual_review": "pending"})
    shutil.copyfile(run / "results/learning_curve.csv", out / "learning_curve.csv")
    return data, objectives


def map_artifacts(run, out, lock):
    import numpy as np
    fields = ("checkpoint", "epoch", "source_id", "map", "box_index", "empty_output", "x1", "y1", "x2", "y2", "area_pixels", "width", "height", "source_SHA", "checkpoint_SHA", "raw_map_SHA")
    coordinates, inventory, checks, cards = [], {}, [], []
    panels = out / "panels"
    panels.mkdir()
    preselection = ROOT.parent / "PPCAM原方案复现_20261027/review/pilot_visual_cases.json"
    selected = load(preselection)
    pending = []
    for tag in ("final", "best"):
        predictions = load(run / ("results/maps_" + tag + "/predictions.json"))
        assert len(predictions) == 39 and len({r["source_id"] for r in predictions}) == 39
        inventory[tag] = {"images": 39, "maps": {}}
        for case in predictions:
            source = Path(case["image_path"])
            assert sha(source) == case["image_sha256"]
            assert case["checkpoint_sha256"] == lock["checkpoints"][tag]["sha256"]
            raw_file = run / ("results/maps_" + tag) / (case["source_id"] + ".npz")
            raw_sha = sha(raw_file)
            counts = {}
            with np.load(raw_file, allow_pickle=False) as arrays:
                assert set(arrays.files) == set(case["maps"])
                for name, record in case["maps"].items():
                    count = coordinate_check(arrays[name], case["width"], case["height"], record)
                    counts[name] = count
                    item = inventory[tag]["maps"].setdefault(name, {"images": 0, "empty_outputs": 0, "boxes": 0})
                    item["images"] += 1
                    item["empty_outputs"] += count == 0
                    item["boxes"] += count
                    for number, box in enumerate(record["boxes_xyxy"] or [None], 1):
                        xyxy = box["xyxy"] if box else ["", "", "", ""]
                        coordinates.append((tag, 100 if tag == "final" else lock["best_epoch"], case["source_id"], name,
                            number if box else "", box is None, *xyxy, box["area_pixels"] if box else "", case["width"],
                            case["height"], case["image_sha256"], case["checkpoint_sha256"], raw_sha))
            panel_source = run / case["panel"]
            panel_target = panels / (tag + "_" + case["source_id"] + ".jpg")
            shutil.copyfile(panel_source, panel_target)
            assert sha(panel_source) == sha(panel_target)
            checks.append({"checkpoint": tag, "source_id": case["source_id"], "source_sha256": case["image_sha256"],
                          "raw_maps_sha256": raw_sha, "panel_sha256": sha(panel_source), "boxes_by_map": counts})
            caption = html.escape(json.dumps({"maps": counts, "logits": case["logits"]}, ensure_ascii=False))
            cards.append(f'<article data-tag="{tag}"><h2>{tag} · {case["source_id"]}</h2><img loading="lazy" src="panels/{panel_target.name}" alt="original and {run.name} maps"><pre>{caption}</pre><details><summary>原图连续xyxy</summary><pre>{html.escape(json.dumps(case["maps"],ensure_ascii=False,indent=2))}</pre></details></article>')
            if tag == "final" and case["source_id"] in {c["source_id"] for c in selected["cases"]}:
                original = next(c for c in selected["cases"] if c["source_id"] == case["source_id"])
                assert original["image_sha256"] == case["image_sha256"]
                pending.append({"source_id": case["source_id"], "panel_path": str(panel_source),
                      "panel_sha256": sha(panel_source), "source_sha256": case["image_sha256"],
                      "checkpoint_sha256": case["checkpoint_sha256"], "panels": ["original"] + list(case["maps"]),
                      "saved_box_counts_for_technical_crosscheck": counts, "actual_observation": None})
    assert len(pending) == 4
    with (out / "coordinates.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(coordinates)
    write(out / "map_coordinate_check.json", {"status": "PASS", "scope": "same-author local CPU integrity check",
          "method": "OpenCV resize semantics; NumPy threshold and independent row-run union-find8 components",
          "image_checkpoint_groups": len(checks), "coordinate_rows_including_empty": len(coordinates), "records": checks,
          "semantic_correctness": "not evaluated", "new_model_forwards": 0, "optimizer_updates": 0})
    write(out / "output_inventory.json", inventory)
    write(out / "visual_checklist_pending.json", {"status": "PENDING_ACTUAL_VIEWING", "preselection_SHA": sha(preselection),
          "checkpoint": "final100", "cases": pending, "images_actually_viewed": 0,
          "cannot_be_used_as_visual_acceptance": True})
    body = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>' + run.name + '定位图册</title><style>body{font:16px system-ui;margin:24px;max-width:1600px}article{border:1px solid #ccc;padding:12px;margin:18px 0}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}select{font-size:18px}</style><h1>' + run.name + ' 定位图册</h1><p>每个权重39张历史图片。默认固定最终100轮。原图在左，模型图在右；绿色框对应coordinates.csv。框与空输出均保留，语义是否正确等待人工核查。</p><label>权重 <select id="tag"><option value="final">最终100轮</option><option value="best">验证分类选择权重</option></select></label>' + ''.join(cards) + '<script>function show(){document.querySelectorAll("article").forEach(a=>a.hidden=a.dataset.tag!==document.querySelector("#tag").value)}document.querySelector("#tag").onchange=show;show()</script></html>'
    (out / "gallery.html").write_text(body, encoding="utf-8")
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    run = ROOT / args.method
    exits, audit = ready(run)
    out = run / "review/delivery"
    if out.exists():
        raise RuntimeError("Existing delivery preserved; inspect it instead of overwriting/rebuilding")
    frozen = load(run / "review/freeze.json")
    for item in frozen["files"]:
        path = Path(item["path"])
        assert sha(path if path.is_absolute() else run / path) == item["sha256"]
    summary = load(run / "results/summary.json")
    assert summary["epochs"] == 100 and summary["attempts"] == 68400
    assert summary["actual_optimizer_updates"] + summary["AMP_skips"] == 68400
    lock = load(run / "review/checkpoint_lock.json")
    protocol = load(run / "protocol.json")
    assert summary["automatic_localization_F1"] is False and summary["independent_validation"] is False
    assert shutil.disk_usage(ROOT).free >= 20 * 2**30
    out.mkdir()
    data, objectives = curve_artifacts(run, out, summary)
    inventory = map_artifacts(run, out, lock)
    final, fitting = summary["final_validation"], summary["final_unaugmented_training"]
    best = data[summary["best_epoch"] - 1]
    settings = {"method": summary["method"], "protocol": protocol, "durable_exits": exits,
                "audit_SHA": sha(run / "review/integrity_audit.json"), "summary": summary,
                "delivery_additional_updates": 0, "delivery_additional_model_predictions": 0}
    write(out / "reproduction_record.json", settings)
    report = f'''# {args.method}复现实验详细交付报告

## 当前结果

训练、导出及本地数值完整性核验已完成。实际技术读图和曲线读图仍须另记验收记录；本报告整理程序不能代替实际查看。

| 项目 | 本轮实际值 |
|---|---:|
| 训练／验证图片 | 5475／603 |
| 完成轮次 | 100 |
| 批次开始／完成 | {audit['batch_starts']}／{audit['batch_completions']} |
| 实际优化更新 | {summary['actual_optimizer_updates']} |
| AMP跳步（消费原批次，不重放） | {summary['AMP_skips']} |
| 最终验证正确图数／分类正确率 | {final['correct_image_labels']}／603；{final['accuracy_existing_image_labels']:.4%} |
| 最终验证CE（逐批类权重口径） | {final['legacy_batch_weighted_CE']:.8f} |
| 最终验证CE（全图类权重口径） | {final['global_class_weighted_CE']:.8f} |
| 验证分类选取轮次 | {summary['best_epoch']}（同分取较早） |
| 选择权重验证分类正确率 | {summary['best_validation_accuracy']:.4%} |
| 选择权重验证CE（逐批口径） | {float(best['validation_CE']):.8f} |
| 最终无随机增强训练正确图数／分类正确率 | {fitting['correct_image_labels']}／5475；{fitting['accuracy_existing_image_labels']:.4%} |
| 603组修改前后预测一致比例 | {summary['original_edited_prediction_agreement']:.4%} |

以上以现有图像级标签计算分类结果。最终权重与验证选择权重分别报告；训练曲线保留全部100轮，没有平滑或隐藏中间回落。训练CE含随机增强，验证CE不含随机增强；辅助训练目标{', '.join(objectives) or '无'}另列，不与分类CE混为一项。

## 配置、来源与解释边界

- 方法来源：{protocol.get('model_source', '')}
- 本轮固定seed26新随机初始化，无ImageNet预训练，100轮、batch8、AdamW1e-4、WD.05、cosine。
- 训练5475、验证603及68400批次身份顺序沿用已锁定清单，不重抽、不改标签。验证图是训练父图的固定亮度／对比度修改，来源关系保留；本轮衡量当前数据拟合，不能当作独立新观测泛化证据。
- 与旧脚本或原论文设置的差异：{protocol.get('changed_from_historical_training', '')}
- 与PPCAM差异：{protocol.get('native_input_difference_from_PPCAM', '')}
- 不预设方法排名，不称已精确重现原论文Table I数值，不把输入、骨干、优化等多项差异解释为单一模块因果收益。

## 定位产物和核查

最终与选择权重各39张历史定位图片，保留原始有符号热图或方法原生二值图、原始分类logits、预测框和空输出。`output_inventory.json`仅统计产物数量，不能解释为定位准确性。

`coordinates.csv`使用原图连续xyxy，右下端点不含，空输出也占一行。程序已用独立行游程并查集核对阈值后的8连通区域及面积；resize保留OpenCV插值口径。该技术核对没有参考人工框、不判断框是否为涡旋极光。

仅作同作者本地完整性核验，不称独立P2或准确性验收。按用户要求未计算定位F1、定位TP／FP／FN或旧框命中率。语义正确性继续由用户人工核查。

## 如何使用

1. 用浏览器打开本目录`gallery.html`，默认最终100轮；可切换验证分类选择权重。每张图片展开原图坐标，所有框与空结果均可查看。
2. 用表格软件打开`learning_curve.csv`、`coordinates.csv`；曲线PNG用于查看，SVG保留可编辑文字。
3. 机器可核对记录见`reproduction_record.json`、`map_coordinate_check.json`和上级`integrity_audit.json`。完整checkpoint与原始logits仍在方法目录`results`中。
4. `visual_checklist_pending.json`只列预选4图及面板SHA，必须通过实际图像工具查看后另写真实观察；不能自动把该清单改名为已验收。
5. 本整理程序`code/build_delivery.py 方法名`只应在该组5个持久退出均0且audit PASS后运行一次。既有产物不会覆盖；失败产物和错误须保留。

本次整理新增优化0、模型前向0，未读取GPU运行中的checkpoint；预检合成优化、跳步与恢复重放见原`gpu_preflight.json`，与正式更新分列。最终技术完成收据须在实际图片及曲线验收后另行保存。
'''
    (out / "详细交付报告.md").write_text(report, encoding="utf-8")
    source_files = [run / "protocol.json", run / "review/freeze.json", run / "review/integrity_audit.json",
                    run / "review/gpu_preflight.json", run / "results/summary.json", run / "results/learning_curve.csv",
                    run / "review/checkpoint_lock.json", Path(__file__)]
    source_files += [run / ("results/maps_" + tag + "/predictions.json") for tag in ("final", "best")]
    write(out / "reproduction_manifest.json", {
        "created_at": now(), "method": args.method, "status": "ARTIFACTS_BUILT_ACTUAL_VISUAL_ACCEPTANCE_PENDING",
        "sources": [{"path": str(p), "sha256": sha(p)} for p in source_files],
        "outputs": [{"path": p.relative_to(run).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
                    for p in sorted(out.rglob("*")) if p.is_file()],
        "new_optimizer_updates": 0, "new_model_forwards": 0, "semantic_correctness": "manual_pending"})
    own = sum(p.stat().st_size for p in run.rglob("*") if p.is_file())
    group = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    assert own < 4 * 2**30 and group < 16 * 2**30 and shutil.disk_usage(ROOT).free >= 20 * 2**30
    print(json.dumps({"status": "ARTIFACTS_BUILT_ACTUAL_VISUAL_ACCEPTANCE_PENDING", "method": args.method,
                      "delivery_path": str(out), "inventory": inventory, "method_bytes": own,
                      "group_bytes": group, "no_completion_receipt_created": True}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
