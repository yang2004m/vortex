"""Model-loading worker for the authorized three-image smoke run."""

from __future__ import print_function

import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from runtime_bootstrap import bootstrap_windows_conda_dlls

DLL_BOOTSTRAP = bootstrap_windows_conda_dlls()

import cv2
import numpy as np
import PIL
from PIL import Image
import torch

from extract_four_maps import (
    extract_four_maps_single_forward,
    tensor_to_numpy_2d,
)
from integrity import (
    IntegrityError,
    ensure_within,
    git_state,
    safe_output_path,
    validate_git_state,
    write_json,
)
from localization_protocol import (
    connected_component_boxes,
    deterministic_match,
    metrics_from_matches,
    minmax_normalize,
    parse_box_file,
    select_gt_records,
)


MAP_ORDER = (
    "M0_SAF_only",
    "M1_SA_x_SAF",
    "M2_PSA_only",
    "M3_PSA_x_SAF",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def select_device(requested):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda:0")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def preprocess_image(path):
    with Image.open(str(path)) as source:
        source.load()
        original_size = tuple(source.size)
        if original_size != (440, 440):
            raise RuntimeError(
                "GT coordinates are defined on 440x440; got {} for {}".format(
                    original_size, path
                )
            )
        grayscale = source.convert("L")
        resized = grayscale.resize((440, 440), resample=Image.BILINEAR)
        pixels_u8 = np.asarray(resized, dtype=np.uint8)
    pixels = pixels_u8.astype(np.float32) / 255.0
    normalized = (pixels - 0.5) / 0.5
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).contiguous()
    return tensor, pixels_u8, original_size


def load_model(project_root, checkpoint_path, device):
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from VIT.models.Deit import deit_p2_base_patch16_224

    model = deit_p2_base_patch16_224(pretrained=False, num_classes=2)
    payload = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(payload, dict) or "model" not in payload:
        raise RuntimeError("Checkpoint must be a dict containing the exact 'model' state")
    state_dict = payload["model"]
    if not isinstance(state_dict, dict):
        raise RuntimeError("checkpoint['model'] is not a state_dict")

    # No key rewriting, prefix stripping, partial merge, or strict=False fallback.
    incompatible = model.load_state_dict(state_dict, strict=True)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            "strict=True returned incompatibilities: missing={}, unexpected={}".format(
                missing_keys, unexpected_keys
            )
        )
    model.to(device)
    model.eval()
    if model.training:
        raise RuntimeError("model.eval() did not take effect")

    classes = payload.get("classes")
    if classes is None:
        raise RuntimeError("Checkpoint does not record dataset classes")
    classes = [str(value) for value in classes]
    if len(classes) != model.num_classes:
        raise RuntimeError("Checkpoint class list does not match model.num_classes")
    checkpoint_report = {
        "load_strict": True,
        "state_dict_key_count": len(state_dict),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "checkpoint_epoch_zero_based": payload.get("epoch"),
        "checkpoint_best_acc": payload.get("best_acc"),
        "checkpoint_cfg": payload.get("cfg"),
        "checkpoint_classes": classes,
        "checkpoint_class_weight": payload.get("class_weight"),
        "model_factory": "VIT.models.Deit.deit_p2_base_patch16_224",
        "model_type": type(model).__name__,
        "model_geometry": {
            "image_size": 440,
            "patch_size": 22,
            "input_channels": 1,
            "embed_dim": int(model.embed_dim),
            "depth": len(model.blocks),
            "heads": int(model.blocks[0].attn.num_heads),
            "classes": int(model.num_classes),
        },
    }
    return model, classes, checkpoint_report


def class_mapping_from_checkpoint(classes, adjusted_data_root):
    train_root = adjusted_data_root / "train"
    directory_classes = sorted(
        [item.name for item in train_root.iterdir() if item.is_dir()]
    )
    if directory_classes != classes:
        raise RuntimeError(
            "Checkpoint classes {} do not match ImageFolder ordering {}".format(
                classes, directory_classes
            )
        )
    class_to_idx = {name: index for index, name in enumerate(classes)}
    id_to_name = {str(index): name for index, name in enumerate(classes)}
    # This semantic label follows the audited project convention; numeric folder
    # names and checkpoint ordering remain the authoritative machine mapping.
    semantic_by_folder = {
        "0": "non_vortex",
        "1": "vortex",
    }
    return {
        "source": "checkpoint['classes'] cross-checked against data/Aurora-tscam调整后/train",
        "imagefolder_classes": classes,
        "class_to_idx": class_to_idx,
        "id_to_name": id_to_name,
        "semantic_by_folder": {
            name: semantic_by_folder.get(name, "unverified") for name in classes
        },
        "semantic_note": "Numeric folder mapping is authoritative; semantic names follow the audited 0=negative, 1=positive convention.",
    }


def save_npy(output_dir, relative_path, array):
    target = safe_output_path(output_dir, relative_path)
    np.save(str(target), np.asarray(array))


def save_png(output_dir, relative_path, array_u8):
    target = safe_output_path(output_dir, relative_path)
    image = Image.fromarray(np.asarray(array_u8, dtype=np.uint8))
    image.save(str(target), format="PNG")


def draw_overlay(grayscale_u8, normalized_map, predictions, gt_boxes):
    base = cv2.cvtColor(grayscale_u8, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(
        np.clip(np.rint(normalized_map * 255.0), 0, 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    overlay = cv2.addWeighted(base, 0.55, heat, 0.45, 0.0)
    for gt_index, box in enumerate(gt_boxes):
        x1, y1, x2, y2 = [int(round(value)) for value in box]
        cv2.rectangle(overlay, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (255, 0, 0), 2)
        cv2.putText(
            overlay,
            "GT{}".format(gt_index),
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )
    for prediction in predictions:
        x1, y1, x2, y2 = [int(round(value)) for value in prediction["box"]]
        cv2.rectangle(overlay, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 255, 0), 2)
        cv2.putText(
            overlay,
            "P{}".format(prediction["component_id"]),
            (x1, min(436, y1 + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return overlay


def write_csv(path, fieldnames, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_metrics(rows):
    aggregate = []
    for map_name in MAP_ORDER:
        selected = [row for row in rows if row["map"] == map_name]
        tp = sum(int(row["tp"]) for row in selected)
        fp = sum(int(row["fp"]) for row in selected)
        fn = sum(int(row["fn"]) for row in selected)
        metrics = metrics_from_matches(tp + fp, tp + fn, [None] * tp)
        aggregate.append(
            {
                "map": map_name,
                "image_count": len(selected),
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )
    return aggregate


def markdown_report(run_context, per_image_rows, aggregate_rows):
    lines = [
        "# PILOT-39-SMOKE 结果",
        "",
        "本次仅处理固定的 3 张遗留定位图；训练次数为 0，不能与论文 Table I 或 Table II 直接比较。",
        "",
        "- checkpoint strict=True：通过",
        "- backbone forward：每张图恰好 1 次，共 3 次",
        "- threshold：归一化后固定绝对阈值 0.2（像素值 `>=0.2`）",
        "- connected components：8 邻域，保留全部面积至少 1 像素的分量",
        "- matching：IoU 严格 `>0.5`；最大匹配数→最大总 IoU→确定性 tie-break",
        "- raw attention：未保存完整 401×401 矩阵，仅保存摘要与聚合图",
        "- device：{}".format(run_context["device"]),
        "",
        "## 三图分类输出",
        "",
        "| 图片 | logits | pred_cls | 类别目录 | 语义 |",
        "|---|---:|---:|---|---|",
    ]
    for item in run_context["images"]:
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                item["filename"],
                ", ".join("{:.6f}".format(value) for value in item["logits"]),
                item["pred_cls"],
                item["pred_class_name"],
                item["pred_semantic"],
            )
        )
    lines.extend(
        [
            "",
            "非涡旋预测不会切换到 GT 类别，也不会判定程序失败；对应图片仍完整执行四种 map。",
            "",
            "## 三图合并诊断指标",
            "",
            "| map | TP | FP | FN | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate_rows:
        lines.append(
            "| {map} | {tp} | {fp} | {fn} | {precision:.6f} | {recall:.6f} | {f1:.6f} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 边界说明",
            "",
            "这些数字只用于验证四图调用链、后处理和多框匹配是否可执行。它们不是论文协议复现结果，也不授权运行其余 36 张图。",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    args = parse_args()
    pilot_root = CODE_DIR.parent
    project_root = pilot_root.parents[2]
    output_root = (pilot_root / "outputs" / "smoke").resolve()
    output_dir = ensure_within(Path(args.output_dir), output_root)
    if not output_dir.is_dir():
        raise IntegrityError("Launcher-created output directory is missing")
    full_dir = (pilot_root / "outputs" / "full").resolve()
    if next(full_dir.iterdir(), None) is not None:
        raise IntegrityError("outputs/full must remain empty during PILOT-39-SMOKE")

    input_filenames = [
        "N20031228G060010.jpg",
        "N20080111G052920.jpg",
        "N20060303G040750.jpg",
    ]
    expected_gt_counts = [1, 2, 3]
    loc_root = project_root / "data" / "Aurora" / "loc_test"
    box_path = project_root / "data" / "Aurora" / "box.txt"
    checkpoint_path = project_root / "VIT" / "result" / "p2_440_22" / "model_best.pth"
    adjusted_data_root = project_root / "data" / "Aurora-tscam调整后"

    gt_records_all = parse_box_file(box_path)
    selected_gt = select_gt_records(gt_records_all, input_filenames)
    if [len(item["boxes"]) for item in selected_gt] != expected_gt_counts:
        raise RuntimeError("Selected GT counts no longer equal [1,2,3]")

    device = select_device(args.device)
    model, classes, checkpoint_report = load_model(
        project_root, checkpoint_path, device
    )
    class_mapping = class_mapping_from_checkpoint(classes, adjusted_data_root)
    write_json(safe_output_path(output_dir, "checkpoint_load_report.json"), checkpoint_report)
    write_json(safe_output_path(output_dir, "class_mapping.json"), class_mapping)
    write_json(
        safe_output_path(output_dir, "environment.json"),
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "opencv": cv2.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "dll_bootstrap": DLL_BOOTSTRAP,
        },
    )

    per_image_rows = []
    image_contexts = []
    forward_count = 0
    start_time = time.time()

    for image_index, (filename, gt_record) in enumerate(zip(input_filenames, selected_gt)):
        state_before_image = git_state(project_root)
        validate_git_state(state_before_image)
        image_path = loc_root / filename
        tensor, grayscale_u8, original_size = preprocess_image(image_path)
        tensor = tensor.to(device)

        extracted = extract_four_maps_single_forward(model, tensor)
        forward_count += 1
        logits = [float(value) for value in extracted["logits"][0].tolist()]
        pred_cls = int(extracted["pred_cls"][0].item())
        pred_class_name = classes[pred_cls]
        pred_semantic = class_mapping["semantic_by_folder"].get(
            pred_class_name, "unverified"
        )

        image_stem = "{:02d}_{}".format(image_index + 1, Path(filename).stem)
        save_png(output_dir, "{}/input_resized.png".format(image_stem), grayscale_u8)
        save_npy(
            output_dir,
            "{}/saf_all.npy".format(image_stem),
            extracted["saf_all"].numpy(),
        )
        save_npy(
            output_dir,
            "{}/saf_selected.npy".format(image_stem),
            extracted["saf_selected"].numpy(),
        )
        save_npy(
            output_dir,
            "{}/spatial_attention_aggregated.npy".format(image_stem),
            extracted["spatial_attention"].numpy(),
        )
        save_npy(
            output_dir,
            "{}/psa_aggregated.npy".format(image_stem),
            extracted["psa"].numpy(),
        )
        write_json(
            safe_output_path(output_dir, "{}/attention_summaries.json".format(image_stem)),
            {
                "raw_spatial_attention": extracted[
                    "raw_spatial_attention_summaries"
                ],
                "psa": extracted["psa_summaries"],
                "raw_full_matrices_saved": False,
            },
        )

        map_results = {}
        for map_name in MAP_ORDER:
            map_20 = tensor_to_numpy_2d(extracted["maps_20"][map_name])
            map_440_raw = tensor_to_numpy_2d(extracted["maps_440"][map_name])
            map_440, normalization = minmax_normalize(map_440_raw)
            binary, predictions, _labels = connected_component_boxes(
                map_440, threshold=0.2
            )
            matches = deterministic_match(predictions, gt_record["boxes"], 0.5)
            metrics = metrics_from_matches(
                len(predictions), len(gt_record["boxes"]), matches
            )

            prefix = "{}/{}".format(image_stem, map_name)
            save_npy(output_dir, prefix + "_20.npy", map_20)
            save_npy(output_dir, prefix + "_440_normalized.npy", map_440)
            save_png(
                output_dir,
                prefix + "_heatmap.png",
                np.clip(np.rint(map_440 * 255.0), 0, 255).astype(np.uint8),
            )
            save_png(output_dir, prefix + "_mask.png", binary * 255)
            overlay = draw_overlay(
                grayscale_u8, map_440, predictions, gt_record["boxes"]
            )
            overlay_target = safe_output_path(output_dir, prefix + "_overlay.png")
            if not cv2.imwrite(str(overlay_target), overlay):
                raise RuntimeError("Failed to write {}".format(overlay_target))
            prediction_payload = {
                "map": map_name,
                "normalization": normalization,
                "threshold_type": "absolute_after_per_map_minmax",
                "threshold": 0.2,
                "threshold_comparison": ">=",
                "connectivity": 8,
                "minimum_component_area_pixels": 1,
                "box_coordinate_convention": "[x1,y1,x2_exclusive,y2_exclusive]",
                "iou_coordinate_convention": "continuous, no +1",
                "iou_match_condition": ">0.5",
                "predictions": predictions,
                "gt_boxes_original_order": gt_record["boxes"],
                "matches": matches,
                "metrics": metrics,
            }
            write_json(
                safe_output_path(output_dir, prefix + "_predictions.json"),
                prediction_payload,
            )
            map_results[map_name] = prediction_payload
            per_image_rows.append(
                {
                    "filename": filename,
                    "map": map_name,
                    "pred_cls": pred_cls,
                    "pred_class_name": pred_class_name,
                    "pred_semantic": pred_semantic,
                    "predicted_non_vortex": pred_semantic == "non_vortex",
                    "gt_count": len(gt_record["boxes"]),
                    "prediction_count": len(predictions),
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "constant_map": normalization["constant"],
                }
            )

        image_payload = {
            "filename": filename,
            "input_path": str(image_path.resolve()),
            "original_size": list(original_size),
            "preprocess": "PIL L -> Resize(440,440,BILINEAR) -> /255 -> Normalize([0.5],[0.5])",
            "gt_source_line": gt_record["line_number"],
            "gt_boxes_original_order": gt_record["boxes"],
            "logits": logits,
            "pred_cls": pred_cls,
            "pred_class_name": pred_class_name,
            "pred_semantic": pred_semantic,
            "predicted_class_strategy": "predicted-class; never switched to GT class",
            "map_results": map_results,
        }
        write_json(
            safe_output_path(output_dir, "{}/image_result.json".format(image_stem)),
            image_payload,
        )
        image_contexts.append(image_payload)

        state_after_image = git_state(project_root)
        validate_git_state(state_after_image)
        if next(full_dir.iterdir(), None) is not None:
            raise IntegrityError("outputs/full changed during smoke")

    if forward_count != 3:
        raise RuntimeError("Expected exactly three backbone forwards")

    per_image_fields = [
        "filename",
        "map",
        "pred_cls",
        "pred_class_name",
        "pred_semantic",
        "predicted_non_vortex",
        "gt_count",
        "prediction_count",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "constant_map",
    ]
    write_csv(
        safe_output_path(output_dir, "per_image_metrics.csv"),
        per_image_fields,
        per_image_rows,
    )
    aggregate_rows = aggregate_metrics(per_image_rows)
    write_csv(
        safe_output_path(output_dir, "summary_metrics.csv"),
        ["map", "image_count", "tp", "fp", "fn", "precision", "recall", "f1"],
        aggregate_rows,
    )
    run_context = {
        "device": str(device),
        "forward_count": forward_count,
        "training_count": 0,
        "images": image_contexts,
        "elapsed_seconds": time.time() - start_time,
    }
    write_json(safe_output_path(output_dir, "worker_summary.json"), run_context)
    report_path = safe_output_path(output_dir, "SMOKE_REPORT.md")
    with report_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(markdown_report(run_context, per_image_rows, aggregate_rows))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        traceback.print_exc()
        sys.exit(1)
