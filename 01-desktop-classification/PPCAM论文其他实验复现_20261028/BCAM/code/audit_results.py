"""Same-author local integrity audit; not an independent performance review."""
from collections import defaultdict
import json
import math
import traceback
import numpy as np
import torch
from common import ROOT, now, sha, read_csv, read_json, verify_binding, write_json


def main():
    torch.set_num_threads(4)
    verify_binding()
    result = read_json(ROOT / "results/summary.json")
    starts, completions, epochs = {}, {}, []
    with (ROOT / "results/events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            key = (e.get("epoch"), e.get("batch"))
            if e["event"] == "batch_start":
                assert key not in starts
                starts[key] = e
            elif e["event"] == "batch_complete":
                assert key not in completions
                completions[key] = e
            elif e["event"] == "epoch_complete":
                epochs.append(e)
    expected = {(epoch, batch) for epoch in range(1, 101) for batch in range(1, 685)}
    assert set(starts) == set(completions) == expected
    train = read_csv(ROOT / "data/train_5475.csv")
    val = read_csv(ROOT / "data/validation_edited603.csv")
    train_ids = {r["source_id"] for r in train}
    paired_batches = np.load(ROOT / "data/paired_batches.npy", allow_pickle=False)
    for epoch in range(1, 101):
        seen = [source_id for batch in range(1, 685) for source_id in starts[(epoch, batch)]["source_ids"]]
        assert len(seen) == len(set(seen)) == 5472 and set(seen) <= train_ids
        expected_ids = [train[int(i)]["source_id"] for i in paired_batches[epoch-1].flatten()]
        assert seen == expected_ids, "Batch identity order differs from the completed PPCAM journal"
    actual = sum(e["updated"] for e in completions.values())
    skips = len(completions) - actual
    assert actual == result["actual_optimizer_updates"] and skips == result["AMP_skips"]
    curves = read_csv(ROOT / "results/learning_curve.csv")
    assert len(curves) == len(epochs) == 100
    raw = defaultdict(list)
    with (ROOT / "results/validation_predictions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            raw[record["epoch"]].append(record)
    weights = np.array([5475/(2*2382), 5475/(2*3093)], dtype=np.float64)
    for epoch in range(1, 101):
        records = raw[epoch]
        assert len(records) == 603
        assert [r["source_id"] for r in records] == [r["source_id"] for r in val]
        y = np.array([r["label"] for r in records])
        assert y.tolist() == [int(r["class_label"]) for r in val]
        logits = np.array([r["logits"] for r in records], dtype=np.float64)
        assert np.isfinite(logits).all()
        maximum = logits.max(1)
        ce = np.log(np.exp(logits - maximum[:, None]).sum(1)) + maximum - logits[np.arange(603), y]
        np.testing.assert_allclose(ce, [r["CE_unweighted"] for r in records], rtol=2e-5, atol=5e-5)
        pred = logits.argmax(1)
        assert pred.tolist() == [r["prediction"] for r in records]
        accuracy = float((pred == y).mean())
        recomputed_legacy_ce = 0.0
        for offset in range(0, 603, 8):
            sl = slice(offset, offset+8)
            recomputed_legacy_ce += float((ce[sl]*weights[y[sl]]).sum()/weights[y[sl]].sum()) * len(y[sl])
        recomputed_legacy_ce /= 603
        assert abs(accuracy - float(curves[epoch-1]["validation_accuracy"])) < 1e-12
        assert abs(recomputed_legacy_ce - float(curves[epoch-1]["validation_CE"])) < 5e-5
    lock = read_json(ROOT / "review/checkpoint_lock.json")
    checkpoint_checks = []
    for tag, item in lock["checkpoints"].items():
        path = ROOT / item["file"]
        assert sha(path) == item["sha256"]
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert len(state["model"]) == read_json(ROOT / "review/cpu_check.json")["state_keys"]
        assert state["protocol_sha256"] == sha(ROOT / "protocol.json")
        assert all(torch.isfinite(t).all() for t in state["model"].values())
        steps = []
        for parameter_state in state["optimizer"]["state"].values():
            for k, t in parameter_state.items():
                if torch.is_tensor(t):
                    assert torch.isfinite(t).all()
            steps.append(int(parameter_state["step"].item()))
        assert len(steps) == read_json(ROOT / "review/cpu_check.json")["optimizer_parameters"] and set(steps) == {state["actual_optimizer_updates"]}
        for k in ("scheduler", "scaler", "rng_python", "rng_numpy", "rng_torch", "rng_cuda"):
            assert k in state
        predictions = read_json(ROOT / ("results/maps_"+tag+"/predictions.json"))
        assert len(predictions) == 39
        for case in predictions:
            assert case["checkpoint_sha256"] == item["sha256"]
            assert sha(case["image_path"]) == case["image_sha256"]
            arrays = np.load(ROOT / ("results/maps_"+tag) / (case["source_id"]+".npz"))
            assert set(arrays.files) == {"BCAM_object_score", "BCAM_background_score", "BCAM_binary_mask"}
            for name in arrays.files:
                assert arrays[name].shape == (28,28) and np.isfinite(arrays[name]).all()
            for map_record in case["maps"].values():
                for b in map_record["boxes_xyxy"]:
                    x1,y1,x2,y2 = b["xyxy"]
                    assert 0 <= x1 < x2 <= case["width"] and 0 <= y1 < y2 <= case["height"]
        checkpoint_checks.append({"tag": tag, "sha256": item["sha256"], "state_keys": len(state["model"]),
                                  "optimizer_parameters": len(steps), "epoch": state["epoch_completed"],
                                  "actual_updates": state["actual_optimizer_updates"]})
        del state
    fitting_records = [json.loads(line) for line in (ROOT / "results/final_training_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(fitting_records) == 5475 and {r["source_id"] for r in fitting_records} == train_ids
    assert len(read_json(ROOT / "results/original_edited_pairs.json")) == 603
    audit = {"status": "PASS", "time": now(), "audit_scope": "same-author local integrity verification",
             "epochs": 100, "batch_starts": len(starts), "batch_completions": len(completions),
             "actual_optimizer_updates": actual, "AMP_skips": skips, "originals_SHA_verified": 5475,
             "validation_forward_records": 60300, "final_training_forward_records": 5475,
             "validation_CE_recomputed_from_saved_class_logits_with_NumPy": True,
             "checkpoint_checks": checkpoint_checks, "localization_images_per_checkpoint": 39,
             "automatic_localization_F1": False, "semantic_correctness": "user_manual_review_pending",
             "technical_visual_acceptance": "pending_actual_viewing", "independent_validation": False}
    write_json(ROOT / "review/integrity_audit.json", audit)
    text = f'''# B-CAM复现实验结果

本轮采用5475张训练图片、603张固定修改后的验证图片，训练100轮。验证图片来自训练图片，按用户要求用于过拟合实验。

| 项目 | 结果 |
|---|---:|
| 批次开始／完成 | {len(starts)}／{len(completions)} |
| 实际优化更新 | {actual} |
| AMP跳步 | {skips} |
| 最优轮次（验证分类正确率选取） | {result['best_epoch']} |
| 最优验证分类正确率 | {result['best_validation_accuracy']:.4%} |
| 最终验证分类正确率 | {result['final_validation']['accuracy_existing_image_labels']:.4%} |
| 最终不带随机增强的训练分类正确率 | {result['final_unaugmented_training']['accuracy_existing_image_labels']:.4%} |
| 603组修改前后预测一致比例 | {result['original_edited_prediction_agreement']:.4%} |

分类结果基于现有图像级标签，不代表定位框已由专家确认。没有计算定位F1。39张历史定位图片保留B-CAM前景／背景得分和原生二值mask、原图坐标和图像，等待人工核查。

本地数值完整性核验通过，包括批次记录、原图SHA、验证分类logits及交叉熵汇总、权重与优化器状态。实际图片显示仍需另做技术验收，语义是否正确由用户判断。这一轮本身不提供改进模块优于其他方法或未见样本泛化的证据。

训练曲线：`results/learning_curve.csv`；最优和最终定位结果：`results/maps_best/`、`results/maps_final/`；完整核验：`review/integrity_audit.json`。
'''
    (ROOT / "实验结果.md").write_text(text, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        write_json(ROOT / "review/audit_failure.json", {"time": now(), "error": repr(error), "traceback": traceback.format_exc()})
        raise
