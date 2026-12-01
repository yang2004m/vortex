"""Build a factual final screen report from frozen results and finished subaudits."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "review"
ARMS = ("G0A0", "G1A0", "G0A1", "G1A1")
GROUPS = ("validation", "test_locked", "positive", "negative")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entry(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def link(label, path):
    return f"[{label}]({(ROOT / path).as_posix()})"


def main():
    now = datetime.now(timezone.utc).isoformat()
    required = ["p2_training_audit.json", "p2_training_binding.json", "p2_training_csv_audit.json",
                "p2_evaluation_audit.json", "p2_evaluation_supplement.json", "p2_case_visual_review.json",
                "p2_report_visual.json", "p2_artifact_audit.json"]
    for name in required:
        receipt = read("review/" + name)
        assert receipt["status"].lower().startswith("pass"), (name, receipt["status"])
    stage_status = read("reports/report_status.json")
    assert stage_status["read_or_render_errors"] == []
    assert stage_status["completed_training_run_count"] == 4
    assert stage_status["completed_optimizer_steps"] == 6000
    assert stage_status["evaluation_file_count"] == 48
    assert read("review/confirmation_decision.json")["status"] == "not_qualified_no_confirmation"
    figures = read("review/figures_manifest.json")
    assert len(figures["figures"]) == 16
    metrics, threshold_rows = [], []
    for arm in ARMS:
        for group in GROUPS:
            value = read(f"results/evaluation/{arm}_{group}_t0.3.json")
            aggregate = value["aggregate"]
            metrics.append({"arm": arm, "group": group, "seed": 2026, "threshold": .3,
                            "checkpoint_sha256": value["checkpoint_sha256"], **aggregate})
        for threshold in (.1, .3, .5):
            aggregate = read(f"results/evaluation/{arm}_positive_t{threshold:.1f}.json")["aggregate"]
            threshold_rows.append({"arm": arm, "threshold": threshold,
                                   **{key: aggregate[key] for key in ("TP", "FP", "FN", "f1")}})
    index = {(row["arm"], row["group"]): row for row in metrics}
    source_dir = ROOT / "reports/source"
    for filename, rows in [("final_primary_metrics.csv", metrics),
                           ("real_threshold_diagnostics.csv", threshold_rows)]:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (source_dir / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    text = ["# 通用视觉与形态迁移：首轮结果报告", "",
            "**首轮未实现真实极光定位迁移。** 四组均完成固定1500次优化器更新；合成锁定测试F1为0.9182–0.9333，但39张历史真实极光图、45个标注框中，四组TP均为0、定位F1均为0。",
            "这是一轮有上限的单种子实验，结果与交付质量分开判断：文件和指标审计通过不代表方法有效。最终交付门禁见文末凭证。", "",
            "## 实际完成的方法与数据", "",
            "使用官方公开DINOv2 ViT-S/14冻结编码器，以及可训练的细节分支、轻量共享解码器、曲线/双角方向头、检测与遮挡恢复头。没有从旧PPCAM极光权重初始化，也没有新增真实空间标签。本轮仅建模单帧，没有使用时序演变信号。冻结编码器意味着本轮没有更新编码器参数，不能称为完整编码器域预训练。四组同用一个通用预训练编码器，没有随机初始化基线，因此本轮不能分离DINO预训练本身相对于不预训练的收益。", "",
            "| 方案 | 额外曲线/方向监督G | 域恢复数据A | 固定主权重 |",
            "|---|---|---|---|",
            "| G0A0 | 关闭，结构保留 | 合成图 | step1500 |",
            "| G1A0 | 开启 | 合成图 | step1500 |",
            "| G0A1 | 关闭，结构保留 | 未标注普通极光 | step1500 |",
            "| G1A1 | 开启 | 未标注普通极光 | step1500 |", "",
            "全部方案共同做合成框定位，并以相同频率重建32张Galaxy Zoo2与31张Digital Typhoon公共便利样本。公共图没有曲线mask或涡旋空间真值，也不是螺旋筛选的大规模数据集。原train/val 4380/1095划分和原始文件保持不变。未标注图未被当作无目标负图。", "",
            "每臂实际进行6000次合成检测图像抽样；公共辅助流1500次抽样覆盖全部63图。A1的普通极光候选池为4380图，但1500次有放回抽样实际覆盖1252张不同图（28.584%），不能表述为4380张全部参与过更新。每臂1500次优化器更新不等于1500个epoch。", "",
            "合成训练目标为log_spiral，保留验证与锁定测试目标为arch_spiral，各256图。生成器要求可见充分绕转并有径向变化，这是人工生成概念，不是真实涡旋极光的必要充分定义。39图45框和40张旧AI非专家强弧负图均只用于历史本地诊断，不用于训练、选阈值、选权重或候选。精确字节重复交叠为0仍不能排除重编码同图、相邻帧或同事件风险。", "",
            "## 固定阈值的完整对照", "",
            "阈值为绝对sigmoid 0.3，top10、NMS IoU 0.3；预测还原到原图连续xyxy坐标，面积不加1。严格IoU>0.5，一对一匹配先最大化TP数，再最大化匹配IoU之和。F1=2TP/(2TP+FP+FN)，由全部框计数汇总，不平均逐图F1。", "",
            "| 方案 | 合成验证F1 | 合成锁定测试F1 | 真实39图TP/FP/FN | 真实定位F1 | 40非专家负图FP/图 |",
            "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        val, test, pos, neg = (index[arm, group] for group in GROUPS)
        text.append(f"| {arm} | {val['f1']:.6f} | {test['f1']:.6f} | {pos['TP']}/{pos['FP']}/{pos['FN']} | {pos['f1']:.6f} | {neg['false_positives_per_negative_image']:.3f} |")
    text += ["", "负图没有正实例，因此recall与F1均保留null，不能用低误报率替代真实召回能力。四组真实召回为0；没有预测或几乎不出框并不构成有效定位。", "",
             "### 预注册的描述性阈值诊断", "",
             "0.1与0.5仅用于描述，不选择其中最佳结果。降低到0.1后四组仍TP=0/F1=0，只分别产生4、6、2、6个FP。因此本次失败不能仅归因于0.3阈值偏高。", "",
             "| 方案 | 阈值0.1 TP/FP/FN | 阈值0.3 TP/FP/FN | 阈值0.5 TP/FP/FN |",
             "|---|---:|---:|---:|"]
    for arm in ARMS:
        counts = [f"{row['TP']}/{row['FP']}/{row['FN']}" for row in threshold_rows if row["arm"] == arm]
        text.append("| " + arm + " | " + " | ".join(counts) + " |")
    decision = read("review/confirmation_decision.json")
    text += ["", "## 确认轮决策与解释", "",
             f"预注册候选G1A1相对G0A0的合成验证F1增益为{decision['absolute_f1_gain']:.9f}，即1.7331个百分点，小于要求的3个百分点；合成验证负图FP/图增量为{decision['negative_fp_per_image_increase']:.9f}。未达到数值门槛，因此不追加seed26/42，不选fallback，也不启动第三轮。该决策仅使用合成验证集，真实39/40图分数没有参与选择。", "",
             "当前数据支持的结论是：这版解码器可以检测生成器定义的合成卷曲，但附加几何监督与普通极光遮挡恢复没有带来真实历史图上的有效定位。不能把合成约0.92的F1称为真实极光效果，也不能凭一个seed的小差异声称稳定改善。", "",
             "可能的解释包括合成概念与真实局部卷曲的形态/尺度差距、真实相机外观差距，以及恢复图像不等价于知道哪个局部结构是涡旋。它们是基于本轮设计与结果的推断，尚未经过逐原因因果消融。数据少增加不确定性，但不能解释为这次0/45实际召回已经足够好；也没有证据把shortcut认定为唯一原因。", "",
             "若开展下一阶段，优先补充清晰的真实目标定义和少量新事件空间监督，再检验合成几何知识是否帮助定位；现有39图保持诊断用途。仅继续加长本轮合成/恢复训练，没有得到本轮证据支持。该后续阶段尚未实施，本文不承诺改善。", "",
             "## 科研图与固定案例", "",
             "以下9张科学图按原始数据、学习过程、结果各3张组织，并覆盖q1几何监督和q2普通极光适配；另附流程图及评估前按哈希固定的六个案例。单种子不绘制重复实验误差棒；过程尾窗分布只描述已观测step，不能解释为种子不确定性。没有配对干预manifest或保存的几何预测张量，因此不冒充已完成干预一致性或几何预测实验。", ""]
    for figure in figures["figures"]:
        text += [f"### {figure['id']}", "", str(figure.get("caption", "")), "",
                 f"![{figure['id']}]({(ROOT / figure['color_path']).as_posix()})", "",
                 link("灰度预览", figure["grayscale_path"]), ""]
    text += ["## 复核与复现", "",
             "独立训练审计核验了四臂各1500步、共同初始化、配对检测与辅助序列、完整optimizer/scaler/RNG状态、CPU严格重载及冻结DINO参数；5921项原绑定文件保持一致。独立评估使用另一套动态规划匹配实现重算48份结果、7092条图记录及591个唯一图像来源，并逐格核对全部五份原始报告CSV。", "",
             "报告图与案例均实际逐张查看彩色和灰度，图例遮挡、尖峰裁切和流程节点边界问题经单独签名布局修复后重读。实际MiKTeX pdffonts核查全部16张PDF，未发现Type3字体；PNG/PDF/SVG、灰度、CSV/NPZ与SHA记录均经审计。数字/文件通过只代表结果可信与交付可复查，不代表模型有效。", ""]
    for name in required:
        text.append("- " + link(name, "review/" + name))
    text += ["- " + link("确认轮决策", "review/confirmation_decision.json"),
             "- " + link("图表与源文件清单", "review/figures_manifest.json"),
             "- " + link("独立最终交付门禁", "review/p2_delivery_gate.json"),
             "- " + link("最终交付状态", "review/final_acceptance.json"),
             "- " + link("复现清单", "results/复现清单.json"), "",
             "原始冻结训练入口为 `D:\\CodexEnvs\\classification\\python.exe -B code/run_experiment.py --run --device cuda`，本轮已结束，不重复启动。只读验签入口为 `python -B code/run_experiment.py --verify`。所有报告扩展和修复保留在review目录，原模型源码、数据、既有实验与本轮训练绑定均未改。", ""]
    report_path = ROOT / "reports/首轮结果报告.md"
    report_path.write_text("\n".join(text), encoding="utf-8")
    inputs = [ROOT / "protocol.json", ROOT / "results/binding.json", ROOT / "results/selection.json",
              ROOT / "review/confirmation_decision.json", ROOT / "review/figures_manifest.json",
              ROOT / "review/case_selection.json", ROOT / "reports/report_status.json", Path(__file__)]
    inputs += [REVIEW / name for name in required]
    inputs += sorted((ROOT / "results/evaluation").glob("*.json"))
    inputs += sorted((ROOT / "reports/source").glob("*.csv"))
    input_entries = [entry(p) for p in sorted(set(inputs), key=str)]
    (ROOT / "reports/final_report_status.json").write_text(json.dumps({
        "status": "report_built_from_passed_subaudits", "created_utc": now,
        "final_delivery_gate": "review/p2_delivery_gate.json", "is_final_acceptance": False,
        "read_or_render_errors": [], "inputs": input_entries, "report": entry(report_path),
        "scientific_result": "no historical real localization transfer; all four real F1 zero",
        "confirmation_launched": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reproduction = {"status": "screen_reproducibility_record", "created_utc": now,
        "root": str(ROOT), "python": "D:/CodexEnvs/classification/python.exe", "seed": 2026,
        "training_runs": 4, "steps_per_run": 1500, "optimizer_updates": 6000,
        "confirmation": "not qualified; no additional training", "frozen_binding": entry(ROOT / "results/binding.json"),
        "protocol": entry(ROOT / "protocol.json"), "environment": entry(REVIEW / "environment.json"),
        "model_lock": entry(ROOT / "results/screen_model_lock.json"),
        "final_checkpoints": [entry(ROOT / f"results/training/screen/{arm}/seed_2026/final.pt") for arm in ARMS],
        "evaluation_inputs_and_reports": input_entries, "human_report": entry(report_path),
        "figures_manifest": entry(REVIEW / "figures_manifest.json"),
        "data_usage": {"public_pool": 63, "public_unique_used_per_arm": 63, "public_draws_per_arm": 1500,
                       "aurora_eligible_pool": 4380, "A1_aurora_unique_used": 1252, "A1_aurora_draws": 1500,
                       "historical_real_positive_images": 39, "historical_real_boxes": 45, "nonexpert_negative_images": 40},
        "remaining_task_scope": "New expert spatial supervision/new-event validation and causal pretraining advantage are not implemented or claimed.",
        "final_delivery_acceptance": "review/final_acceptance.json"}
    python = "D:/CodexEnvs/classification/python.exe"
    reproduction["commands"] = [
        {"purpose": "Read-only original frozen input verification", "safe_readonly": True,
         "argv": [python, "-B", str(ROOT / "code/run_experiment.py"), "--verify"]},
        {"purpose": "Historical completed training entry; do not launch again", "execution_state": "completed_do_not_repeat",
         "argv": [python, "-B", str(ROOT / "code/run_experiment.py"), "--run", "--device", "cuda"]},
        {"purpose": "Rebuild figures from separately signed extension; export QA must be repeated after rendering",
         "execution_state": "reference_only_not_automatic",
         "argv": [python, "-B", str(REVIEW / "figures_build.py"), "--render"]},
        {"purpose": "Read-only actual font/export/source audit", "safe_readonly": True,
         "argv": [python, "-B", str(REVIEW / "p2_artifact_audit.py")]},
        {"purpose": "Final report builder; requires passed subaudits", "execution_state": "reference_only_not_automatic",
         "argv": [python, "-B", str(REVIEW / "finalize_report.py")]},
    ]
    flat_paths = {Path(row["path"]) for row in input_entries}
    flat_paths.update((ROOT / "protocol.json", ROOT / "results/binding.json", REVIEW / "environment.json",
                       ROOT / "results/screen_model_lock.json", report_path, ROOT / "reports/final_report_status.json",
                       REVIEW / "figures_build.py", REVIEW / "figures_contract.md",
                       REVIEW / "figures_extension_binding.json", REVIEW / "figures_v3_repair_verification.json"))
    for figure in figures["figures"]:
        for row in figure["source_files"] + figure["exports"]:
            path = Path(row["path"])
            flat_paths.add(path if path.is_absolute() else ROOT / path)
    for row in (figures["script"], figures["extension_binding"]):
        path = Path(row["path"])
        flat_paths.add(path if path.is_absolute() else ROOT / path)
    flat_paths.update((REVIEW / "figures_extension_binding_v2.json",))
    artifact_audit = read("review/p2_artifact_audit.json")
    for row in artifact_audit["actual_pdf_inspections"] + artifact_audit["strict_skill_commands"]:
        path = Path(row["log"])
        flat_paths.add(path if path.is_absolute() else ROOT / path)
    flat_paths.update((REVIEW / "p2_artifact_audit.py", REVIEW / "p2_case_v3_unchanged_check.json"))
    for arm in ARMS:
        flat_paths.update((ROOT / f"results/training/screen/{arm}/seed_2026/final.pt",
                           ROOT / f"results/training/screen/{arm}/seed_2026/run_status.json",
                           ROOT / f"results/training/screen/{arm}/seed_2026/sample_sequence.json"))
    reproduction["files"] = [entry(path) for path in sorted(flat_paths, key=str)]
    reproduction["coverage_note"] = "Original5921 inputs are transitively covered by immutable binding; final gate/acceptance receipts are created after this manifest, avoiding self-referential hashes."
    (ROOT / "results/复现清单.json").write_text(json.dumps(reproduction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "report_sha256": sha(report_path),
                      "read_or_render_errors": [], "status": "built_pending_final_delivery_gate"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
