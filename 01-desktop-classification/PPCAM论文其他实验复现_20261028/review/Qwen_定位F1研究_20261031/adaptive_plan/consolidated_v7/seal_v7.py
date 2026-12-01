"""Seal proposal v7 and verify prior research receipts. No model/data mutation."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = "统一方案_可识别性与训练闭环_v7.md"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name, value):
    with (HERE/name).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    prior = []
    for directory in [HERE.parent, HERE.parent/"feasibility_v4", HERE.parent/"feasibility_v5",
                      HERE.parent/"localization_v6"]:
        receipt_path = directory/"completion_receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        for name, record in receipt["files"].items():
            expected = record["sha256"] if isinstance(record, dict) else record
            path = directory/name
            assert sha(path) == expected, str(path)
            if isinstance(record, dict) and "bytes" in record:
                assert path.stat().st_size == record["bytes"], str(path)
        prior.append({"directory": str(directory), "receipt_sha256": sha(receipt_path),
                      "verified_bound_files": len(receipt["files"]), "mismatches": 0})
    assert sum(item["verified_bound_files"] for item in prior) == 56
    write_new("prior_integrity.json", {"scope": "prior research artifacts v3-v6, not re-auditing original model files",
                                      "receipts": prior, "verified_bound_files": 56, "mismatches": 0})

    policy = {
        "status": "V7_RESEARCH_PROPOSAL_NOT_EXECUTED",
        "client_date": "2026-11-01",
        "research_hypothesis": "observable-scope and supervision eligibility aware refinement and admissible actions for partial aurora annotations",
        "novelty_proven": False,
        "pause_preserved": {"real_training": True, "real_model_forward": True,
                           "annotation_and_dataset_creation": True, "automation": True},
        "primary_goal": "end-to-end localization F1 on fixed fully checked reference annotations",
        "initial_core": ["global candidate discovery", "fixed bounded context observation",
                         "candidate-conditioned image refinement", "typed original-image coordinate conversion",
                         "short instance-linked visible explanation"],
        "deferred_modules": ["learned observation router", "visual encoder adaptation", "continuous box head",
                             "reinforcement learning or unconstrained self-reflection"],
        "geometry_and_observability": {
            "crop_containment_is_unique_observable_action_label": False,
            "containment_uses": ["supervision eligibility", "sampling groups", "restricted reachability bounds"],
            "require_relevant_context": True,
            "residual_ambiguity": ["unknown", "approved admissible action set"],
            "bound_scope": "predicted rectangle contained in crop; not unrestricted extrapolation",
        },
        "crop_construction": {
            "driver": "noisy candidate or traceable training image-generated candidate",
            "GT_used_for": ["target supervision", "eligibility checks", "explicit conditional upper-bound diagnostic"],
            "GT_given_to_end_to_end_deployment": False,
            "perturb": ["position", "scale"],
            "must_compare": ["copy candidate", "constant local centered box", "no-image geometry prior"],
            "wrong_image_and_view_mismatch": "diagnostic, not automatically new semantic labels or proof of explanation faithfulness",
        },
        "candidate_coverage": {
            "refinement_alone_recovers_targets_without_reachable_candidates_claim": False,
            "restricted_bound": "at most K distinct reachable targets among G => recall<=K/G; ideal F1<=2K/(K+G)",
            "bound_requires": ["one output per candidate", "in-scope box", "one-to-one evaluation", "no extra discovery"],
            "condition_to_end_to_end_transfer_must_be_tested": True,
            "full_pixel_coverage_implies_full_instance_observation": False,
            "if_misses_dominate": "compare fixed bounded discovery scan, larger global observation budget or visual adaptation before increasing refinement complexity",
            "unrefined_candidates": "retain original output and processing status, do not drop difficult candidates to inflate metrics",
        },
        "dual_view_candidate": {
            "global_discovery_resolution": 448,
            "refinement_global_context_resolution": 224,
            "refinement_local_resolution": 448,
            "one_candidate_spatial_positions": 441,
            "single_672_global_spatial_positions": 441,
            "equal_latency_or_memory_claim": False,
            "current_global_only_runtime_supports_candidate_interface": False,
            "status": "configuration candidate; no GPU preflight or runtime implementation",
        },
        "annotation_contract": {
            "freeze_before_eval": ["instance unit", "boundary inclusion", "truncation", "uncertainty", "reference version"],
            "existing_partial_annotations_become_exhaustive": False,
            "partial_can_supply": ["approved instance fact", "qualified instance refinement", "reliable image positive"],
            "partial_cannot_automatically_supply": ["complete global box list", "full-image negative", "unmatched prediction false-positive label"],
            "tolerance_may_hide_core_vs_entire_structure_conflict": False,
        },
        "admissible_action_loss": {
            "formula": "-log(sum(p(a|x) for a in approved_actions(x)))",
            "actions": ["refine", "expand", "unsupported", "uncertain"],
            "sets_from_model_self_certification": False,
            "all_actions_allowed": "zero discrimination; count separately as uninformative",
            "class_probability_interface": "must verify finite normalization and token mapping or disclose separate finite-class head",
            "equivalent_to_Cour_single_latent_true_label_setting": False,
            "generic_event_loss_is_claimed_novel": False,
        },
        "loss_path": {
            "initial": "task-normalized answer CE; approved action event loss only after explicit interface test",
            "parsed_argmax_text_gives_GIoU_gradient": False,
            "eligibility_masks_from_model_claimed_confidence": False,
            "geometry_only_guard_guarantees_quality": False,
            "explanation_fluency_is_localization_evidence": False,
        },
        "stage_training": {
            "preserve_user_random_stage_and_replay": True,
            "inherit_model_and_optimizer_state": True,
            "H_from_remaining_training_pool_each_stage": True,
            "H_can_have_prior_training_history": "record and report separately; not independent validation",
            "fixed_development_test_outside_training_pool": True,
            "gates": ["PASS", "ADVANCE_UNMET", "STOP_ERROR", "STOP_TOTAL_BUDGET"],
            "unbounded_wait_until_lucky_pass": False,
        },
        "experiment_order": ["check definitions and complete-GT eligibility",
                             "test conditional image refinement against geometry-only priors",
                             "evaluate actual candidate discovery and full end-to-end output",
                             "conditionally test admissible-action router under equal opportunity/cost cap",
                             "compare random stage/replay with ordinary minibatches",
                             "only then consider visual adaptation or continuous head"],
        "actual_activity": {"model_forwards": 0, "optimizer_updates": 0, "annotation_changes": 0,
                            "actual_images_cropped": 0, "datasets_created": 0,
                            "automations_resumed": 0, "new_chats_or_agents": 0},
    }
    write_new("revised_policy_v7.json", policy)

    revisions = [
        ("R01", "GT包含率直接给唯一动作", "GT知道裁剪外信息，但局部输入未必知道", "几何作资格与上限；提供上下文；动作允许不确定", "输入下分歧与动作可识别性"),
        ("R02", "以真实框居中扩大裁剪", "局部答案可恒定25%-75%，模型可能不看图", "候选驱动位置尺度扰动；复制与固定框对照", "视觉精修超过无图几何先验"),
        ("R03", "放大使信息增加", "确定性裁剪不创造原始场景信息", "解释为有限表示的资源重分配", "实际视觉输入诊断；不虚构Qwen互信息"),
        ("R04", "多训能消除边界冲突", "核心与整段目标可能没有同时合格的框", "固定实例与边界定义，先裁决再评价", "同一定义内的边界分歧"),
        ("R05", "空间token相等就是成本公平", "两次前缀、额外生成与候选数增加成本", "空间位置、完整token、GPU活动、峰值分列", "未来有界实际测量"),
        ("R06", "每个样本都有唯一合理修复动作", "多种行为可接受；任意单标签引入噪声", "批准的动作集合与可核验概率接口", "集合宽度与监督信息量"),
        ("R07", "几何守卫保证每次改善", "相同新旧框可对应不同未知GT", "守卫只限制非法输出，质量用固定评价", "完整端到端结果和覆盖"),
        ("R08", "精修足够就能高recall", "无可达候选的目标不能靠受限精修找回", "发现和框准分开测，遗漏主导时另试有界扫描", "候选可达性与全图recall"),
        ("R09", "所有像素被分块覆盖即目标完整可见", "跨块实例在每块都可能仅部分出现", "保留全局分支，验证跨块实例与重叠", "像素覆盖和实例可表达性分列"),
        ("R10", "组件越多方案越完善", "未验证路由会叠加监督和工程失败点", "固定有界核心先行，无增量模块可以删除", "每项增量与信息成本独立核验"),
    ]
    with (HERE/"关键修订与验证_10项.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["编号", "被修订假设", "推导出的风险", "方案修复", "尚需实证"])
        writer.writerows(revisions)

    sources = [
        {"id": "V7-S01", "title": "Shortcut Learning in Deep Neural Networks",
         "url": "https://arxiv.org/abs/2004.07780", "authors": "Robert Geirhos et al.",
         "publication": "Nature Machine Intelligence, 2020",
         "reading_depth": "original abstract and metadata checked this turn; full text not read",
         "used_for": "shortcut-learning background; GT crop counterexample is own derivation"},
        {"id": "V7-S02", "title": "The information bottleneck method",
         "url": "https://arxiv.org/abs/physics/0004057", "authors": "Naftali Tishby, Fernando C. Pereira, William Bialek",
         "publication": "arXiv record submitted 2000; conference year not inferred",
         "reading_depth": "original abstract and metadata checked this turn; full text not read",
         "used_for": "compressed representation preserving task information; two-bit example is own derivation"},
        {"id": "V7-S03", "title": "Learning from Partial Labels",
         "url": "https://jmlr.org/papers/v12/cour11a.html", "authors": "Timothee Cour, Ben Sapp, Ben Taskar",
         "publication": "JMLR 12(42):1501-1536, 2011",
         "reading_depth": "official abstract and metadata checked this turn; full text not read",
         "used_for": "nearby candidate-label setting; single true class differs from multiple acceptable actions; no consistency theorem imported"},
        {"id": "V7-S04", "title": "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection",
         "url": "https://arxiv.org/abs/2202.06934", "authors": "Fatih Cagatay Akyon, Sinan Onur Altinuc, Alptekin Temizel",
         "publication": "ICIP 2022",
         "reading_depth": "inherited primary-source abstract/metadata verification from v6; no new full-text reading",
         "used_for": "slicing is an existing method family; synthetic coverage bound is own derivation"},
    ]
    write_new("source_ledger.json", {
        "scope": "targeted primary-source checks, not an exhaustive new novelty search",
        "new_primary_pages_checked": 3, "inherited_primary_pages": 1,
        "new_dual_engine_search_performed": False, "sources": sources,
        "excluded_attempt": {"url": "https://www.nature.com/articles/s41467-019-08987-4",
                             "reason": "open failed; not used as support or cited"},
    })

    base = json.loads((HERE/"principle_checks.json").read_text(encoding="utf-8"))
    extra = json.loads((HERE/"candidate_discovery_check.json").read_text(encoding="utf-8"))
    assert base["case_groups"] == 8 and extra["case_groups"] == 1
    assert base["cases"]["GT_centered_crop_shortcut"]["all_constant_geometry_predictions_perfect"]
    assert math.isclose(base["cases"]["inconsistent_nested_target_units"]["best_possible_minimum_IoU"], .25)
    assert math.isclose(extra["recall_upper_bound"], .5)
    assert math.isclose(max(extra["tile_counterexample"]["individual_tile_containment"]), 1225/3600)
    for result in [base, extra]:
        for field in ["real_model_forwards", "real_optimizer_updates", "real_annotation_changes", "actual_images_cropped"]:
            assert result[field] == 0
    allowed_modules = {"__future__", "itertools", "json", "math", "collections", "pathlib"}
    for name in ["derive_v7.py", "derive_candidate_support.py"]:
        tree = ast.parse((HERE/name).read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(item.name.split(".")[0] for item in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module.split(".")[0])
        assert imports <= allowed_modules, (name, imports)
    report = (HERE/REPORT).read_text(encoding="utf-8")
    for phrase in ["九组", "25", "可接受", "漏检", "继续暂停", "不是Qwen一般能力上界"]:
        assert phrase in report, phrase
    for source in sources:
        assert source["url"] in report, source["id"]
    write_new("verification.json", {
        "status": "PASS_FOR_PROPOSAL_ARTIFACTS_ONLY",
        "synthetic_case_groups": 9, "revision_rows": len(revisions),
        "prior_bound_files_checked": 56, "prior_mismatches": 0,
        "primary_sources_cited": len(sources), "source_reading_depth_disclosed": True,
        "synthetic_scripts_stdlib_import_check": "PASS",
        "policy_invariants": "PASS", "report_source_and_scope_check": "PASS",
        "actual_model_or_dataset_activity": policy["actual_activity"],
        "proven_real_localization_improvement": False,
        "cannot_replace": ["expert definitions and completeness", "new runtime validation",
                           "held-out end-to-end localization evaluation", "actual resource measurement"],
    })
    files = {str(path.relative_to(HERE)).replace("\\", "/"):
             {"sha256": sha(path), "bytes": path.stat().st_size}
             for path in sorted(HERE.iterdir()) if path.is_file() and path.name != "completion_receipt.json"}
    write_new("completion_receipt.json", {
        "status": "V7_IDENTIFIABILITY_AND_TRAINING_LOOP_PROPOSAL_DELIVERED_NOT_TRAINED",
        "client_date": "2026-11-01", "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_report": REPORT, "synthetic_case_groups": 9, "revision_rows": len(revisions),
        "prior_verified_bound_files": 56, "actual_activity": policy["actual_activity"],
        "files": files,
    })
    print(json.dumps({"status": "SEALED", "bound_files": len(files),
                      "synthetic_case_groups": 9, "prior_verified_files": 56,
                      "actual_model_activity": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
