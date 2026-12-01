"""Emit planning contracts and evidence ledger; does not emit real data or run models."""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


policy = {
    "status": "PROPOSAL_ONLY_NOT_LAUNCHED",
    "date": "2026-10-31",
    "user_scope": "完善有依据的方案，包含未来自适应数据集协作；当前不制作真实数据集、不训练",
    "research_track": "mixed_supervision_with_weak_supervision_reference",
    "data_states": ["Gold", "Partial", "Weak", "Suggested", "Derived"],
    "task_eligibility": {
        "full_image_exhaustive_boxes": ["confirmed_target_definition", "confirmed_exhaustive_visible_domain", "confirmed_instance_boxes", "split_provenance_pass"],
        "full_image_count_or_empty": ["confirmed_target_definition", "confirmed_exhaustive_visible_domain", "confirmed_instance_count"],
        "local_candidate_judgment": ["confirmed_local_judgment", "explicit_conditional_task_frame"],
        "relation": ["confirmed_shared_visible_path", "fixed_smoothing_and_order", "stable_relation_or_explicit_unknown"],
        "weak_presence": ["image_label_semantics_verified_for_target_definition"],
        "derived": ["eligible_confirmed_training_parent", "valid_transform_and_label_visibility", "inherited_split_and_event", "invertible_coordinate_ledger"],
        "suggestion_as_gold": False,
        "partial_full_list_with_eos": False,
    },
    "actions": ["sweep", "boundary", "instance", "evidence", "adjudicate", "retrieve"],
    "failure_signal_types": ["count_disagreement", "box_instability", "semantic_disagreement", "evidence_explanation_conflict", "coverage_gap"],
    "route": {
        "count_disagreement": ["sweep", "instance"],
        "box_instability": ["boundary"],
        "semantic_disagreement": ["sweep", "evidence", "adjudicate"],
        "evidence_explanation_conflict": ["evidence", "adjudicate"],
        "coverage_gap": ["sweep", "retrieve"],
    },
    "adaptive_controller": {
        "is_proven_optimal": False,
        "uses_test_feedback": False,
        "signals": "within-round empirical ranks; unavailable signals remain missing and are not scored as stable",
        "initial_weights": [0.2] * 5,
        "proposed_shrinkage_pseudocount": 5,
        "minimum_confirmed_diagnostic_cases_before_type_specific_update": 5,
        "weight_floor": 0.05,
        "weight_update": "0.75*previous + 0.25*candidate; candidate=0.05+0.75*q_k/sum(q); all-zero q => uniform",
        "cost": "measured median human active minutes per action; pilot first; no borrowed paper seconds",
        "selection": "marginal proxy benefit plus fixed nonnegative facility coverage, divided by measured cost; heuristic under constraints",
        "random_exploration_budget_fraction": 0.25,
        "max_same_event_images_per_batch": 2,
        "max_near_duplicate_group_images_per_batch": 1,
        "claim_of_unbiased_propensity_correction": False,
    },
    "generation": {
        "independent_image_count_increase_from_task_or_transform": False,
        "max_task_types_per_parent_initial": 4,
        "max_augmented_views_per_parent_per_round_initial": 2,
        "enabled_in_current_session": False,
        "allowed_after_approval_and_validation": ["verified_full_list_and_count", "confirmed_local_judgment", "context_preserving_view", "verified_box_correction", "confirmed_relation_to_short_text", "mild_photometric_with_visibility_check"],
        "conditional_geometry": ["translation", "isotropic_scale", "axis_reflection_if_semantics_allow"],
        "default_disabled": ["arbitrary_rotation_without_contour", "elastic_warp", "shear", "diffusion_aurora_as_gold", "unreviewed_unlabeled_region_as_negative", "physical_vorticity_from_single_frame"],
        "truncated_targets": "explicit truncation status; do not inherit exhaustive full-object count silently",
        "automatic_pseudo_label_training_initial": False,
        "later_optional_pseudo_task_fraction_cap": 0.10,
        "pseudo_cap_is_theoretical_guarantee": False,
    },
    "splits": {
        "units": "connected components of parent, augmentation, near-duplicate and known event relations",
        "date_is_only_proxy_when_event_unknown": True,
        "historical_46_is_fresh_test": False,
        "reason_29_additional_unique_images_over_321": 0,
        "C": "repeated diagnostic and controller calibration; acknowledged adaptive reuse",
        "V": "development comparison; acknowledged adaptive reuse",
        "T": "unseen event groups, exhaustive target annotations, no controller or training use",
        "historical_training_exposure": "audit all compared models including PPCAM, not only new Qwen",
    },
    "proposed_pilot": {
        "definition_training_images": 24,
        "repeat_review_images": 6,
        "control_panel_target_images": 12,
        "fresh_test_starting_images": 40,
        "fresh_test_starting_event_groups": 20,
        "sample_counts_are_power_analysis": False,
        "initial_data_arms": ["D0", "D1"],
        "rounds_per_arm": 2,
        "max_images_per_arm_round": 16,
        "max_human_minutes_per_arm_round": 90,
        "max_effective_updates_per_arm_round": 200,
        "max_total_effective_updates": 800,
        "max_total_gpu_active_hours_including_eval": 4,
        "max_output_gib": 2,
        "minimum_free_disk_gib": 20,
        "budget_is_current_execution_authorization": False,
    },
    "evaluation": {
        "primary": "pooled localization F1 at IoU 0.5 on complete fixed original-image GT",
        "classification_F1_substitute_allowed": False,
        "matching_proposal": "one-to-one maximum cardinality; break ties by total IoU; differs from confidence-greedy protocols and must be declared",
        "comparison_to_paper": "verify original evaluation definition and all data/model differences before claiming protocol equivalence",
        "threshold_sensitivity": [0.3, 0.75],
        "bootstrap_unit": "event group",
        "all_empty_denominator": "undefined; do not award artificial per-image perfect F1",
        "explanations": "separate blinded visible-fact, evidence-location, relation and uncertainty checks",
        "final_test_used_for_controller": False,
    },
}
save("adaptive_policy_proposal.json", policy)

rows = [
    ("W0", "纯图像级弱监督参考", "原PPCAM/PSA协议", "共同独立T，声明训练暴露和输入差异", "参考性能；非Qwen模块消融"),
    ("D0", "分层随机＋完整框", "固定Qwen语言LoRA", "同初态／人工分钟／有效更新", "增加普通框的基线"),
    ("D1", "错误驱动选图＋完整框", "同D0", "同人工时间与训练预算", "主动选图的增量"),
    ("D2a", "动作自适应＋普通点线／短理由", "同D0", "真实标注分钟；配对子试验", "普通额外证据基线"),
    ("D2b", "动作自适应＋稳定关系／可观测域", "同D0", "与D2a同成本；固定选图子试验", "新标签的独立增量"),
    ("D3", "D2b＋受控派生", "同D2b", "同有效更新／图像呈现预算", "生成任务与视图的增量"),
    ("M1", "冻结最佳开发数据", "merger与视觉末层独立比较", "同数据／初态；显存耗时单列", "模型专用化的增量"),
]
with (OUT / "实验矩阵_方案.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["编号", "数据策略", "模型", "控制条件", "检验问题"])
    writer.writerows(rows)

sources = [
    ("LAAL", "Localization-Aware Active Learning for Object Detection", "Kao; Lee; Sen; Liu", "ACCV 2018", "https://merl.com/publications/TR2018-166", "author research laboratory publication page and method summary", "定位紧致性和噪声下位置稳定性可以参与主动选样", "其检测器分数不能直接当Qwen框正确概率"),
    ("PPAL", "Plug and Play Active Learning for Object Detection", "Yang; Huang; Crowley", "CVPR 2024; arXiv first version 2022", "https://arxiv.org/html/2211.11612v2", "HTML method sections 3.1-3.3 and publication metadata", "难度修正不确定性与实例层多样性结合", "不是极光定义／形态标注的验证"),
    ("ALWOD", "ALWOD: Active Learning for Weakly-Supervised Object Detection", "Wang; Ilic; Li; Kisacanin; Pavlovic", "ICCV 2023", "https://arxiv.org/html/2309.07914v1", "HTML method, annotation procedure, synthetic auxiliary construction", "弱半监督、分歧选样、人工改建议框与辅助数据闭环", "自动数据闭环本身已有先例；耗时和剪贴生成不直接迁移极光"),
    ("SOFTSAMPLING", "Soft Sampling for Robust Object Detection", "Wu; Bodla; Singh; Najibi; Chellappa; Davis", "arXiv 2018; revision 2019", "https://arxiv.org/abs/1806.06986", "abstract and metadata; not claimed full paper read in this supplement", "漏标实例作背景会引入错误监督", "本方案不声称实现该方法或获得无偏风险"),
    ("SOFTTEACHER", "End-to-End Semi-Supervised Object Detection With Soft Teacher", "Xu et al.", "ICCV 2021", "https://openaccess.thecvf.com/content/ICCV2021/html/Xu_End-to-End_Semi-Supervised_Object_Detection_With_Soft_Teacher_ICCV_2021_paper.html", "CVF publication page and indexed original method text for regression reliability", "分类和框回归伪标签可靠性分开处理", "Qwen原生没有相同回归分支；不称一致性检查为原算法"),
    ("AUROSS", "Automatically Sketching Auroral Skeleton Structure in All-Sky Image for Measuring Aurora Arcs", "Wang; Bai; Zhang; Shi", "JGR Space Physics 2024, 129(4), e2023JA031778", "https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031778", "publisher full text including discussion of expert skeleton uncertainty; prior report also reviewed", "极光骨架和人工描线不确定性有直接领域依据", "10.25%为图例，非全体平均；骨架不等于实例框"),
    ("SEIC", "Self-Enhanced Image Clustering with Cross-Modal Semantic Consistency", "Li; Sun; Hu; Yin; Wang; Yin; Wu", "AAAI 2026", "https://ojs.aaai.org/index.php/AAAI/article/view/39506", "publisher metadata plus previously read attached 9-page formal PDF and source receipt", "分阶段语义对齐与受控视觉自增强", "聚类结果不替代定位F1；不是Qwen等价实现"),
    ("FOUNDATION_AL", "Foundation-Assisted Active Learning for Object Detection Annotation", "Zhang; Zumbrun; Lin; Lu", "arXiv preprint 2026-07-18", "https://arxiv.org/html/2607.16671v1", "HTML method III including dual-source geometry, diversity and box switching", "基础模型辅助双源几何与人工预标注已有直接近邻", "预印本，非极光验证；不能据此认定自动框正确"),
    ("RANDAUGMENT", "Randaugment: Practical Automated Data Augmentation With a Reduced Search Space", "Cubuk; Zoph; Shlens; Le", "CVPR Workshops 2020, pp. 702-703", "https://openaccess.thecvf.com/content_CVPRW_2020/html/w40/Cubuk_Randaugment_Practical_Automated_Data_Augmentation_With_a_Reduced_Search_Space_CVPRW_2020_paper.html", "CVF abstract and publication metadata", "受限增强搜索有先例", "通用增强不保证极光语义和可见性保持"),
    ("QWEN3VL", "Qwen3-VL Technical Report", "Qwen team", "arXiv 2025, v2", "https://arxiv.org/abs/2511.21631", "official report metadata; previous local source/config audit and main research report", "需区分视觉编码器、主及DeepStack接口和语言模型", "末层微调的具体收益与6GiB可行性仍待本地实验"),
]
ledger = []
for sid, title, authors, venue, url, read_scope, support, limit in sources:
    ledger.append({"id": sid, "title": title, "authors": authors, "venue": venue, "url": url, "sources": ["primary_author_or_publisher"], "cross_validated": False, "read_scope": read_scope, "supports": support, "does_not_establish": limit})
hybrid = {}
for filename in ["hybrid_active_learning.txt", "hybrid_cost_partial.txt"]:
    raw_bytes = (OUT / filename).read_bytes()
    raw = raw_bytes.decode("utf-16" if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    result = json.loads(raw[raw.index("{"):])
    hybrid[filename] = {"query": result.get("query"), "stats": result.get("stats"), "actual_cross_validated_records": len(result.get("cross_validated", [])), "note": "both engines invoked by default skill; AnySearch returned zero records; no dual-engine cross-validation claimed"}
save("literature_evidence_supplement.json", {"date": "2026-10-31", "discovery_engines": hybrid, "verified_primary_sources": ledger, "citation_scope": "Only the listed primary claims used; some candidates and broad discovery results were excluded. Search result timing labels not used as publication dates."})

report = OUT / "混合监督与自适应数据集_完整研究方案.md"
text = report.read_text(encoding="utf-8")
assert policy["proposed_pilot"]["max_total_effective_updates"] == 2 * 2 * 200
assert abs(sum(policy["adaptive_controller"]["initial_weights"]) - 1) < 1e-12
assert policy["generation"]["enabled_in_current_session"] is False
assert "Suggested" in policy["data_states"]
assert "先确定路线" in text and "部分标注图" in text
assert json.loads((OUT / "adaptive_policy_proposal.json").read_text(encoding="utf-8")) == policy
with (OUT / "实验矩阵_方案.csv").open(encoding="utf-8-sig", newline="") as stream:
    assert len(list(csv.DictReader(stream))) == 7
assert policy["task_eligibility"]["suggestion_as_gold"] is False
assert policy["task_eligibility"]["partial_full_list_with_eos"] is False
facts = json.loads((OUT / "readiness_facts.json").read_text(encoding="utf-8"))
assert facts["reason_source"]["actually_annotated_unique_images"] == 29
assert facts["reason_source"]["overlap_with_B_train_by_exact_sha"] == 29
assert sum(v["images"] for v in facts["historical_B"]["reference_prediction_count_joint"]) == 46
verification = {
    "status": "PASS_PLAN_DOCUMENT_CONSISTENCY_ONLY",
    "checks": ["proposal JSON and CSV parse", "eight-hundred-update proposed pilot arithmetic", "initial adaptive weights sum to one", "real-data generation explicitly disabled", "29 draft images joined by actual annotation image IDs, not all 321 manifest entries", "46 development records counted once", "unknown/partial label safeguards explicitly present"],
    "limitations": "Does not validate an implemented annotation controller, model training, semantic annotations or expected F1 gains.",
    "report_characters": len(text),
    "report_lines": len(text.splitlines()),
}
save("plan_verification.json", verification)

bindings = {}
for path in sorted(OUT.iterdir()):
    if path.is_file() and path.name != "completion_receipt.json":
        bindings[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
receipt = {
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "scope": "research plan supplement and read-only aggregate evidence; actual dataset not created",
    "status": "PLAN_DELIVERED_NOT_EXECUTED",
    "files": bindings,
    "new_model_forwards": 0,
    "new_optimizer_updates": 0,
    "real_annotation_changes": 0,
    "new_real_dataset_versions": 0,
    "training_automations_resumed": 0,
    "new_agents_or_chats": 0,
    "historical_sources_modified": False,
    "validation_scope": verification["status"],
}
save("completion_receipt.json", receipt)
print(json.dumps({"status": receipt["status"], "files_bound": len(bindings), "report_characters": len(text), "report_lines": len(text.splitlines()), "readiness": facts["reason_source"], "verification": verification["status"], "output": str(report)}, ensure_ascii=False, indent=2))
