"""Build proposal metadata and falsifiable decision tables, never a real dataset."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = "渐进混合监督_可行性推演与修订_v5.md"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name, value):
    with (HERE/name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def csv_new(name, headers, rows):
    with (HERE/name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    policy = {
        "status": "V5_RESEARCH_PROPOSAL_NOT_EXECUTED",
        "client_date": "2026-10-31",
        "supersedes_recommendation": "v4 section16 cumulative release is now a comparator, not the user's clarified core design",
        "user_clarified_design": {
            "stage_train_set": "re-sample a subset from the training pool each round",
            "stage_check_set": "re-sample from the same training pool excluding the current train set",
            "carry_weights": True,
            "repeat_old_images_allowed": True,
            "stage_size_increase_required_by_user": False,
            "numeric_sizes_and_thresholds_finalized": False,
        },
        "execution": {
            "model_forwards": 0, "real_optimizer_updates": 0,
            "real_annotation_edits": 0, "real_dataset_versions": 0,
            "resumed_training_or_automation": 0, "new_agents_or_chats": 0,
            "scope": "primary-source review, static prior-packet checks, scalar CPU constructions and proposal files",
        },
        "identities": {
            "stage_H_can_later_enter_training": True,
            "stage_H_is_independent_generalization_evaluation": False,
            "stage_H_records_training_history": ["never_trained_before", "trained_in_past_rounds"],
            "same_round_disjoint_required": True,
            "heldout_development_V_enters_training": False,
            "blind_test_T_enters_stage_feedback": False,
            "split_unit": "source frame/event groups with augmentation ancestry; calendar date alone is insufficient",
            "development_box_supervision_disclosed": True,
        },
        "recommended_sampler": {
            "preserve_randomness_within_buckets": True,
            "buckets": ["eligible_images_below_coverage_floor", "eligible_seen_images_for_replay"],
            "unseen_and_replay_quotas": "proposal values must be fixed after feasibility pilot; no claimed optimal ratio",
            "coverage_is_a_recorded_constraint_not_a_random_guarantee": True,
            "proposal_only_score_domain": "whole eligible candidate pool, including images with no model proposals",
            "ledger_fields": ["parent_image_id", "event_group", "task_type", "label_version", "selection_count", "completed_presentations", "presentations_in_effective_updates", "last_stage_seen", "visual_tokens", "supervised_tokens"],
        },
        "stage_controller": {
            "states": ["PASS", "ADVANCE_UNMET", "STOP_ERROR", "STOP_TOTAL_BUDGET"],
            "PASS": "coverage and prespecified quality conditions satisfied at scheduled checks",
            "ADVANCE_UNMET": "stage budget reached without passing; change sample or expand coverage, record failure to pass",
            "STOP_ERROR": "numerical/interface/format integrity failure; diagnose without automatic replay",
            "STOP_TOTAL_BUDGET": "save and stop at global cap; gate cannot extend budget",
            "wait_until_100_percent_training_accuracy": False,
            "checks_used_for_learning_or_control_are_final_test": False,
            "two_successive_passes_provide_statistical_guarantee": False,
            "optimizer_scaler_rng_and_global_lr_carry_for_unchanged_task_expansion": True,
            "label_semantics_changes_require_history_disclosure": True,
        },
        "metrics": {
            "primary_localization": "fixed complete GT, per-image one-to-one matching, precision/recall/F1 with prespecified IoU and parser",
            "partial_GT_supports_formal_global_F1_gate": False,
            "classification_accuracy_alone_is_sufficient_gate": False,
            "classification_derived_from_box_nonemptiness_is_independent_evidence": False,
            "stage_has_no_GT_and_no_predictions": "report non-evaluable localization under declared zero-division convention; do not auto-pass",
            "abstentions_invalid_or_truncated_outputs_removed_from_denominator": False,
            "explanations": ["conditional visible-fact correctness", "end-to-end instance explanation coverage", "evidence correspondence", "uncertainty", "readability", "not-generated count"],
        },
        "supervision": {
            "main_route": "mixed supervision when human training boxes are used",
            "pure_downstream_image_label_baseline_retained": True,
            "pretrained_Qwen_has_no_prior_localization_supervision_claim": False,
            "human_train_box_SFT_is_localization_supervision": True,
            "validation_boxes_in_training_loss": False,
            "pseudo_boxes_and_human_boxes_separate": True,
            "budget_fields": ["complete_training_images", "confirmed_partial_boxes", "reason_records", "development_boxes", "test_boxes", "actual_human_minutes", "independent_events", "pseudo_labels"],
        },
        "task_eligibility": {
            "complete_confirmed": ["global_exhaustive_box_list", "count", "eligible_full_GT_evaluation"],
            "partial_confirmed": ["known_instance_visible_facts", "reliable_positive_image_label_if_available"],
            "partial_prohibited_initially": ["exhaustive_global_box_list", "unknown_as_background", "unmatched_prediction_as_FP"],
            "negative_scope": "candidate rejection, reviewed empty domain and entire-image absence remain distinct",
            "dropping_EOS_is_proven_partial_set_likelihood": False,
            "differentiable_partial_set_marginalization_implemented": False,
        },
        "first_model": {
            "localization": "audited short coordinate SFT baseline",
            "explanation": "separate bounded predicted-region call; no GT box in global discovery evaluation",
            "automatic_box_deletion_or_replacement_by_reason": False,
            "independent_classification_head_added": False,
            "task_mean_normalization": "explicit task sampling and coefficients; no assumed gradient balance",
            "decoded_argmax_geometry_loss_is_differentiable": False,
            "continuous_box_head_initial": False,
            "full_visual_unfreezing_initial": False,
            "initial_code_ready_for_new_region_tasks": False,
        },
        "label_hypothesis": {
            "fields": ["instance_unit", "confirmed_box", "evidence_location", "visible_claim", "support_status_or_unknown", "applicable_domain", "optional_human_accepted_boundary_set", "provenance"],
            "all_images_need_full_skeleton": False,
            "boundary_sets_are_confidence_intervals": False,
            "S_shape_is_universal_definition": False,
            "novelty_or_gain_proven": False,
        },
        "cross_modal": {
            "introduced_with_stage_controller_in_first_comparison": False,
            "positive_cosine_consistency_alone_certifies_correctness": False,
            "constant_InfoNCE_is_zero_loss": False,
            "same_teacher_agreement_is_independent_verification": False,
            "unknown_pairs_forced_negative": False,
            "conditional_instance_and_semantic_relation_are_distinct": True,
        },
        "data_generation": {
            "initial_levels": ["deterministic checks", "review suggestions", "eligible confirmed-parent task derivatives"],
            "synthetic_views_count_as_independent_events": False,
            "assistant_draft_becomes_Gold_without_confirmation": False,
            "pseudo_label_self_training_initial": False,
        },
        "comparison": {
            "first": "ordinary minibatches vs the stage policy under fixed model, labels, source splits and declared cost accounting",
            "next_if_needed": "literal uniform stage draws vs explicit coverage/replay buckets",
            "conditional_trace_replay_equals_independent_controller_trial": False,
            "same_image_presentations_tokens_and_wall_time_all_asserted_equal_without_measurement": False,
            "efficacy_or_forgetting_prevention_guaranteed": False,
        },
        "budget": {
            "actual_gpu_budget_started": False,
            "future_v4_engineering_cap_proposal_hours": 4,
            "future_v4_engineering_artifact_cap_proposal_GiB": 2,
            "free_disk_floor_GiB": 20,
            "full_research_matrix_fits_cap_claim": False,
            "paused_old_experiments_resumed": False,
        },
    }
    write_new("revised_policy_v5.json", policy)

    # Each row contains a mechanism, an observable discriminator, a correction,
    # and evidence that would invalidate the proposed mechanism or correction.
    rows = [
        ("01", "随机覆盖", "纯随机复习漏掉未选图", "逐图训练呈现账本", "覆盖配额内随机加旧图复习", "等预算下无覆盖或质量收益则简化", "coverage"),
        ("02", "重复暴露", "少数图远多于其他图", "每父图有效呈现分布", "曝光上限与最低覆盖分开", "等多重集后差异消失则收益归于样本权重", "exposure"),
        ("03", "阶段检查", "同轮不重叠却历史已训练", "H的历史曝光", "未见与历史已见分列", "仅已见提高不能主张泛化", "history"),
        ("04", "阶段检查", "继承权重轮换划分冒充交叉验证", "每次模型训练祖先", "仅称训练内诊断", "无独立T则不报告新事件增益", "evaluation"),
        ("05", "阶段门槛", "类别不平衡使accuracy轻易达标", "正负召回和机械基线", "分类及定位分开", "超过简单基线不足则查监督", "metric"),
        ("06", "阶段门槛", "小H的F1一框大跳", "GT与预测及匹配计数", "有界检查并记录分母", "门槛排序不稳则不细调阈值", "metric"),
        ("07", "阶段门槛", "不断抽检直到幸运过线", "检查次数和全部失败历史", "预设频率与总上限", "只在选中的一次提高不支持成效", "adaptivity"),
        ("08", "阶段门槛", "困难或定义冲突使永远不过线", "loss与检查分数及标签分歧", "ADVANCE_UNMET或STOP_ERROR", "单纯延长仍无改善则查定义", "control"),
        ("09", "学习状态", "每阶段重置LR掩盖日程因素", "完整优化器与LR轨迹", "全局连续状态", "仅重启带来增益则单独归因", "optimizer"),
        ("10", "学习状态", "旧图回放也可能梯度冲突", "固定旧任务诊断与新任务质量", "任务配比及接口分离对照", "未测遗忘不得宣称防遗忘", "replay"),
        ("11", "学习状态", "修标签后忘记旧标签已训练", "标签版本到训练祖先", "从共同点比较并保留历史", "仅续训改善不能当fresh证明", "provenance"),
        ("12", "漏标", "未知位置被当背景", "全图完整性及目标可见域", "按监督资格路由", "完整Gold对照无差异则缩小机制结论", "partial"),
        ("13", "漏标", "部分框列表教模型提前结束", "答案列表及EOS监督", "Partial不作全图穷尽目标", "仅删EOS无独立证据则不称已修复", "partial"),
        ("14", "监督名称", "用人工框却仍称纯图像级弱监督", "每项训练与开发信息来源", "混合监督并计框预算", "比较信息量不等则不归因模型优越", "supervision"),
        ("15", "框几何", "NLL下降不代表边界改善", "固定GT几何误差和原始输出", "先SFT再独立框头对照", "几何瓶颈不成立则不加头", "loss"),
        ("16", "框几何", "离散坐标算GIoU却无梯度路径", "静态图及未来真实参数梯度", "需要可微坐标路径", "未证明路径不宣称几何训练已实现", "implementation"),
        ("17", "多任务", "长理由压过短框token", "任务采样量和监督token", "分任务规范化且先分离", "定位无损失则不加梯度手术", "loss"),
        ("18", "标签", "单精确边界强迫拟合歧义", "盲复标的边界差异", "仅争议例试点认可容许集合", "成本大或无价值则回退普通框", "label"),
        ("19", "标签", "容许域过宽让错误免罚", "集合宽度与独立裁决", "人工接受与几何上限", "集合随模型扩大则该评价无效", "label"),
        ("20", "标签", "标准S型筛选改变任务分布", "自然集与挑战集组成", "冻结定义并分列典型集", "只典型集上涨不支持自然增益", "scope"),
        ("21", "解释", "GT裁剪好而预测区域失败", "条件解释与端到端覆盖", "预测区域评价加确认偏框任务", "仅GT条件提高不能主张端到端", "explanation"),
        ("22", "解释", "语言模板或软概念泄漏", "错图无图及事实对应负控", "可审查事实与原图分支", "文本流畅但事实不变则拒绝解释增益", "explanation"),
        ("23", "解释", "解释器误删真框", "删框前后最大匹配变化", "首版不改框", "未单独测候选召回则不开自动删除", "explanation"),
        ("24", "跨模态", "正对一致性常量解", "表示区分和负对结构", "确认区域配对与对照目标", "只一致不区分则不加该loss", "cross_modal"),
        ("25", "跨模态", "同义理由互作错误负对", "配对的语义与实例关系", "多正关系需确认未知不强判", "错误负对多则先整理配对", "cross_modal"),
        ("26", "自适应", "只选已有候选使漏检无查询机会", "无候选图片的入选概率", "完整候选池随机覆盖", "若全覆盖收益为零则简化策略", "selection"),
        ("27", "自适应", "难图未必可修复", "裁决率与实际人工分钟", "选动作并允许unknown", "只耗时无可靠新信息则退回覆盖", "cost"),
        ("28", "生成", "派生任务数当作独立新图", "父图与事件关系", "分别计独立事件和任务", "无新事件不宣称样本量同倍增长", "generation"),
        ("29", "预算", "验证理由伪标签调用被当免费", "全前向与活动时间账本", "总体成本主比较", "仅额外算力提高则不宣称高效", "cost"),
        ("30", "工程", "旧global接口被当成区域方案就绪", "已签静态约束及新接口检查", "新工作区逐项核接口", "未有真实检查不宣称可直接训练", "readiness"),
    ]
    assert len(rows) == 30 and len({r[0] for r in rows}) == 30
    csv_new("问题与修正_30项.csv", ["ID", "问题域", "机制假设", "可观察证据", "修正方案", "否定或回退条件", "tag"], rows)

    experiments = [
        ("F0", "定义与新接口", "完整性及任务资格与短输出", "现有定义", "标注一致性耗时接口正确性", "无GPU执行授权；未来单独检查", "失败先修定义不加模型"),
        ("F1", "普通小批次", "全合格池开放的基线", "固定Qwen与初态与标签及来源", "固定GT定位与解释及成本", "未来统一预算预注册", "基本可学习性未过不推进模块"),
        ("F2", "用户原始随机阶段", "重新抽S与H并继承状态", "同F1的信息和总体成本口径", "覆盖曝光与定位及分类", "阶段和总预算有界", "未见图无增益则不主张泛化"),
        ("F3", "覆盖加复习版本", "桶内随机与覆盖配额", "同F2并公开配额", "同成本策略整体增量", "不称单一部件已归因", "无增量保留简单F1或F2"),
        ("F3_order", "条件轨迹重排", "复用已给定多重集打乱次序", "相同训练呈现任务多重集", "固定轨迹下次序效应", "不是独立主动选样试验", "差异消失则先查曝光权重"),
        ("F4", "事实与短理由", "自由理由对比可见事实标签", "同标注成本与实际预测区域", "端到端解释覆盖及定位", "不同时解冻视觉", "复杂标签无价值则回退"),
        ("F5", "模型适配或对齐", "一次改变一个适配范围或loss", "数据与日程及解析固定", "跨事件增量及资源", "有界工程实测后才定预算", "无增量不增加复杂模块"),
    ]
    csv_new("experiment_matrix.csv", ["ID", "比较", "主要改变", "固定条件", "主要证据", "限制", "回退"], experiments)

    sources = [
        ("WSOL2020", "Evaluating Weakly Supervised Object Localization Methods Right", "Junsuk Choe; Seong Joon Oh; Seungho Lee; Sanghyuk Chun; Zeynep Akata; Hyunjung Shim", 2020, "CVPR", "https://arxiv.org/abs/2001.07437", "original abstract and metadata", "少量框开发监督必须披露，不能由无梯度推断完全无定位信息"),
        ("CURRICULA2021", "When Do Curricula Work?", "Xiaoxia Wu; Ethan Dyer; Behnam Neyshabur", 2021, "ICLR", "https://arxiv.org/abs/2012.03107", "original abstract and metadata; OpenReview forum inaccessible this round", "比较动态样本量与次序；不支持普遍优于随机的承诺"),
        ("BRL2020", "Solving Missing-Annotation Object Detection with Background Recalibration Loss", "Han Zhang; Fangyi Chen; Zhiqiang Shen; Qiqi Hao; Chenchen Zhu; Marios Savvides", 2020, "ICASSP", "https://arxiv.org/abs/2002.05274", "original abstract and metadata", "漏标背景损失有直接近邻；不直接移植到自回归Qwen"),
        ("HOLDOUT2015", "Generalization in Adaptive Data Analysis and Holdout Reuse", "Cynthia Dwork; Vitaly Feldman; Moritz Hardt; Toni Pitassi; Omer Reingold; Aaron Roth", 2015, "NeurIPS 28", "https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html", "conference abstract and metadata", "反复适应开发集有风险；当前未实现其专门算法"),
        ("CBM2020", "Concept Bottleneck Models", "Pang Wei Koh; Thao Nguyen; Yew Siang Tang; Stephen Mussmann; Emma Pierson; Been Kim; Percy Liang", 2020, "ICML PMLR119:5338-5348", "https://proceedings.mlr.press/v119/koh20a.html", "official proceedings abstract and metadata", "概念中间层与干预有先行研究；不把加概念说成首次"),
        ("CONCEPT_LEAK2021", "Promises and Pitfalls of Black-Box Concept Learning Models", "Anita Mahinpei; Justin Clark; Isaac Lage; Finale Doshi-Velez; Weiwei Pan", 2021, "arXiv; workshop context not claimed as ICML main conference", "https://arxiv.org/abs/2106.13314", "original abstract and metadata", "概念表示可能携带超出语义的信息；解释不自动忠实"),
        ("CLIP2021", "Learning Transferable Visual Models From Natural Language Supervision", "Alec Radford and coauthors", 2021, "ICML PMLR139:8748-8763", "https://proceedings.mlr.press/v139/radford21a.html", "official proceedings abstract and metadata", "图文配对的依据；不从其大规模结果推断极光F1"),
        ("GIoU2019", "Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression", "Hamid Rezatofighi; Nathan Tsoi; JunYoung Gwak; Amir Sadeghian; Ian Reid; Silvio Savarese", 2019, "CVPR", "https://giou.stanford.edu/", "author technical page incl formulas and loss explanation", "连续框几何损失；不是离散文字argmax后自动可微"),
    ]
    source_rows = [dict(zip(["id", "title", "authors", "year", "venue", "url", "read_depth", "use_and_limit"], row)) for row in sources]
    for row in source_rows:
        row["primary_source_opened"] = True
        row["dual_engine_cross_validated"] = False
        row["discovery_vs_primary_verification_distinct"] = True
    write_new("source_ledger.json", {
        "client_date": "2026-10-31", "entries": source_rows,
        "new_primary_pages_verified": len(source_rows),
        "claim_all_papers_read_in_full": False,
        "same_query_dual_engine_matches": 0,
        "SEIC": {"this_round": "prior local analysis note read, original PDF not reread",
                 "note": "../../SEIC对Qwen的具体启发.md",
                 "prior_full_read_claim_is_historical_not_this_round": True},
        "mathematical_constructions": "author's synthetic examples; not attributed as literature experiments",
    })

    facts_path = HERE.parents[1]/"verified_local_facts.json"
    facts = json.loads(facts_path.read_text(encoding="utf-8-sig"))
    nominal = facts["B_training_dataset"]
    source_note = HERE.parents[1]/"SEIC对Qwen的具体启发.md"
    runtime_audit = HERE.parent/"feasibility_v4"/"implementation_readiness.json"
    write_new("local_traceability.json", {
        "source_snapshot_only_no_raw_annotations_read_this_round": True,
        "facts": {"path": str(facts_path), "sha256": digest(facts_path)},
        "nominal_training_images": nominal["images"],
        "nominal_negative_records": nominal["negative_images"],
        "always_positive_accuracy_under_nominal_labels": (nominal["images"]-nominal["negative_images"])/nominal["images"],
        "is_new_model_result": False,
        "annotation_exhaustiveness_confirmed_by_this_calculation": False,
        "SEIC_prior_note": {"path": str(source_note), "sha256": digest(source_note)},
        "inherited_static_audit": {"path": str(runtime_audit), "sha256": digest(runtime_audit)},
    })

    # Semantic checks on the proposal, not tests of ML efficacy.
    assert policy["identities"]["stage_H_can_later_enter_training"]
    assert not policy["identities"]["stage_H_is_independent_generalization_evaluation"]
    assert not policy["supervision"]["validation_boxes_in_training_loss"]
    assert not policy["metrics"]["partial_GT_supports_formal_global_F1_gate"]
    assert not policy["first_model"]["decoded_argmax_geometry_loss_is_differentiable"]
    assert not policy["budget"]["actual_gpu_budget_started"]
    script_imports = {}
    for path in HERE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
        assert not any(name.split(".")[0] in {"torch", "transformers", "numpy", "PIL", "cv2", "sqlite3", "subprocess"} for name in names)
        script_imports[path.name] = sorted(set(names))
    checks = json.loads((HERE/"analytical_checks.json").read_text(encoding="utf-8"))
    rotating = json.loads((HERE/"rotating_stage_checks.json").read_text(encoding="utf-8"))
    report_text = (HERE/REPORT).read_text(encoding="utf-8")
    assert "逐轮重新抽样" in report_text and "35.85" in report_text
    assert "18组" in report_text
    count = checks["case_count"] + len(rotating["cases"])
    assert count == 18
    write_new("verification.json", {
        "status": "PASS_RESEARCH_PACKET_CONSISTENCY_ONLY",
        "synthetic_case_groups": count, "decision_rows": len(rows),
        "experiment_rows": len(experiments), "primary_sources": len(sources),
        "user_clarified_rotating_stage_method_preserved": True,
        "report_characters": len(report_text),
        "script_import_audit": script_imports,
        "source_bindings_and_prior_receipts": "prior_packet_integrity.json",
        "no_claimed_model_F1_gain_or_statistical_guarantee": True,
        "research_consistency_is_not_model_accuracy_acceptance": True,
    })
    files = {}
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name != "completion_receipt.json":
            files[path.name] = {"sha256": digest(path), "bytes": path.stat().st_size}
    write_new("completion_receipt.json", {
        "status": "V5_FEASIBILITY_RESEARCH_DELIVERED_NOT_EXECUTED",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "client_date": "2026-10-31", "primary_report": REPORT,
        "files": files, "synthetic_case_groups": count,
        "decision_rows": len(rows), "primary_sources": len(sources),
        "old_v3_v4_bound_files_unchanged": 26,
        "new_model_forwards": 0, "new_real_optimizer_updates": 0,
        "actual_annotation_edits": 0, "new_real_dataset_versions": 0,
        "resumed_automations_or_training": 0, "new_chats_or_agents": 0,
        "research_only_cpu_scalar_checks": True,
    })
    print(json.dumps({"status": "PASS", "files_bound": len(files),
                      "synthetic_case_groups": count, "decision_rows": len(rows),
                      "primary_sources": len(sources), "report_characters": len(report_text),
                      "nominal_all_positive_baseline": (nominal["images"]-nominal["negative_images"])/nominal["images"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
