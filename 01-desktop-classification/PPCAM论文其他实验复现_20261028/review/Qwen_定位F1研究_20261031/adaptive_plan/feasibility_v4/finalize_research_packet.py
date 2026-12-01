"""Finalize research proposal only; no model, data generator or launcher imports."""
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
OLD = OUT.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


methods = [
    ("X01", "测量学与区间分析", "容许范围与误差传播", "三锚点稳定关系，边界与可见性分离", "小规模试点", "少量位置范围确认；不搬完整标准评定", "https://www.nist.gov/pml/nist-technical-note-1297/nist-tn-1297-4-type-b-evaluation-standard-uncertainty", "官方Type B章节；自己的几何界独立推导", "工程容许集不等于95%置信区间"),
    ("X02", "医学影像", "多个合理标注／内在歧义", "保留多份边界与unknown；标准裁决框用于主评价", "保留记录，复杂模型后置", "重复标注与裁决时间", "https://proceedings.neurips.cc/paper_files/paper/2018/hash/473447ac58e1cd7e96172575f48dca3b-Abstract.html", "会议原始摘要与元数据；非本地复现", "多份标注不自动构成可靠概率分布"),
    ("X03", "生态调查", "双观察者的漏检意识", "无模型提示首扫＋少量重复观察", "小规模查漏试点", "复核少量图片；不对全库双标", "https://www.usgs.gov/software/dobserv", "USGS官方介绍及原论文档案入口", "用户与助手不假定统计独立；不估计虚构GT数"),
    ("X04", "实验设计与运筹学", "价值／成本与监督动作选择", "完整性、边界、形态三队列", "首版规则化采用", "记录实际分钟与错误来源", "https://arxiv.org/html/2503.06517v1", "ISO方法4.1-4.3及CVPR出版元数据", "泛化思想已有近邻；不声称估计了真实每样本F1收益"),
    ("X05", "控制工程", "滚动、约束、冻结与回退", "每轮只实施有限变更，版本门禁", "工程机制采用", "版本及审计成本", "https://www.sciencedirect.com/science/article/pii/S0005109899002149", "原作者综述摘要和引言", "只借工程机制，不称MPC实现或稳定性定理"),
    ("X06", "软件测试", "蜕变关系与测试放大", "合格变换后的坐标／依据检查", "首版采用有限配方", "生成及推理调用有界", "https://arxiv.org/html/1708.08559v2", "DeepTest方法3.4与摘要", "一致不是正确；变换必须保持本任务可见语义"),
    ("X07", "解释约束与因果诊断", "专家相关证据与负控", "无图、错图、相近亮度形态对照", "低成本诊断采用", "额外小批诊断调用", "https://ijcai.org/proceedings/2017/371", "原始出版页摘要和方法概述", "诊断不证明内部因果推理；不默认移植输入梯度训练"),
    ("X08", "选择性预测", "风险—覆盖率与拒绝选项", "支持／不支持／看不清进入复核", "规则原型采用", "人工复核负担必须计数", "https://proceedings.mlr.press/v97/geifman19a.html", "PMLR原文摘要与出版信息", "拒答不移除F1分母；非SelectiveNet网络复现"),
    ("X09", "统计风险控制", "共形校准及明确适用条件", "将来冻结模型后的候选风险校准", "后置", "独立校准事件与新损失定义", "https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html", "ICLR原文摘要与单调损失范围", "主动选择小C不自动可交换；目标检测F1未必单调"),
    ("X10", "多任务优化", "梯度冲突", "先框后解释，联合训练另作消融", "首版分阶段采用", "若测梯度需额外计算，先不引复杂算法", "https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html", "NeurIPS出版页和论文方法章节；附自建解析反例", "不是已经在本地检测到冲突，也不承诺PCGrad消除冲突"),
    ("X11", "调查抽样与缺失数据", "选择机制和未知域", "保留选择日志，随机覆盖，Partial任务限制", "首版采用", "来源字段和盲查时间", "https://arxiv.org/abs/1808.08755", "前序标签研究已核查的选择机制文献；本次为原理迁移", "无真实入选概率不能声称逆概率纠偏无偏"),
    ("X12", "曲线文字与管状结构", "局部中心线、方向和连接", "轻量弯折证据与可见路径", "锚点试点；完整图头后置", "点位确认；额外像素骨架成本暂缓", "https://arxiv.org/abs/1807.01544", "TextSnake原文摘要；clDice原文摘要另作近邻", "光学弧不是文字；连通不等于同一实例"),
]
fields = ["编号", "来源领域", "借用机制", "本项目改动", "决策", "额外成本", "原始依据", "阅读范围", "失效条件"]
with (OUT / "跨领域迁移_12类.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(methods)

policy = {
    "status": "REVISED_PROPOSAL_ONLY",
    "date": "2026-10-31",
    "supersedes_recommendation_in": "../adaptive_policy_proposal.json; retained as historical v3",
    "core_product": {"localization_boxes": True, "plain_language_explanation": True, "visible_evidence_link": True, "appropriate_uncertainty": True, "long_chain_of_thought_required": False, "evidence_ID_equals_internal_causal_faithfulness": False},
    "current_execution": {"training": False, "model_inference": False, "real_annotation_edits": False, "real_dataset_generation": False, "automation_resume": False},
    "initial_implementation": {"model": "fixed Qwen3-VL-4B and fixed language LoRA for first data comparisons", "localization": "single-image short box schema", "explanation": "separate single-region image task and bounded short output; use predicted regions at test time", "image_specific_ground_truth_evidence_in_test_prompt": False, "automatic_box_deletion_by_explanation": False, "joint_loss_initial": False, "B1200_runtime_ready_for_new_region_tasks": False},
    "data_semantics": {"global_exhaustive_lists_need_confirmed_coverage": True, "candidate_rejection_implies_entire_box_background": False, "assistant_or_model_suggestion_equals_gold": False, "reason29_are_independent_new_images": False, "relation_geometry_given_in_prompt_proves_image_understanding": False, "generated_views_count_as_independent_events": False},
    "cold_start_controller": {"learn_five_weights_from_12_images": False, "queues": ["completeness_and_instance_count", "confirmed_instance_boundary", "morphology_and_explanation"], "initial_random_budget_fraction_proposal": 0.5, "initial_guided_budget_fraction_proposal": 0.5, "ratios_claimed_optimal": False, "missing_or_constant_signal": "inactivate ranking and fall back to coverage", "compare_scores_with_incompatible_signal_availability": False, "signal_registry": ["source_model_and_checkpoint", "prompt_and_data_version", "applicable_domain", "created_at", "actual_cost", "missing_or_stale_status"]},
    "generation_levels": {"L0": "deterministic provenance and format checks", "L1": "assistant/model suggestions only", "L2": "validated tasks and transforms from eligible confirmed records", "L3": "pseudo-label self-training; initial OFF"},
    "stable_geometry_pilot": {"representation": "ordered triplets on confirmed visible paths", "input_uncertainty": "accepted positional radius epsilon, not automatic confidence interval", "bound": "asin(2*epsilon/l1)+asin(2*epsilon/l2), only l1,l2>2*epsilon", "stable_sign": "abs(phi)>bound and abs(phi)+bound<pi; otherwise unknown/split", "continuous_curvature_or_physical_vorticity_claim": False},
    "pilot_budget_revision": {"gpu_active_hour_cap_proposal": 4, "artifact_gib_cap_proposal": 2, "free_disk_gib_minimum": 20, "scope": "engineering feasibility, not promised complete fresh two-arm efficacy experiment", "includes_loading_eval_and_explanation_calls": True, "old_budget_reset_or_automatic_extension": False},
    "progressive_training_proposal": {"user_idea_included": True, "mode": "cumulative progressive training-pool release with warm optimizer state", "training_pool_100_illustration": [5, 10, 20, 40, 70, 100], "validation_and_test_enter_this_schedule": False, "stage_100_percent_training_accuracy_required": False, "expansion_triggers": ["planned stage coverage plus stabilization", "small-pool overfit signal", "stage budget reached"], "numerical_failure_action": "stop and diagnose", "reset_weights_or_optimizer_each_stage": False, "global_lr_budget_planned_across_stages": True, "peak_vram_reduction_promised": False, "total_training_time_reduction_promised": False, "first_comparison": "P0 full-pool minibatches versus P1 progressive schedule; fixed eligible dataset and task types", "outer_adaptive_annotation_changes_simultaneously": False},
    "negative_controls": ["no_image_or_wrong_image", "brightness_similar_morphology_different", "evidence_localization_perturbation", "plain_geometry_calculation_separate_from_image_relation_prediction"],
    "evaluation": {"fixed_complete_localization_GT": True, "natural_main_set_separate_from_challenge_set": True, "event_level_uncertainty_analysis": True, "three_seeds_prove_stability": False, "abstentions_excluded_from_denominator": False, "primary_fields": ["localization_F1", "visible_fact_correctness", "evidence_location_correspondence", "instance_and_relation_correctness", "plain_language_readability", "uncertainty_and_coverage"]},
    "novelty": "generic active sample/annotation-level selection and language explanations have prior art; stable observable aurora relations plus cost-controlled gains remain hypotheses",
}
save("revised_policy_v4.json", policy)

additional = [
    ("PLAIN_EXPLANATION", "Multimodal Explanations: Justifying Decisions and Pointing to the Evidence", "CVPR 2018", "https://openaccess.thecvf.com/content_cvpr_2018/html/Park_Multimodal_Explanations_Justifying_CVPR_2018_paper.html", "CVF abstract and metadata", "文字与指向证据互补；不等于本项目已实现"),
    ("GROUNDING", "Grounding Visual Explanations", "ECCV 2018", "https://arxiv.org/abs/1807.09685", "original indexed abstract and CVF publication metadata", "具体解释短语需有图像依据"),
    ("EVIL", "e-ViL: A Dataset and Benchmark for Natural Language Explanations in Vision-Language Tasks", "ICCV 2021", "https://arxiv.org/abs/2105.03761", "arXiv original abstract and metadata; earlier research report also reviewed", "解释需要独立评价，非流畅度等同真实依据"),
    ("CLDICE", "clDice -- A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation", "original arXiv and CVPR 2021 work", "https://arxiv.org/abs/2003.07311", "original abstract; no topology guarantee claimed for new system", "连通结构近邻；不自动给出极光实例数"),
    ("CDAL", "A Cross-Domain Benchmark for Active Learning", "NeurIPS 2024", "https://proceedings.neurips.cc/paper_files/paper/2024/hash/72de9826cfe582e175520f404eaad473-Abstract-Datasets_and_Benchmarks_Track.html", "publisher original abstract and metadata", "主动学习排序可随重复运行改变；三种子不是自动充分"),
    ("REALISTIC_AL", "Realistic Evaluation of Deep Active Learning for Image Classification and Semantic Segmentation", "IJCV 2025", "https://link.springer.com/article/10.1007/s11263-025-02372-z", "publisher full text including low-budget and random+SSL comparisons", "随机配同样半监督和增强须作为强对照；不能直接移植其性能数字"),
    ("ADAPTIVE_HOLDOUT", "Generalization in Adaptive Data Analysis and Holdout Reuse", "NeurIPS 2015", "https://papers.nips.cc/paper_files/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html", "publisher original abstract and scope", "重复适应开发结果会过拟合；未实现其保证算法"),
    ("PROGRESSIVE", "Efficient Progressive Sampling", "KDD 1999", "https://fosterprovost.com/publication/efficient-progressive-sampling/", "author publication page, original abstract and publication metadata; not its guarantee transferred to Qwen", "逐步样本量有先例，效率依赖日程和收敛条件"),
    ("CURRICULUM", "Curriculum Learning", "ICML 2009", "https://icml.cc/2009/papers/119.pdf", "original conference paper text introduction and abstract", "难度安排与只扩大随机子集不同"),
    ("SELFPACED", "Self-Paced Learning for Latent Variable Models", "NeurIPS 2010", "https://proceedings.neurips.cc/paper_files/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html", "publisher original abstract and metadata", "学习状态可用于课程选择；不是首轮直接实现其方法"),
    ("ADAPTIVE_ERM", "Efficient Nonconvex Empirical Risk Minimization via Adaptive Sample Size Methods", "AISTATS 2019", "https://proceedings.mlr.press/v89/mokhtari19a.html", "PMLR original abstract and assumptions scope", "非凸优化样本量研究不能无条件等同Qwen的效率保证"),
]
sources = [{"id": row[0], "domain": row[1], "url": row[6], "sources": ["verified_primary_author_or_publisher"], "cross_validated": False, "read_scope": row[7], "claim_limit": row[8]} for row in methods]
sources += [{"id": sid, "title": title, "venue": venue, "url": url, "sources": ["verified_primary_author_or_publisher"], "cross_validated": False, "read_scope": depth, "claim_limit": claim} for sid, title, venue, url, depth, claim in additional]
raw = (OUT / "hybrid_novelty_discovery.txt").read_bytes()
decoded = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
discovery = json.loads(decoded[decoded.index("{"):])
save("cross_domain_source_ledger.json", {"date": "2026-10-31", "discovery": {"query": discovery.get("query"), "stats": discovery.get("stats"), "note": "both default engines attempted; no dual-engine cross-validation claimed where none returned"}, "primary_source_entries": sources, "depth_note": "read_scope declared per entry; discovery and abstract reading are not claimed as full-paper review; previous source ledger retained separately"})

report = OUT / "可行性反推与跨领域改进方案_v4.md"
body = report.read_text(encoding="utf-8")
analytical = load(OUT / "analytical_counterexamples.json")
progressive = load(OUT / "progressive_schedule_analysis.json")
brainstorm = load(OUT / "brainstorm_summary.json")
with (OUT / "失败模式_60项.csv").open(encoding="utf-8-sig", newline="") as stream:
    assert len(list(csv.DictReader(stream))) == 60
with (OUT / "头脑风暴_30项取舍.csv").open(encoding="utf-8-sig", newline="") as stream:
    assert len(list(csv.DictReader(stream))) == 30
assert len(methods) == 12 and all(f"3.{i} " in body for i in range(1, 13))
assert "## 16." in body and "大白话" in body
assert progressive["status"] == "PASS_ANALYTICAL_ONLY"
assert policy["progressive_training_proposal"]["stage_100_percent_training_accuracy_required"] is False
assert not any(policy["current_execution"].values())
assert analytical["new_model_forwards"] == 0
runtime = load(OUT / "implementation_readiness.json")
assert hashlib.sha256(Path(runtime["source"]).read_bytes()).hexdigest() == runtime["sha256"]

old_receipt = load(OLD / "completion_receipt.json")
old_bad = [name for name, meta in old_receipt["files"].items() if hashlib.sha256((OLD / name).read_bytes()).hexdigest() != meta["sha256"]]
assert old_bad == []
verification = {"status": "PASS_RESEARCH_ARTIFACTS_ONLY", "old_v3_bound_files_unchanged": len(old_receipt["files"]), "v3_hash_mismatches": old_bad, "runtime_source_sha_unchanged": True, "risk_rows": 60, "idea_rows": 30, "cross_domain_rows": 12, "analytical_counterexamples": "passed CPU checks, not model validation", "progressive_schedule_counterexample": "2450 vs 1000 presentations and nonuniform cohort exposure verified", "real_data_or_GPU_run": False, "report_characters": len(body), "report_lines": len(body.splitlines()), "limitations": "No empirical feasibility benchmark, labeling agreement, F1 gain, explanation quality, memory benchmark or novelty certification obtained in this task."}
save("verification.json", verification)

bindings = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size} for path in sorted(OUT.iterdir()) if path.is_file() and path.name != "completion_receipt.json"}
save("completion_receipt.json", {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "status": "V4_RESEARCH_PLAN_DELIVERED_NOT_EXECUTED", "scope": "single-agent feasibility critique, cross-domain transfer design, plain-language explanation specification and progressive-training analysis", "files": bindings, "source_runtime_sha256": runtime["sha256"], "old_v3_unchanged": True, "new_model_forwards": 0, "new_optimizer_updates": 0, "actual_annotation_changes": 0, "new_real_dataset_versions": 0, "resumed_automations": 0, "new_chats_or_agents": 0, "research_validation_only": True})
print(json.dumps({"status": "V4_RESEARCH_PLAN_DELIVERED_NOT_EXECUTED", "bound_files": len(bindings), "report_characters": len(body), "risk_modes": brainstorm["failure_modes"], "ideas": brainstorm["ideas"], "cross_domains": len(methods), "primary_entries": len(sources), "old_v3_files_unchanged": verification["old_v3_bound_files_unchanged"], "output": str(report)}, ensure_ascii=False, indent=2))
