"""Seal a research proposal; no actual model/data implementation or execution."""
from __future__ import annotations
import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPORT="定位优先_原理推演与创新候选_v6.md"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(name,value):
    with (HERE/name).open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write("\n")


def main():
    old=[]
    for directory in [HERE.parent,HERE.parent/"feasibility_v4",HERE.parent/"feasibility_v5"]:
        receipt_path=directory/"completion_receipt.json"
        receipt=json.loads(receipt_path.read_text(encoding="utf-8-sig"))
        for name,record in receipt["files"].items():
            expected=record["sha256"] if isinstance(record,dict) else record
            assert sha(directory/name)==expected, directory/name
        old.append({"directory":str(directory),"verified_bound_files":len(receipt["files"]),
                    "receipt_sha256":sha(receipt_path),"mismatches":0})
    source_manifest=json.loads((HERE/"source_binding.json").read_text(encoding="utf-8"))
    for name,expected in source_manifest["files"].items():
        assert sha(Path(name))==expected,name
    existing=json.loads((HERE/"existing_output_audit.json").read_text(encoding="utf-8"))
    mechanism=json.loads((HERE/"mechanism_checks.json").read_text(encoding="utf-8"))
    discovery=json.loads((HERE/"discovery_localization.txt").read_text(encoding="utf-8-sig"))
    text=(HERE/REPORT).read_text(encoding="utf-8")
    assert "2026-11-01" in text and "40%" in text
    assert existing["stages"]["1200"]["cap_hit"]==0
    assert existing["stages"]["1200"]["strict_parser_prediction_count_histogram"]=={"1":44,"2":2}
    assert mechanism["case_groups"]==11
    assert existing["visual_geometry"]["merged_spatial_tokens"]==196

    policy={
        "status":"V6_LOCALIZATION_FIRST_PROPOSAL_NOT_EXECUTED",
        "client_date":"2026-11-01",
        "scope":"read-only existing-output audit, principles, synthetic geometry and falsifiable model proposal",
        "core_product":["global discovered boxes","instance-linked visible facts","short plain-language reason","uncertainty"],
        "research_hypothesis":"observation-scope and supervision-eligibility aware action targets may improve geometry learning under partial aurora annotations",
        "novelty_proven":False,
        "main_path":["global_candidate_search","observe_bounded_context","predict_action","local_refinement_or_expand","explain_predicted_region"],
        "actions":["refine","expand_observation","candidate_unsupported","uncertain"],
        "crop_geometry":{
            "containment":"v=area(B intersect C)/area(B)",
            "bound":"any Bhat subset C has IoU(Bhat,B)<=v",
            "v_is_photometric_visibility":False,
            "v_less_than_target_IoU":"cannot meet threshold under in-crop output constraint; supervise expansion",
            "v_between_threshold_and_one":"threshold may be reachable, full-box reconstruction still needs more view",
            "v_equal_one":"geometrically expressible; identity and visibility still required",
            "GT_routing_provided_at_deployment":False,
            "unconstrained_extrapolation_satisfies_same_bound":False,
        },
        "supervision_eligibility":{
            "masks_from_approved_records_not_learned_self_confidence":True,
            "full_list_and_negative_domain_require_confirmed_completeness":True,
            "unmatched_on_partial_annotation_becomes_negative":False,
            "local_refinement_initially_requires":["confirmed_instance_identity","geometric_full_containment","confirmed_observability","eligible_label_version"],
            "unknown_can_remove_items_from_primary_evaluation":False,
            "candidate_rejection_is_whole_region_background":False,
        },
        "route_A_first":{
            "base":"Qwen short supervised tasks",
            "loss":"answer-only token CE for eligible global list, action, or local coordinate targets",
            "local_GIoU_is_directly_optimized":False,
            "global_test_receives_GT_count_box_point":False,
            "conditional_refiner_receives_image_generated_candidate":True,
            "initial_cross_view_consistency":"diagnostic only",
            "discrete_crop_decisions_claimed_differentiable":False,
            "new_region_runtime_ready":False,
        },
        "route_B_conditional":{
            "trigger":"geometry bottleneck remains after an effective audited sequence baseline",
            "continuous_box_head":True,
            "candidate_losses":["normalized_L1","one_minus_GIoU","set_matching_if_multiple_instances"],
            "local_geometry_training_mask_uses_predicted_rejection":False,
            "feature_probe_failure_proves_visual_information_absent":False,
            "introduced_together_with_visual_unfreeze_and_sampler":False,
        },
        "global_search":{
            "empty_only_trigger_initially_rejected_for_existing_B1200":"would trigger zero of 46 outputs",
            "proposal_count_equals_true_instance_count":False,
            "fixed_additional_region_coverage_is_comparator":True,
            "candidate_recall_measured_under_incomplete_GT":False,
            "action_router_automatically_guarantees_F1_gain":False,
            "NMS_may_remove_distinct_overlapping_instances":True,
        },
        "training_design":{
            "user_rotating_train_and_internal_check_sets_preserved":True,
            "global_discovery_present_from_start":True,
            "random_within_coverage_and_replay_buckets":True,
            "stage_check_history_exposure_disclosed":True,
            "curriculum_axis_candidate":"geometric_repairability_with_confirmed_observability",
            "task_curriculum_and_sample_release_schedule_are_separate_factors":True,
            "proposal_noise_checked_against_training_source_error_distribution":True,
            "development_or_test_errors_recycled_as_training_labels":False,
            "multiple_tasks_count_as_independent_images":False,
            "fixed_stage_and_global_budget_limits":True,
        },
        "comparison":{
            "first_three":["audited_global_SFT_baseline","ordinary_bounded_zoom_refinement","same_observation_budget_with_action_supervision"],
            "same_approved_data_for_all_arms":True,
            "oracle_crop_or_router_is_main_deployment_score":False,
            "primary_metrics":"complete fixed GT localization precision/recall/F1; fixed IoU and parser",
            "supplementary":"prespecified IoU curve, action errors, candidate coverage, conditional and end-to-end explanations",
            "cost_includes":["loading","all_global_and_local_forwards","action_checks","explanation_calls","supervision_generation","training","human_minutes"],
        },
        "claims_rejected":["14x14 is a hard coordinate quantization limit","changing numeric coordinate bins is first priority","160 tokens caused current multi-object undercount","all raw step0 outputs contain no candidate coordinates","ordinary zoom/refine is novel","same-teacher consistency certifies truth"],
        "execution":{
            "new_model_forwards":0,"new_real_optimizer_updates":0,"real_annotations_changed":0,
            "actual_images_cropped":0,"feature_cache_generated":False,"new_agents_or_chats":0,
            "paused_training_or_automations_resumed":0,"real_dataset_versions_generated":0,
        },
    }
    write_new("revised_policy_v6.json",policy)

    rows=[
        ("01","全局未发现","精修器无法修正池外实例","候选覆盖与多目标曝光","保留全局发现和有界区域覆盖","只条件精修改善不能称召回提高"),
        ("02","只出一个框","输出先验与部分列表EOS","数量分组与原始结束位置","合格零目标和多目标监督","max_tokens未触发则不以延长作为主修复"),
        ("03","裁剪丢边界","v小于目标IoU时局部达标不可能","训练GT与裁剪几何","扩大观察动作","不应在不可达样本强施完整框loss"),
        ("04","裁剪丢语义","几何包含不等于形态可见","盲核可见证据和上下文","保留上下文与unknown","局部观察无收益则不继续加zoom"),
        ("05","错误实例切换","近邻或最大亮度不等于同实例","确认身份的相邻例","条件指代与冲突动作","无身份依据不施跨视野一致性"),
        ("06","GT裁剪偏移","训练完美区域不代表真实预测域","受控偏框对比训练来源真实偏框","位置尺度扰动和可修复性分组","扰动失败分布不匹配则重新设计"),
        ("07","坐标单位","归一化与回原图可能失配","275任务及46输出往返已核","新crop仿射单独fixture","旧0.22px取整误差不优先解释大偏框"),
        ("08","格式变化","扁平四数被严格schema排除","原始回答形状与解析坐标","保持历史另作格式诊断","不将格式通过等同准确率提高"),
        ("09","拒绝全部","模型学q=0逃避定位loss","动作各类表现与评价覆盖","批准记录mask和独立动作监督","拒答不从主分母删除"),
        ("10","一致地错","常量框可满足跨视野一致","GT锚定与错图负控","先诊断后连续头受控loss","一致性单项不证明正确"),
        ("11","离散无梯度","文字argmax阻断直接几何回传","新梯度路径核验","路线A与B分离","未证梯度不称优化GIoU"),
        ("12","漏标负监督","未知目标被当背景或结束","完整性字段与来源","完整Gold路由试点","未匹配预测不自动标负"),
        ("13","加框伤precision","新匹配收益小于新增预测成本","完整GT下实际重匹配变化","同成本候选与校准对照","不靠大量候选保证F1"),
        ("14","重叠实例被去重","高IoU也可能是两个实例","确认相邻目标与NMS日志","集合及身份对照","不盲调NMS阈值"),
        ("15","重复没新信息","同表示异目标不可辨","局部观察和特征探针","先信息再解冻","探针失败不单独证明特征无信息"),
        ("16","新任务遗忘全局","条件精修与理由竞争","全局历史诊断与任务曝光","全局回放和任务分离","同数据普通训练为基线"),
        ("17","成本失控","局部观察和路由都要前向","全调用和活动预算","固定观察次数与候选上限","不把263MiB数组当实际峰值显存"),
        ("18","新颖性重叠","zoom/refine/反思/扰动已有近邻","原始文献与逐项消融","缩小到可修复性和监督资格联合","未经查尽与实测不宣称首创"),
    ]
    with (HERE/"训练风险与修复_18项.csv").open("x",encoding="utf-8-sig",newline="") as handle:
        writer=csv.writer(handle);writer.writerow(["ID","风险","原理","判别证据","修复","否定条件"]);writer.writerows(rows)
    sources=[
        ("TIDE","TIDE: A General Toolbox for Identifying Object Detection Errors",2020,"ECCV; author project","https://dbolya.com/tide/","author description and six error categories","错误分解，不在不完整GT上跑自动判错"),
        ("Pix2Seq","Pix2seq: A Language Modeling Framework for Object Detection",2022,"ICLR","https://arxiv.org/abs/2109.10852","original abstract and metadata","序列定位可行，不代表现有SFT已定位正确"),
        ("SAHI","Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection",2022,"ICIP","https://arxiv.org/abs/2202.06934","original abstract and metadata","切片已有依据，不直接外推极光F1"),
        ("DETR","End-to-End Object Detection with Transformers",2020,"ECCV","https://arxiv.org/abs/2005.12872","original abstract and metadata","集合预测匹配已有方法，完整负监督仍需合格GT"),
        ("D-FINE","D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement",2025,"ICLR2025; arXiv2024","https://arxiv.org/abs/2410.13842","original abstract and metadata plus official repository discovery","定位分布精化是近邻，未移植实现"),
        ("DN-DETR","DN-DETR: Accelerate DETR Training by Introducing Query DeNoising",2022,"CVPR; arXiv extended","https://arxiv.org/abs/2203.01305","original abstract and metadata","噪声框恢复已有方法，非新颖性本身"),
        ("RefineVG","RefineVG",None,"author repository; formal publication metadata not established this round","https://github.com/XiaowZhang00/RefineVG","author README method description from primary search/open","粗框放大重预测和GT扩展裁剪直接近邻"),
        ("ZoomEye","ZoomEye: Enhancing Multimodal LLMs with Human-Like Zooming Capabilities through Tree-Based Image Exploration",2025,"EMNLP2025; arXiv2024","https://arxiv.org/abs/2411.16044","original abstract and metadata","视觉观察树已有工作"),
        ("LookAgain","LookAgain: Closed-Loop GUI Grounding with Visually Grounded Reflection",2026,"arXiv preprint","https://arxiv.org/abs/2608.09723","original abstract and metadata","预测后检查和修正、SFT/GRPO已有近邻，任务不同"),
        ("LFPR","Where Grounding Accuracy Lives on the IoU Curve: Label-Free Inference-Time Boundary Refinement",2026,"arXiv preprint","https://arxiv.org/abs/2608.19553","original abstract and metadata","局部观察和几何守卫已有工作；不引用其增益作为本地结果"),
    ]
    ledger=[]
    for row in sources:
        record=dict(zip(["id","title","year","venue","url","read_depth","use_and_limit"],row))
        record["primary_source_verified"]=True
        record["claimed_full_paper_read_this_round"]=False
        record["dual_engine_cross_validated"]=False
        ledger.append(record)
    write_new("source_ledger.json",{
        "client_date":"2026-11-01","sources":ledger,
        "discovery":{"query":discovery["query"],"stats":discovery.get("stats"),
                     "counts":{k:len(discovery.get(k,[])) for k in ["cross_validated","openalex_only","anysearch_only"]},
                     "both_engines_requested":True,"raw_file":"discovery_localization.txt"},
        "novelty_exhaustively_established":False,
    })
    write_new("prior_integrity.json",{"packets":old,"bound_files_verified":sum(r["verified_bound_files"] for r in old),
                                       "old_102_read_sources_reverified":len(source_manifest["files"]),"mismatches":0})
    imports={}
    for path in HERE.glob("*.py"):
        tree=ast.parse(path.read_text(encoding="utf-8"))
        found=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):found.extend(a.name for a in node.names)
            if isinstance(node,ast.ImportFrom):found.append(node.module or "")
        assert not any(n.split(".")[0] in {"torch","transformers","numpy","PIL","cv2","sqlite3","subprocess"} for n in found)
        imports[path.name]=sorted(set(found))
    assert policy["route_A_first"]["local_GIoU_is_directly_optimized"] is False
    assert policy["crop_geometry"]["GT_routing_provided_at_deployment"] is False
    assert policy["supervision_eligibility"]["unmatched_on_partial_annotation_becomes_negative"] is False
    assert policy["route_A_first"]["initial_cross_view_consistency"]=="diagnostic only"
    write_new("verification.json",{
        "status":"PASS_RESEARCH_CONSISTENCY_AND_SOURCE_INTEGRITY_ONLY",
        "client_date":"2026-11-01","synthetic_mechanism_groups":mechanism["case_groups"],
        "real_prediction_records_read":92,"prior_read_only_sources_reverified":len(source_manifest["files"]),
        "risk_rows":len(rows),"primary_sources_used":len(sources),"report_characters":len(text),
        "script_imports":imports,"consistency_is_not_model_accuracy_acceptance":True,
        "localization_scores_on_real_incomplete_annotations_computed":False,
    })
    files={p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(HERE.iterdir()) if p.is_file() and p.name!="completion_receipt.json"}
    write_new("completion_receipt.json",{
        "status":"V6_PRINCIPLE_AND_LOCALIZATION_PROPOSAL_DELIVERED_NOT_TRAINED",
        "client_date":"2026-11-01","sealed_at_utc":datetime.now(timezone.utc).isoformat(),
        "primary_report":REPORT,"files":files,
        "synthetic_mechanism_groups":11,"risk_rows":len(rows),"primary_sources_used":len(sources),
        "old_packets_bound_files_unchanged":sum(r["verified_bound_files"] for r in old),
        "frozen_sources_read_only_and_unchanged":len(source_manifest["files"]),
        "new_model_forwards":0,"new_real_optimizer_updates":0,"actual_annotation_edits":0,
        "new_real_dataset_versions":0,"actual_images_cropped":0,"new_chats_or_agents":0,
        "resumed_training_or_automations":0,
    })
    print(json.dumps({"status":"PASS","files_bound":len(files),"synthetic_groups":11,
                      "risk_rows":len(rows),"primary_sources":len(sources),"old_packets_verified":sum(r["verified_bound_files"] for r in old),
                      "read_only_sources":len(source_manifest["files"]),"report_characters":len(text)},ensure_ascii=False))


if __name__=="__main__":
    main()
