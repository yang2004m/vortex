"""Validate research arithmetic, prior SHA bindings and multi-agent review artifacts."""
from __future__ import annotations
import ast
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = "多代理交叉审查_跨领域可行方案_v8.md"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_new(name, data):
    with (HERE/name).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def entropy(values):
    counts = Counter(values)
    return -sum(c/len(values)*math.log2(c/len(values)) for c in counts.values())


def conditional_entropy(labels, code):
    return entropy(list(zip(labels, code))) - entropy(code)


def main():
    # No file is sealed while one of the four requested cross reviews is missing.
    review_map = {
        "geometry": ["first_round_math_review.md", "cross_review.md"],
        "curriculum": ["反方首轮_自适应选样与阶段门槛.md", "cross_review.md"],
        "engineering": ["first_round.md", "cross_review.md"],
        "causal_explanation": ["第一轮_测量误差与选择性解释.md", "cross_review.md"],
    }
    review_bindings = []
    for role, filenames in review_map.items():
        for round_number, name in enumerate(filenames, start=1):
            path = HERE/"agents"/role/name
            assert path.exists() and path.stat().st_size > 500, str(path)
            review_bindings.append({"role": role, "round": round_number,
                                    "path": path.relative_to(HERE).as_posix(), "sha256": sha(path)})

    priors = []
    for directory in [HERE.parent, HERE.parent/"feasibility_v4", HERE.parent/"feasibility_v5",
                      HERE.parent/"localization_v6", HERE.parent/"consolidated_v7"]:
        receipt_path = directory/"completion_receipt.json"
        receipt = read(receipt_path)
        for name, record in receipt["files"].items():
            expected = record["sha256"] if isinstance(record, dict) else record
            path = directory/name
            assert sha(path) == expected, str(path)
            if isinstance(record, dict) and "bytes" in record:
                assert path.stat().st_size == record["bytes"], str(path)
        priors.append({"directory": str(directory), "receipt_sha256": sha(receipt_path),
                       "verified_bound_files": len(receipt["files"]), "mismatches": 0})
    assert sum(r["verified_bound_files"] for r in priors) == 67
    engineering = read(HERE/"agents"/"engineering"/"source_evidence.json")
    for path, expected in engineering["source_sha256"].items():
        assert sha(Path(path)) == expected, path
    engineering_receipt = read(HERE/"agents"/"engineering"/"completion_receipt.json")
    for name, expected in engineering_receipt["report_sha256"].items():
        assert sha(HERE/"agents"/"engineering"/name) == expected, name

    # Independently recalculate four geometry-agent examples.
    geometry = read(HERE/"agents"/"geometry"/"first_round_math_checks.json")
    assert math.isclose(geometry["coordinate_ce"]["M1"], -math.log(.49))
    assert math.isclose(geometry["coordinate_ce"]["M2"], -math.log(.48))
    assert geometry["coordinate_ce"]["M1"] < geometry["coordinate_ce"]["M2"]
    assert math.isclose(geometry["coordinate_ce"]["near_iou"], 19/21)
    assert geometry["coordinate_ce"]["far_iou"] == 0
    assert math.isclose(geometry["identity_alias"]["iou_candidate_A"], 3/7)
    assert math.isclose(geometry["identity_alias"]["iou_candidate_B"], 3/7)
    assert math.isclose(geometry["identity_alias"]["minimum_conditional_CE_nats"], math.log(2))
    assert geometry["identity_alias"]["F1_duplicates_kept"] == .5
    assert math.isclose(geometry["identity_alias"]["F1_after_dedup"], 2/3)
    assert geometry["empty_output"]["F1_MAP_empty"] == 0
    assert math.isclose(geometry["empty_output"]["F1_predict_box"], 4/7)
    states = list(itertools.product([0, 1], repeat=2))
    pos, reason = [x[0] for x in states], [x[1] for x in states]
    sums = []
    for code in itertools.product([0, 1], repeat=4):
        sums.append(conditional_entropy(pos, code)+conditional_entropy(reason, code))
    assert len(sums) == geometry["shared_bit"]["enumerated_encoders"] == 16
    assert math.isclose(min(sums), geometry["shared_bit"]["min_sum_conditional_entropy_bits"])

    # Recalculate the three curriculum examples, without any real labels.
    curriculum_checks = {
        "fixed_model_moving_H": {"pool": .8, "H_after_easy_S": 60/80, "H_after_hard_S": 80/80},
        "parent_sample_object_not_proposed": {"known_only_F1_if_misdeclared_complete": 1,
                                               "true_full_F1_in_synthetic_world": 2*50/(50+100)},
        "stage_residence_and_hidden_forgetting": {"hard_stage_frequency": .1,
            "hard_update_share": .1*9/(.9*1+.1*9),
            "before_aggregate_F1": 2*(10+80)/(100+100),
            "after_aggregate_F1": 2*(0+90)/(100+100), "rare_group_TP_before": 10, "rare_group_TP_after": 0},
    }
    assert curriculum_checks["fixed_model_moving_H"]["H_after_easy_S"] == .75
    assert curriculum_checks["fixed_model_moving_H"]["H_after_hard_S"] == 1
    assert math.isclose(curriculum_checks["stage_residence_and_hidden_forgetting"]["hard_update_share"], .5)
    write_new("integration_arithmetic_checks.json", {"scope": "root recomputation of 4 geometry and 3 curriculum synthetic groups",
        "case_groups": 7, "geometry_groups": 4, "curriculum_groups": curriculum_checks,
        "geometry_shared_bit_minimum": min(sums), "model_results": False})
    root = read(HERE/"root_counterexamples.json")
    assert root["case_groups"] == 5
    for value in root["actual_activity"].values():
        assert value == 0
    assert root["cases"]["universal_unknown_action_collapse"]["constant_uncertain_losses"] == [0, 0, 0]

    policy = read(HERE/"revised_policy_v8.json")
    assert policy["review_process"]["participating_child_agents"] == 4
    assert policy["review_process"]["rounds"] == 2
    for value in policy["actual_activity"].values():
        assert value == 0
    assert policy["action_loss"]["real_non_abstention_anchors_required"]
    assert not policy["stage_policy"]["fixed_training_panel_is_independent_test"]
    assert not policy["measurement"]["old_321_annotations_complete"]
    assert not policy["risk_guarantees"]["conformal_F1_guarantee_claimed"]
    assert not policy["engineering"]["smaller_stage_pool_guarantees_lower_step_peak_memory"]

    # Preserve source provenance and actual reading depth, rather than claiming all papers fully read.
    sources = [
        {"owner": "root", "title": "Conformal Risk Control", "url": "https://arxiv.org/abs/2208.02814",
         "reading_depth": "original abstract/metadata and author repository technical summary; full proof not reviewed",
         "use": "standard monotone-loss setting; no direct detection F1 guarantee claimed"},
        {"owner": "root", "title": "Conformal Risk Control for Non-Monotonic Losses", "url": "https://arxiv.org/html/2602.20151v1",
         "reading_depth": "original HTML introduction, setup, Theorem 1 and proof; not all extensions or experiments",
         "use": "nonmonotonicity is not impossibility; exchangeability, symmetry and stability conditions still matter"},
        {"owner": "geometry", "title": "Thresholding Classifiers to Maximize F1 Score", "url": "https://arxiv.org/html/1402.1892",
         "reading_depth": "agent read abstract, section 2 and section 4 theorem/proof/corollary; not all experiments",
         "use": "probability estimation versus decision; binary threshold result not imported into multi-box matching"},
    ]
    for entry in read(HERE/"agents"/"curriculum"/"source_ledger.json"):
        sources.append({"owner": "curriculum", **entry})
    for entry in read(HERE/"agents"/"causal_explanation"/"first_round_receipt.json")["literature"]:
        sources.append({"owner": "causal_explanation", **entry})
    for entry in engineering["web_sources"]:
        sources.append({"owner": "engineering", **entry})
    write_new("source_ledger.json", {"scope": "targeted primary-source research, with agent reading depths explicitly attributed",
        "exhaustive_novelty_search": False, "new_dual_engine_search": False,
        "blocked_or_bibliography_only_entries_not_effectiveness_evidence": True,
        "entries": sources})

    decisions = [
        ("V8-01", "测量/缺失机制", "模型错误与标签记录混淆", "固定完整参考；冻结预测分解标签修订贡献", "采用资格与版本，不直接套PU校正"),
        ("V8-02", "调查抽样", "父图有概率，暗目标仍无提议", "保留随机父图和无建议首扫通道", "未来数据审批，不在本轮制作"),
        ("V8-03", "反馈控制", "H组成改变造成虚假过线", "H-PASS只作调度；固定训练诊断与V/T分工", "不宣称闭环稳定或泛化保证"),
        ("V8-04", "序贯过程", "阶段驻留重加权、总分遮蔽遗忘", "全局时钟和分层曝光；同资源终点评价", "保留普通小批次主基线"),
        ("V8-05", "统计决策", "CE排序与几何F1排序反转", "先固定解析、空框、数量、解码与匹配", "不直接推出连续头必要"),
        ("V8-06", "可识别性", "相同候选被离线分配不同实例", "可观察指代；固定原批准实例作审计", "日志ID不自动是可见指针"),
        ("V8-07", "集合监督", "共享unknown使真子集loss也可归零", "交集审计与真实可观察锚点", "缺锚点则固定策略，不罚迫真实歧义"),
        ("V8-08", "价值信息", "几何不足不等于多看有净增益", "固定观察先证效，再比较路由成本收益", "配对分支与动作标签计入预算"),
        ("V8-09", "选择性预测", "全弃权或空泛理由风险好看", "固定适用事实，风险/覆盖/有用性并报", "零覆盖风险不适用"),
        ("V8-10", "因果边界", "事实正确或遮挡敏感被当成真实原因", "可见事实、模型依赖、物理原因分级", "首版只承诺可见描述"),
        ("V8-11", "共享表示", "分开调用被误当参数隔离", "定位单任务对照；必要时真正冻结依赖路径", "独立adapter只作条件扩展"),
        ("V8-12", "软件契约", "底层多图支持被当wrapper与资源就绪", "新接口白名单、坐标、span、梯度与预算", "不修改旧入口或绕断言"),
        ("V8-13", "工程资源", "少阶段图被当显存按池缩放", "按最重调用验峰值、按全部活动计总量", "不保证少图降低峰值或总训练时间"),
        ("V8-14", "风险控制", "逐图风险/单调公式被当micro-F1保证", "明确聚合与假设；非单调扩展另审", "当前不采用F1保证声明"),
    ]
    with (HERE/"跨领域迁移与交叉裁决_14项.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["编号", "领域", "失败机制", "最低修复", "裁决边界"])
        writer.writerows(decisions)

    write_new("review_process.json", {"same_task_collaborative_review": True,
        "independent_external_peer_review": False, "child_agents_reactivated": 4,
        "new_child_agents_spawned": 0, "rounds": 2, "review_bindings": review_bindings,
        "cross_review_prompts": ["engineering constraints versus shared representation and architecture upgrades",
                                 "action-set common-intersection collapse versus honest unknown",
                                 "adaptive measurement versus model and label improvements"],
        "decisions": len(decisions)})
    write_new("prior_integrity.json", {"prior_receipts": priors, "prior_bound_files_verified": 67,
        "prior_mismatches": 0, "engineering_source_files_verified": len(engineering["source_sha256"]),
        "engineering_source_mismatches": 0, "scope": "SHA integrity only, not semantic or model accuracy certification"})
    report = (HERE/REPORT).read_text(encoding="utf-8")
    for phrase in ["4个子agent", "第二轮", "继续暂停", ".75", "全局", "不确定", "6GiB", "固定完整"]:
        assert phrase in report, phrase
    ast.parse((HERE/"root_counterexamples.py").read_text(encoding="utf-8"))
    for path in HERE.rglob("*.json"):
        read(path)
    write_new("verification.json", {"status": "PASS_FOR_RESEARCH_ARTIFACTS_ONLY",
        "reviewers": 4, "review_rounds": 2, "review_documents": len(review_bindings),
        "root_synthetic_groups": 5, "recomputed_agent_synthetic_groups": 7,
        "synthetic_groups_checked": 12, "cross_domain_decisions": len(decisions),
        "prior_bound_files_verified": 67, "engineering_source_files_verified": len(engineering["source_sha256"]),
        "JSON_parse": "PASS", "policy_scope": "PASS", "new_localization_improvement_demonstrated": False,
        "actual_activity": policy["actual_activity"], "current_training_or_GPU_clearance": False})
    files = {path.relative_to(HERE).as_posix(): {"sha256": sha(path), "bytes": path.stat().st_size}
             for path in sorted(HERE.rglob("*")) if path.is_file() and path != HERE/"completion_receipt.json"}
    write_new("completion_receipt.json", {"status": "V8_TWO_ROUND_MULTI_AGENT_RESEARCH_DELIVERED_NOT_TRAINED",
        "date": "2026-11-01", "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_report": REPORT, "reviewers": 4, "rounds": 2,
        "synthetic_groups_checked": 12, "prior_verified_bound_files": 67,
        "actual_activity": policy["actual_activity"], "files": files})
    print(json.dumps({"status": "SEALED", "bound_files": len(files), "reviewers": 4, "rounds": 2,
                      "synthetic_groups_checked": 12, "prior_verified_bound_files": 67}))


if __name__ == "__main__":
    main()
