"""L0：一对一匹配与定位指标（方案 §10.1、§15 fixture）。"""

import pytest

from src.metrics import (
    candidate_coverage,
    evaluate_localization,
    match_one_to_one,
    negative_image_false_detections,
    prf,
)


def test_perfect_match():
    m = match_one_to_one([(0, 0, 10, 10)], [(0, 0, 10, 10)])
    assert (m.tp, m.fp, m.fn) == (1, 0, 0)
    assert m.pairs[0][2] == pytest.approx(1.0)


def test_one_prediction_cannot_match_two_gts():
    # 预测同时与两个 GT 都过阈值，但一对一：只能 TP=1，另一个 GT 计 FN
    preds = [(0, 0, 10, 10)]
    gts = [(0, 0, 10, 10), (0, 0, 10, 9)]
    m = match_one_to_one(preds, gts, 0.5)
    assert (m.tp, m.fp, m.fn) == (1, 0, 1)


def test_two_predictions_one_gt_gives_fp():
    m = match_one_to_one([(0, 0, 10, 10), (0, 0, 10, 9)], [(0, 0, 10, 10)], 0.5)
    assert (m.tp, m.fp, m.fn) == (1, 1, 0)


def test_offset_prediction_counts_both_fp_and_fn():
    m = match_one_to_one([(100, 100, 110, 110)], [(0, 0, 10, 10)], 0.5)
    assert (m.tp, m.fp, m.fn) == (0, 1, 1)


def test_empty_prediction_counts_fn_only():
    m = match_one_to_one([], [(0, 0, 10, 10)], 0.5)
    assert (m.tp, m.fp, m.fn) == (0, 0, 1)


def test_iou_threshold_boundary_is_inclusive():
    # IoU 恰为 0.5，阈值 0.5 应匹配成功
    assert match_one_to_one([(0, 0, 10, 10)], [(0, 0, 10, 5)], 0.5).tp == 1
    assert match_one_to_one([(0, 0, 10, 10)], [(0, 0, 10, 5)], 0.5001).tp == 0


def test_prf_hand_computed():
    p, r, f = prf(tp=1, fp=1, fn=1)
    assert (p, r, f) == (pytest.approx(0.5), pytest.approx(0.5), pytest.approx(0.5))
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_evaluate_aggregates_four_image_kinds():
    # a: 命中 ; b: 纯负图误检 ; c: 漏检 ; d: 双空（TN，不计 TP）
    preds = {"a": [(0, 0, 10, 10)], "b": [(50, 50, 60, 60)]}
    gts = {"a": [(0, 0, 10, 10)], "c": [(0, 0, 10, 10)]}
    # 传完整图清单，d（无预测无 GT）才能计入 TN
    rep = evaluate_localization(preds, gts, 0.5, image_ids=["a", "b", "c", "d"])
    assert (rep.tp, rep.fp, rep.fn) == (1, 1, 1)
    assert rep.tn_images == 2               # b 与 d 都没有 GT
    assert rep.precision == pytest.approx(0.5)
    assert rep.recall == pytest.approx(0.5)
    assert rep.f1 == pytest.approx(0.5)
    assert rep.empty_output_rate == pytest.approx(0.5)   # c 与 d 空输出
    assert rep.negative_false_detection_rate == pytest.approx(0.5)  # b 误检 / 2 负图
    assert rep.mean_top1_iou == pytest.approx(1.0)


def test_negative_image_is_tn_never_tp():
    rep = evaluate_localization({"a": []}, {"a": []}, 0.5)
    assert rep.tp == 0
    assert rep.tn_images == 1
    assert rep.empty_output_rate == pytest.approx(1.0)


def test_coverage_reports_search_upper_bound():
    assert candidate_coverage([(0, 0, 10, 10)], [(0, 0, 10, 10)], 0.5) == 1.0
    assert candidate_coverage([(50, 50, 60, 60)], [(0, 0, 10, 10)], 0.5) == 0.0
    assert candidate_coverage([(0, 0, 10, 10)], [], 0.5) == 0.0


def test_negative_false_detection_count():
    preds = {"a": [(0, 0, 10, 10)], "b": [(0, 0, 10, 10)]}
    gts = {"a": [(0, 0, 10, 10)]}
    assert negative_image_false_detections(preds, gts) == 1
