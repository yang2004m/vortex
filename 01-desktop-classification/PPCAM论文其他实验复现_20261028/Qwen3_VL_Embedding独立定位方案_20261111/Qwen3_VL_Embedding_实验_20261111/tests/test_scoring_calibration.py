"""L0：归一化、组分、解码与阈值校准（方案 §7、§8）。"""

import json

import numpy as np
import pytest

from src.calibration import CalibItem, CalibrationError, calibrate, percentile_thresholds
from src.scoring import (
    EmbeddingError,
    decode_single_box,
    group_scores,
    l2_normalize_fp32,
    morphology_scores,
)


def test_l2_normalize_hand_computed():
    out = l2_normalize_fp32(np.array([[3.0, 4.0]], dtype=np.float32))
    assert out == pytest.approx(np.array([[0.6, 0.8]], dtype=np.float32))
    assert np.linalg.norm(out[0]) == pytest.approx(1.0)


def test_l2_normalize_rejects_zero_and_nan():
    with pytest.raises(EmbeddingError):
        l2_normalize_fp32(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(EmbeddingError):
        l2_normalize_fp32(np.array([[np.nan, 1.0]], dtype=np.float32))


def test_group_scores_is_mean_of_inner_products():
    region = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    group = {"g": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
    s = group_scores(region, group)["g"]
    # 第 0 行 sims=[1,0] 均值 0.5；第 1 行 sims=[0,1] 均值 0.5
    assert s == pytest.approx(np.array([0.5, 0.5], dtype=np.float32))


def test_group_scores_uses_mean_not_sum():
    region = np.array([[1.0, 0.0]], dtype=np.float32)
    one = group_scores(region, {"g": np.array([[1.0, 0.0]], dtype=np.float32)})["g"]
    two = group_scores(
        region, {"g": np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)}
    )["g"]
    assert one[0] == pytest.approx(1.0)
    assert two[0] == pytest.approx(1.0)  # 平均，不随句数放大


def test_morphology_scores_hand_computed():
    s_g = {
        "S": np.array([0.5, 0.2]),
        "ARC": np.array([0.1, 0.9]),
    }
    a, d, m = morphology_scores(s_g, ["S"], ["ARC"])
    assert a == pytest.approx(np.array([0.5, 0.2]))
    assert d == pytest.approx(np.array([0.1, 0.9]))
    assert m == pytest.approx(np.array([0.4, -0.7]))


def test_morphology_scores_max_over_multiple_target_groups():
    s_g = {"S": np.array([0.5]), "CURL": np.array([0.7]), "ARC": np.array([0.2])}
    a, _, _ = morphology_scores(s_g, ["S", "CURL"], ["ARC"])
    assert a[0] == pytest.approx(0.7)


def test_decode_accepts_when_both_thresholds_pass():
    a = np.array([0.9, 0.5])
    m = np.array([0.3, 0.8])
    dec = decode_single_box(a, m, ["c0000", "c0001"], [(0, 0, 10, 10), (5, 5, 15, 15)], 0.4, 0.5)
    assert dec.accepted is True
    assert dec.candidate_id == "c0001"
    assert dec.box == (5, 5, 15, 15)
    assert dec.reason == "ok"


def test_decode_returns_null_when_tau_a_fails():
    a = np.array([0.9, 0.5])
    m = np.array([0.3, 0.8])
    dec = decode_single_box(a, m, ["c0000", "c0001"], [(0, 0, 10, 10), (5, 5, 15, 15)], 0.6, 0.5)
    assert dec.accepted is False
    assert dec.box is None
    assert dec.reason == "below_tau_a"
    # 强制框仍单独保存，不得代替正式空输出
    assert dec.forced_top1_box == (5, 5, 15, 15)


def test_decode_returns_null_when_tau_m_fails():
    a = np.array([0.9])
    m = np.array([0.1])
    dec = decode_single_box(a, m, ["c0000"], [(0, 0, 10, 10)], 0.5, 0.5)
    assert dec.accepted is False
    assert dec.reason == "below_tau_m"


def test_decode_tie_goes_to_smaller_candidate_index():
    a = np.array([0.9, 0.9])
    m = np.array([0.5, 0.5])
    dec = decode_single_box(a, m, ["c0000", "c0001"], [(0, 0, 10, 10), (0, 0, 20, 20)], 0.5, 0.5)
    assert dec.candidate_id == "c0000"


def test_decode_rejects_inconsistent_lengths():
    with pytest.raises(ValueError):
        decode_single_box(np.array([0.5]), np.array([0.5]), ["c0", "c1"], [(0, 0, 1, 1)], 0.0, 0.0)


def test_percentile_thresholds_dedupe_and_sort():
    vals = [0.0, 0.0, 0.0, 1.0]
    out = percentile_thresholds(vals, (0, 50, 100))
    assert out == sorted(set(out))
    assert out[0] == pytest.approx(0.0)
    assert out[-1] == pytest.approx(1.0)


def test_percentile_thresholds_reject_empty():
    with pytest.raises(CalibrationError):
        percentile_thresholds([])


def test_group_score_equals_dot_with_unnormalized_mean_text():
    # revise/001 第 2 条：先平均文本向量再点积是允许的加速，但平均后不得再归一化
    region = np.array([[0.6, 0.8]], dtype=np.float32)
    texts = np.array([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
    mean_sim = group_scores(region, {"g": texts})["g"][0]

    mean_vec = texts.mean(axis=0)
    assert mean_sim == pytest.approx(float(region[0] @ mean_vec), rel=1e-6)

    renormed = mean_vec / np.linalg.norm(mean_vec)
    assert float(region[0] @ renormed) != pytest.approx(float(mean_sim), rel=1e-6)


def test_decode_uses_argmax_then_threshold_not_filter_then_pick():
    # revise/001 第 3 条：两种顺序结果不同，必须按方案 §8.2 的 argmax-first
    a = np.array([0.20, 0.90])
    m = np.array([0.90, 0.50])
    dec = decode_single_box(a, m, ["c0000", "c0001"], [(0, 0, 10, 10), (0, 0, 20, 20)], 0.50, 0.50)
    assert dec.accepted is False
    assert dec.box is None
    assert dec.forced_top1_index == 0          # 全局 m 最大者是 c0000

    survivors = [i for i in range(2) if a[i] >= 0.50 and m[i] >= 0.50]
    assert survivors == [1]                    # 先过滤再挑会输出 c0001


def test_morphology_scores_without_distractors_is_nan_not_inf():
    # revise/002 第 2 条：Z1 没有干扰组，差分未定义 -> NaN，不能是 +inf
    s_g = {"S": np.array([0.5, 0.2])}
    a, d, m = morphology_scores(s_g, ["S"], [])
    assert a == pytest.approx(np.array([0.5, 0.2]))
    assert np.all(np.isnan(d))
    assert np.all(np.isnan(m))


def test_z1_decode_ranks_by_target_score_only():
    a = np.array([0.30, 0.80, 0.60])
    m = np.full(3, np.nan)
    boxes = [(0, 0, 10, 10), (0, 0, 20, 20), (0, 0, 30, 30)]
    dec = decode_single_box(a, m, ["c0000", "c0001", "c0002"], boxes, 0.50, None, rank_by="a")
    assert dec.accepted is True
    assert dec.candidate_id == "c0001"      # 按 a 排序，不是按 m
    assert dec.m is None
    assert dec.rank_by == "a"
    # 必须能直接序列化为合法 JSON（不能出现 NaN/Inf）
    json.dumps(dec.as_dict(), allow_nan=False)


def test_z1_decode_below_tau_a_gives_null():
    dec = decode_single_box(
        np.array([0.30, 0.40]), np.full(2, np.nan), ["c0", "c1"],
        [(0, 0, 1, 1), (0, 0, 2, 2)], 0.50, None, rank_by="a",
    )
    assert dec.accepted is False
    assert dec.box is None
    assert dec.reason == "below_tau_a"


def test_rank_by_m_rejects_nan_difference():
    with pytest.raises(ValueError):
        decode_single_box(np.array([0.5]), np.array([np.nan]), ["c0"], [(0, 0, 1, 1)], 0.1, 0.1)


def test_calibration_rank_by_a_uses_single_threshold():
    res = calibrate(_two_items(), iou_thr=0.5, tau_a_grid=[0.1, 0.5], rank_by="a")
    assert res.rank_by == "a"
    assert res.tau_m is None
    assert len(res.rows) == 2
    assert res.tau_a == pytest.approx(0.5)   # 0.1 会把负图（a=0.2）判成误检
    json.dumps(res.as_dict(), allow_nan=False)


def test_calibration_rejects_bad_rank_by():
    with pytest.raises(CalibrationError):
        calibrate(_two_items(), rank_by="x")


def _two_items():
    item_pos = CalibItem(
        image_id="pos",
        boxes=[(0, 0, 10, 10), (20, 20, 30, 30)],
        a=np.array([0.8, 0.4]),
        m=np.array([0.6, 0.1]),
        gt_boxes=[(0, 0, 10, 10)],
    )
    item_neg = CalibItem(
        image_id="neg",
        boxes=[(0, 0, 10, 10)],
        a=np.array([0.2]),
        m=np.array([0.05]),
        gt_boxes=[],
    )
    return [item_pos, item_neg]


def test_calibration_prefers_perfect_f1_combo():
    res = calibrate(_two_items(), iou_thr=0.5, tau_a_grid=[0.1, 0.5], tau_m_grid=[0.0, 0.3])
    assert len(res.rows) == 4
    # (0.1,0.3)/(0.5,0.0)/(0.5,0.3) 都得到 F1=1.0；平分规则应选较大 tau_a 与较大 tau_m
    tied = [r for r in res.rows if r.f1 == pytest.approx(1.0)]
    assert len(tied) == 3
    assert res.tau_a == pytest.approx(max(r.tau_a for r in tied))
    assert res.tau_m == pytest.approx(max(r.tau_m for r in tied))
    assert (res.tau_a, res.tau_m) == (pytest.approx(0.5), pytest.approx(0.3))


def test_calibration_low_thresholds_produce_negative_false_detection():
    res = calibrate(_two_items(), iou_thr=0.5, tau_a_grid=[0.1], tau_m_grid=[0.0])
    row = res.rows[0]
    assert row.neg_false_detections == 1
    assert row.f1 < 1.0


def test_calibration_rejects_empty_or_inconsistent_input():
    with pytest.raises(CalibrationError):
        calibrate([], iou_thr=0.5)
    with pytest.raises(CalibrationError):
        CalibItem(image_id="x", boxes=[(0, 0, 1, 1)], a=np.array([1.0, 2.0]), m=np.array([1.0]), gt_boxes=[])
