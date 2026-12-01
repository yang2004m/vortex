"""L0：阶段A 指标（手算可验算）。"""

import numpy as np
import pytest

from src.semantic_eval import (
    allowed_set_accuracy,
    class_separation,
    group_sim_matrix,
    macro_f1_report,
    predict_top1,
)


def test_group_sim_matrix_takes_mean_over_texts():
    region = np.array([[1.0, 0.0]], dtype=np.float32)
    groups = {"a": np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
              "b": np.array([[0.0, 1.0]], dtype=np.float32)}
    sim, ids = group_sim_matrix(region, groups)
    assert ids == ["a", "b"]
    assert sim[0, 0] == pytest.approx(1.0)
    assert sim[0, 1] == pytest.approx(0.0)


def test_predict_top1_breaks_ties_by_first_index():
    sim = np.array([[0.5, 0.5], [0.1, 0.9]])
    assert list(predict_top1(sim)) == [0, 1]


def test_macro_f1_hand_computed():
    # 手算：class0 tp1 fp0 fn1 -> P1 R.5 F.6667
    #       class1 tp1 fp2 fn0 -> P.333 R1 F.5
    #       class2 tp0 fp0 fn1 -> P0 R0 F0
    rep = macro_f1_report([0, 0, 1, 2], [0, 1, 1, 1], n_labels=3)
    assert rep.accuracy == pytest.approx(0.5)
    assert rep.macro_f1 == pytest.approx((2 / 3 + 0.5 + 0.0) / 3, rel=1e-6)
    assert rep.support == {0: 2, 1: 1, 2: 1}
    assert rep.per_class[0]["f1"] == pytest.approx(2 / 3)


def test_macro_f1_ignores_classes_without_support():
    rep = macro_f1_report([0, 0], [0, 0], n_labels=5)
    assert rep.support == {0: 2}
    assert rep.macro_f1 == pytest.approx(1.0)
    assert rep.accuracy == pytest.approx(1.0)


def test_allowed_set_accuracy_is_looser_than_strict():
    y_true = [0, 1]
    y_pred = [2, 1]
    allowed = {0: {2}, 1: {1}}
    assert allowed_set_accuracy(y_true, y_pred, allowed) == pytest.approx(1.0)
    strict = sum(int(t == p) for t, p in zip(y_true, y_pred)) / 2
    assert strict == pytest.approx(0.5)


def test_class_separation_hand_computed():
    emb = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    stats = class_separation(emb, [0, 0, 1, 1])
    assert stats["intra_mean"] == pytest.approx(1.0)
    assert stats["inter_mean"] == pytest.approx(0.0)
    assert stats["gap"] == pytest.approx(1.0)
    assert stats["n_pairs_intra"] == 2
    assert stats["n_pairs_inter"] == 4


def test_class_separation_flags_background_dominance():
    # 所有向量几乎相同 -> 类间也接近 1，gap 接近 0
    emb = np.array([[1.0, 0.0], [1.0, 0.01], [1.0, -0.01], [1.0, 0.02]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    stats = class_separation(emb, [0, 0, 1, 1])
    assert stats["gap"] < 0.01
