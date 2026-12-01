import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ecpr_v2.core import (Cache, aggregate, build_graph, digest, normalized_wins,
                          parse_generation, preference, rank_scores, split_images)


def output(winner, order="AB", **kw):
    return {"parsed": {"winner": winner}, "parse_success": True,
            "truncated": False, "order": order, **kw}


def test_swap_maps_physical_ids_and_discards_conflicts():
    assert aggregate(output("A"), output("B", "BA")) == (1., 1.)
    assert aggregate(output("A"), output("A", "BA")) == (.5, 0.)
    assert aggregate(output("tie"), output("tie", "BA")) == (.5, .3)
    assert aggregate(output("uncertain"), output("uncertain", "BA")) == (.5, 0.)
    assert preference(output("A", parse_success=False)) is None
    assert preference(output("B", truncated=True)) is None


def test_cache_invalidation_retries_and_recovers_partial_tail(tmp_path):
    p = tmp_path / "cache.jsonl"
    cache = Cache(p)
    job = {"prompt": "v1", "order": "AB"}
    cache.add(job, output("A", parse_success=False))
    assert cache.get(job) is None
    cache.add(job, output("A"))
    assert cache.get(job) is not None
    assert cache.get({**job, "prompt": "v2"}) is None
    with p.open("a") as f:
        f.write('{"partial":')
    recovered = Cache(p)
    assert recovered.get(job) is not None
    recovered.add({**job, "prompt": "v2"}, output("B"))
    assert Cache(p).get({**job, "prompt": "v2"}) is not None


def test_graph_connected_equal_budget_and_not_star():
    rng = np.random.default_rng(4)
    boxes = np.c_[rng.uniform(0, 100, (10, 2)), rng.uniform(200, 400, (10, 2))]
    for strategy in ["P0", "P1", "P2", "P3", "P4"]:
        edges = build_graph(boxes, np.arange(10.), strategy, 18, 42)
        assert len(edges) == len(set(edges)) == 18
        reached = {0}
        for _ in range(10):
            for i, j in edges:
                if i in reached or j in reached:
                    reached.update([i, j])
        assert len(reached) == 10
        skeleton = edges[:9]
        assert max(sum(node in e for e in skeleton) for node in range(10)) <= 2
    with pytest.raises(ValueError):
        build_graph(boxes, np.arange(10.), budget=8)


def test_pure_bt_has_no_anchor_dependence_and_prior_is_distinct():
    edges, y, w = [(0, 1), (1, 2), (0, 2)], [1., 1., 1.], [1., 1., 1.]
    a = rank_scores(3, edges, y, w, np.zeros(3), 0.)
    b = rank_scores(3, edges, y, w, np.array([-10., 0, 10.]), 0.)
    np.testing.assert_allclose(a, b)
    assert abs(a.sum()) < 1e-8 and a[0] > a[1] > a[2]
    c = rank_scores(3, edges, y, w, np.array([-10., 0, 10.]), 10.)
    assert c[2] > c[0]


def test_normalized_wins_not_degree_biased():
    np.testing.assert_allclose(normalized_wins(3, [(0, 1), (0, 2)], [.5, .5], [1., 1.]), [.5] * 3)


def test_split_rejects_event_leakage():
    folds = pd.DataFrame({"image_id": ["a", "b", "c"], "outer_fold": [0, 1, 2],
                          "date_group": ["test", "train", "val"]})
    result = split_images(folds, {0: ({"train"}, {"val"})}, 0)
    assert result == {"train": ["b"], "val": ["c"], "test": ["a"]}
    folds.loc[1, "date_group"] = "test"
    with pytest.raises(ValueError):
        split_images(folds, {0: ({"test"}, {"val"})}, 0)


def test_strict_schema_rejects_defaults_invalid_types_and_truncation():
    obj = {"winner": "A", "evidence_type": "hook", "evidence": "return", "visibility": "clear"}
    assert parse_generation({"text": json.dumps(obj), "truncated": False})[1]
    assert not parse_generation({"text": json.dumps(obj), "truncated": True})[1]
    assert not parse_generation({"text": json.dumps({**obj, "winner": "left"}), "truncated": False})[1]
    assert not parse_generation({"text": json.dumps({**obj, "evidence": 3}), "truncated": False})[1]
    del obj["visibility"]
    assert not parse_generation({"text": json.dumps(obj), "truncated": False})[1]


def test_analysis_end_to_end_on_positive_and_negative_images(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import yaml
    from ecpr_v2 import pipeline
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/protocol_v2.yaml").read_text())
    cfg["bootstrap_samples"] = 20
    fake = SimpleNamespace(man=pd.DataFrame({"image_id": ["p", "n"]}),
                           folds_df=pd.DataFrame({"image_id": ["p", "n"], "date_group": ["d1", "d2"]}),
                           gt={"p": [[0, 0, 10, 10]]})
    monkeypatch.setattr(pipeline, "load_bundle", lambda _: fake)
    pipeline.write(tmp_path / "manifest.json", {"config": cfg, "id": "synthetic",
                                                "smoke": True, "provenance_verified": False})
    boxes = [[0., 0., 10., 10.], [20., 20., 30., 30.], [40., 40., 50., 50.]]
    candidates = [{"image_id": iid, "node": i, "box": box, "d8_score": float(3 - i)}
                  for iid in ["p", "n"] for i, box in enumerate(boxes)]
    pipeline.write(tmp_path / "candidates.json", candidates)
    cache = Cache(tmp_path / "teacher.jsonl")
    keys = []
    for iid in ["p", "n"]:
        for k, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
            for order in ["AB", "BA"]:
                job = {"image_id": iid, "mode": "generic", "edge": k, "i": i, "j": j, "order": order}
                cache.add(job, output("A" if order == "AB" else "B", order))
                keys.append(digest(job))
    pipeline.write(tmp_path / "requested_keys.json", keys)
    pipeline.analyze(SimpleNamespace(split="val"), cfg, tmp_path)
    result = json.loads((tmp_path / "analysis.json").read_text())
    assert result["parse_rate"] == 1. and result["n_target_decisive_pairs"] == 2
    assert result["teacher_accuracy"] == 1.
    assert result["gates"] == {"teacher": False, "graph": False}
    predictions = json.loads((tmp_path / "predictions.json").read_text())
    assert {r["positive"] for r in predictions} == {True, False}
    assert all(r["hit_nms1"] == 1 for r in predictions if r["positive"])
