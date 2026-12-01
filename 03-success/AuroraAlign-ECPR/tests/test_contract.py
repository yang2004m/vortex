import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prompts.pair_parser import parse_response  # noqa: E402
from pairs.graph_builder import build_edges  # noqa: E402
from ranking.bradley_terry import fit_bt, win_count  # noqa: E402


def test_parser_normalizes_image_a_and_b():
    for raw, norm in [("Image A", "A"), ("candidate b", "B"), ("neither", "tie"),
                      ("insufficient evidence", "uncertain")]:
        text = ('{"winner":"%s","evidence_type":"x","evidence":"y","visibility":"clear"}'
                % raw)
        obj, ok, _ = parse_response(text)
        assert ok and obj["winner"] == norm


def test_parser_rejects_truncated_json():
    obj, ok, err = parse_response('{"winner":"A","evidence_type":"x"')
    assert not ok and "JSONDecodeError" in err


def test_parser_visibility_default_only():
    obj, ok, _ = parse_response('{"winner":"A","evidence_type":"x","evidence":"y"}')
    assert ok and obj["visibility"] == "unknown"
    obj, ok, _ = parse_response('{"winner":"A","evidence_type":"x"}')
    assert not ok


def test_graph_budget_and_connectivity():
    rng = np.random.default_rng(0)
    boxes = np.c_[rng.uniform(0, 300, 10), rng.uniform(0, 300, 10),
                  rng.uniform(320, 440, 10), rng.uniform(320, 440, 10)]
    scores = rng.normal(size=10)
    for strat in ["P0", "P1", "P2", "P3", "P4"]:
        e = build_edges(boxes, scores, strat, 18, seed=0)
        assert len(e) == 18 and len(set(e)) == 18
        parent = list(range(10))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b in e:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        assert len({find(i) for i in range(10)}) == 1


def test_bt_and_win_count_finite():
    edges = [(0, 1), (1, 2), (2, 3), (0, 3), (0, 2)]
    y = [1.0, 0.0, 1.0, 0.5, 0.0]
    w = [1.0, 1.0, 1.0, 0.3, 1.0]
    anchor = np.zeros(4)
    s = fit_bt(4, edges, y, w, anchor, mu=1.0, epochs=50)
    assert np.isfinite(s).all()
    wc = win_count(4, edges, y, w)
    assert np.isfinite(wc).all()


def test_required_configs_and_modules():
    for rel in ["configs/paths.yaml", "configs/environment.yaml", "configs/data.yaml",
                "configs/proposals.yaml", "configs/pair_selection.yaml",
                "configs/teacher_prompts.yaml", "configs/graph_ranking.yaml",
                "configs/distillation.yaml", "configs/evaluation.yaml",
                "src/models/qwen4b_teacher.py", "src/models/student_ranker.py",
                "src/pairs/graph_builder.py", "src/ranking/bradley_terry.py"]:
        assert (ROOT / rel).exists(), rel
