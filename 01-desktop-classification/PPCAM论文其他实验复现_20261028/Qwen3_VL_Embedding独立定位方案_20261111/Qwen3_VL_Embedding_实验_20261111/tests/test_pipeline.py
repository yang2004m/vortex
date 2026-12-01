"""L1：桩编码器全链路不变量（方案 §7、§15）。"""

import json

import numpy as np
import pytest
from PIL import Image

from src.cachekey import ModelStamp, PreprocessConfig
from src.encoder import EmbeddingStore, StubEncoder
from src.pipeline import (
    STATUS_ERROR,
    STATUS_OK,
    ImageItem,
    PipelineConfig,
    SplitGuardError,
    assert_split_allowed,
    build_region_jobs,
    predictions_by_image,
    run_pipeline,
)

MODEL = ModelStamp(
    model_id="Qwen/Qwen3-VL-Embedding-2B",
    revision="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    weights_sha256="a" * 64,
    wrapper_sha256="b" * 64,
    instruction="Represent the visible morphology of an auroral structure for image-text retrieval.",
    embedding_dim=8,
)
PREP = PreprocessConfig()
CFG = PipelineConfig(scales=(0.5,), add_full_image=True)


def _image(value: int, size=(120, 120)) -> Image.Image:
    return Image.new("L", size, value)


def _item(iid: str, value: int, split: str = "validation", gt=()) -> ImageItem:
    return ImageItem(
        image_id=iid,
        image=_image(value),
        image_sha256=f"{value:064x}",
        split=split,
        gt_boxes=gt,
    )


def _text_groups(dim=8):
    target = np.zeros((1, dim), dtype=np.float32)
    target[0, 0] = 1.0
    distractor = np.zeros((1, dim), dtype=np.float32)
    distractor[0, 1] = 1.0
    return {"S": target, "ARC": distractor}


def test_pipeline_marks_ok_and_keeps_candidate_count():
    items = [_item("a", 10)]
    store = EmbeddingStore(dim=8)
    preds = run_pipeline(
        items, StubEncoder(dim=8), store, _text_groups(), ["S"], ["ARC"],
        CFG, PREP, MODEL, tau_a=-2.0, tau_m=None, rank_by="a",
    )
    assert len(preds) == 1
    p = preds[0]
    assert p.status == STATUS_OK
    # 120x120, scale 0.5 -> 60px, step 30 -> 3x3 = 9，加整图 1
    assert p.n_candidates == 10
    assert p.accepted is True
    assert p.pred_box is not None
    json.dumps(p.as_dict(), allow_nan=False)


def test_cache_makes_second_run_forward_free():
    items = [_item("a", 10), _item("b", 20)]
    encoder = StubEncoder(dim=8)
    store = EmbeddingStore(dim=8)
    args = (items, encoder, store, _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL)

    first = run_pipeline(*args, tau_a=-2.0, tau_m=None, rank_by="a")
    forwards_after_first = store.forward_calls
    assert forwards_after_first == 2          # 每图一次批量前向

    second = run_pipeline(*args, tau_a=-2.0, tau_m=None, rank_by="a")
    assert store.forward_calls == forwards_after_first   # 全部命中缓存
    assert [p.as_dict() for p in first] == [p.as_dict() for p in second]


def test_order_independence():
    a, b = _item("a", 10), _item("b", 20)
    p1 = run_pipeline([a, b], StubEncoder(dim=8), EmbeddingStore(dim=8),
                      _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL,
                      tau_a=-2.0, tau_m=None, rank_by="a")
    p2 = run_pipeline([b, a], StubEncoder(dim=8), EmbeddingStore(dim=8),
                      _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL,
                      tau_a=-2.0, tau_m=None, rank_by="a")
    by_id_1 = {p.image_id: p.as_dict() for p in p1}
    by_id_2 = {p.image_id: p.as_dict() for p in p2}
    assert by_id_1 == by_id_2


class _BoomEncoder:
    dim = 8

    def embed_images(self, crops):
        raise RuntimeError("CUDA out of memory")

    def embed_texts(self, texts):
        return np.zeros((len(texts), 8), dtype=np.float32)


def test_encoder_failure_is_error_not_empty_prediction():
    items = [_item("a", 10)]
    preds = run_pipeline(items, _BoomEncoder(), EmbeddingStore(dim=8),
                         _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL,
                         tau_a=-2.0, tau_m=None, rank_by="a")
    p = preds[0]
    assert p.status == STATUS_ERROR
    assert p.pred_box is None
    assert "CUDA out of memory" in (p.error or "")
    # error 不得被当成"空预测"进入指标所用的预测表
    assert predictions_by_image(preds) == {"a": []}


def test_unusable_image_is_reported_as_error():
    item = ImageItem("tiny", _image(10, (20, 20)), "0" * 64, "validation", ())
    preds = run_pipeline([item], StubEncoder(dim=8), EmbeddingStore(dim=8),
                         _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL,
                         tau_a=-2.0, rank_by="a")
    assert preds[0].status == STATUS_ERROR
    assert preds[0].reason == "unusable_image"


def test_empty_output_is_legal_and_not_an_error():
    items = [_item("a", 10)]
    preds = run_pipeline(items, StubEncoder(dim=8), EmbeddingStore(dim=8),
                         _text_groups(), ["S"], ["ARC"], CFG, PREP, MODEL,
                         tau_a=99.0, tau_m=None, rank_by="a")
    p = preds[0]
    assert p.status == STATUS_OK
    assert p.accepted is False
    assert p.pred_box is None
    assert p.forced_top1_box is not None      # 强制框单独保留
    assert predictions_by_image(preds) == {"a": []}


def test_region_jobs_have_unique_cache_keys_and_valid_boxes():
    item = _item("a", 10)
    jobs = build_region_jobs(item, PipelineConfig(scales=(0.25, 0.5)), PREP, MODEL)
    ids = [j.candidate_id for j in jobs]
    assert len(ids) == len(set(ids))
    for j in jobs:
        x1, y1, x2, y2 = j.crop_xyxy_int
        assert 0 <= x1 < x2 <= 120 and 0 <= y1 < y2 <= 120
        x1, y1, x2, y2 = j.box
        assert 0 <= x1 < x2 <= 120 and 0 <= y1 < y2 <= 120


def test_calibration_split_guard_blocks_test_images():
    items = [_item("a", 10, split="validation"), _item("b", 20, split="test")]
    assert_split_allowed([items[0]], ["validation"], "calibrate")
    with pytest.raises(SplitGuardError):
        assert_split_allowed(items, ["validation"], "calibrate")


def test_duplicate_cache_keys_compute_once():
    encoder = StubEncoder(dim=8)
    store = EmbeddingStore(dim=8)
    img = _image(5)
    out = store.get_or_compute(["k", "k", "j"], [img, img, _image(6)], encoder.embed_images)
    assert store.forward_calls == 1
    assert out.shape == (3, 8)
    assert np.array_equal(out[0], out[1])
