"""L0/L1：缓存键敏感性与桩编码器不变量（方案 §7、§15）。"""

import numpy as np
import pytest
from PIL import Image

from src.cachekey import (
    ModelStamp,
    PreprocessConfig,
    RegionCacheKey,
    TextCacheKey,
    require_matching_stamp,
    sha256_bytes,
)
from src.encoder import EmbeddingStore, StubEncoder

MODEL = ModelStamp(
    model_id="Qwen/Qwen3-VL-Embedding-2B",
    revision="9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    weights_sha256="a" * 64,
    wrapper_sha256="b" * 64,
    instruction="Represent the visible morphology of an auroral structure for image-text retrieval.",
)
PREP = PreprocessConfig()


def _region_key(**over) -> RegionCacheKey:
    base = dict(image_sha256="c" * 64, crop_xyxy_int=[0, 0, 100, 100], preprocess=PREP, model=MODEL)
    base.update(over)
    return RegionCacheKey(**base)


def test_region_key_is_deterministic():
    assert _region_key().sha256() == _region_key().sha256()


@pytest.mark.parametrize(
    "override",
    [
        {"image_sha256": "d" * 64},
        {"crop_xyxy_int": [0, 0, 100, 101]},
        {"preprocess": PreprocessConfig(max_pixels=512 * 32 * 32)},
        {"preprocess": PreprocessConfig(clahe=True)},
        {"model": ModelStamp(**{**MODEL.as_dict(), "revision": "deadbeef"})},
        {"model": ModelStamp(**{**MODEL.as_dict(), "instruction": "other"})},
        {"model": ModelStamp(**{**MODEL.as_dict(), "embedding_dim": 1024})},
        {"model": ModelStamp(**{**MODEL.as_dict(), "dtype": "float32"})},
    ],
)
def test_region_key_changes_with_every_field(override):
    assert _region_key(**override).sha256() != _region_key().sha256()


def test_region_key_rejects_bad_crop():
    with pytest.raises(ValueError):
        RegionCacheKey(
            image_sha256="c" * 64, crop_xyxy_int=[0, 0, 1], preprocess=PREP, model=MODEL
        ).sha256()


def test_text_key_changes_with_text_and_tokenizer():
    a = TextCacheKey(text="arc", model=MODEL, tokenizer_revision="r1", chat_template_sha256="t" * 64)
    b = TextCacheKey(text="arc ", model=MODEL, tokenizer_revision="r1", chat_template_sha256="t" * 64)
    c = TextCacheKey(text="arc", model=MODEL, tokenizer_revision="r2", chat_template_sha256="t" * 64)
    d = TextCacheKey(text="arc", model=MODEL, tokenizer_revision="r1", chat_template_sha256="u" * 64)
    assert len({x.sha256() for x in (a, b, c, d)}) == 4


def test_require_matching_stamp_detects_mismatch():
    require_matching_stamp(MODEL, MODEL)
    other = ModelStamp(**{**MODEL.as_dict(), "dtype": "float16"})
    with pytest.raises(ValueError):
        require_matching_stamp(MODEL, other)


def _img(value: int, size=(16, 16)) -> Image.Image:
    return Image.new("L", size, value)


def test_stub_encoder_is_deterministic_and_unit_norm():
    enc = StubEncoder(dim=64)
    a = enc.embed_images([_img(10), _img(20)])
    b = enc.embed_images([_img(10), _img(20)])
    assert a.shape == (2, 64)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)


def test_stub_encoder_distinguishes_pixels_and_text():
    enc = StubEncoder(dim=64)
    v = enc.embed_images([_img(10), _img(11)])
    assert not np.allclose(v[0], v[1])
    t = enc.embed_texts(["a", "b"])
    assert not np.allclose(t[0], t[1])


def test_embedding_store_computes_once_then_hits_cache():
    enc = StubEncoder(dim=32)
    store = EmbeddingStore(dim=32)
    keys = ["k1", "k2"]
    payloads = [_img(1), _img(2)]

    first = store.get_or_compute(keys, payloads, enc.embed_images)
    assert store.forward_calls == 1
    assert store.cache_hits == 0
    assert len(store.rows) == 2

    second = store.get_or_compute(keys, payloads, enc.embed_images)
    assert store.forward_calls == 1          # 不重复前向
    assert store.cache_hits == 2
    assert np.array_equal(first, second)


def test_embedding_store_is_order_independent():
    enc = StubEncoder(dim=32)
    s1, s2 = EmbeddingStore(dim=32), EmbeddingStore(dim=32)
    imgs = {"a": _img(1), "b": _img(2)}
    v1 = s1.get_or_compute(["a", "b"], [imgs["a"], imgs["b"]], enc.embed_images)
    v2 = s2.get_or_compute(["b", "a"], [imgs["b"], imgs["a"]], enc.embed_images)
    assert np.array_equal(v1[0], v2[1])
    assert np.array_equal(v1[1], v2[0])


def test_embedding_store_rejects_duplicate_write_and_bad_dim():
    store = EmbeddingStore(dim=4)
    store.put("k", np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError):
        store.put("k", np.ones(4, dtype=np.float32))
    with pytest.raises(ValueError):
        store.put("j", np.ones(3, dtype=np.float32))


def test_sha256_bytes_matches_known_value():
    import hashlib

    assert sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
