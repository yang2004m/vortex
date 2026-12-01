"""L0：固定窗口确定性（方案 §6.2、§6.3）。"""

import pytest

from src import geo
from src.candidates import (
    DEFAULT_SCALES,
    Candidate,
    UnusableImage,
    generate_refinement,
    generate_windows,
)


def test_default_4scale_window_count_on_440():
    # 每尺度：边长=round(440*scale)，步长=边长*0.5，轴位置含 0 与最大合法起点
    # 0.25 -> 110/55 -> 7x7=49 ; 0.40 -> 176/88 -> 4x4=16
    # 0.60 -> 264/132 -> 3x3=9  ; 0.85 -> 374/187 -> 2x2=4 ; 再加整图 1
    cands = generate_windows(440, 440)
    assert [c.scale_index for c in cands][:1] == [0]
    assert len(cands) == 49 + 16 + 9 + 4 + 1 == 79
    assert cands[-1].source == "full_image"
    assert cands[-1].box == (0, 0, 440, 440)


def test_window_ids_are_sequential_and_stable():
    a = generate_windows(440, 440)
    b = generate_windows(440, 440)
    assert [c.candidate_id for c in a] == [c.candidate_id for c in b]
    assert [c.candidate_id for c in a] == [f"c{i:04d}" for i in range(len(a))]


def test_every_window_is_valid_and_unique():
    for c in generate_windows(440, 440):
        geo.validate_box(c.box, 440, 440)
    boxes = [c.box for c in generate_windows(440, 440)]
    assert len(set(boxes)) == len(boxes)


def test_sorted_by_scale_then_y_then_x():
    cands = [c for c in generate_windows(440, 440) if c.source == "fixed_window"]
    keys = [(c.scale_index, c.box[1], c.box[0]) for c in cands]
    assert keys == sorted(keys)


def test_non_square_image_keeps_windows_inside():
    cands = generate_windows(600, 300)
    for c in cands:
        geo.validate_box(c.box, 600, 300)


def test_small_image_is_unusable_not_upscaled():
    with pytest.raises(UnusableImage):
        generate_windows(20, 20)


def test_single_scale_matches_hand_count():
    cands = generate_windows(440, 440, scales=(0.25,), add_full_image=False)
    assert len(cands) == 49


def test_refinement_caps_and_stays_valid():
    base = [(0, 0, 200, 200), (100, 100, 300, 300), (200, 200, 440, 440)]
    new = generate_refinement(base, 440, 440, existing=set(base))
    assert 0 < len(new) <= 243
    for box in new:
        geo.validate_box(box, 440, 440)
    assert len(set(new)) == len(new)


def test_refinement_dedupes_identical_base_boxes():
    base = [(100, 100, 200, 200)] * 3
    one = generate_refinement([(100, 100, 200, 200)], 440, 440)
    three = generate_refinement(base, 440, 440)
    assert len(one) == len(three)


def test_refinement_excludes_existing_boxes():
    base = (100, 100, 200, 200)
    new = generate_refinement([base], 440, 440, existing={base})
    assert base not in new
