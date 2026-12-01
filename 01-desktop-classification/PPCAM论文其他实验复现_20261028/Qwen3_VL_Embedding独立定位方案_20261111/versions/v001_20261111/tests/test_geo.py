"""L0：坐标闭环保卫（方案 §6.1、§15）。"""

import numpy as np
import pytest
from PIL import Image

from src import geo


def test_validate_box_accepts_interior_integer_box():
    assert geo.validate_box((0, 0, 440, 440), 440, 440) == (0, 0, 440, 440)


@pytest.mark.parametrize(
    "box,width,height",
    [
        ((0, 0, 441, 440), 440, 440),      # x2 越界
        ((0, 0, 440, 441), 440, 440),      # y2 越界
        ((10, 10, 10, 20), 440, 440),      # 零宽
        ((-1, 0, 10, 10), 440, 440),       # x1 为负
        ((0, 0, 10.5, 10), 440, 440),      # 非整数
        ((0, 0, np.nan, 10), 440, 440),    # NaN
    ],
)
def test_validate_box_rejects_invalid(box, width, height):
    with pytest.raises(geo.BoxError):
        geo.validate_box(box, width, height)


def test_expand_context_keeps_center_and_scales():
    # 中心 (150,150)，宽高 100 -> 110
    assert geo.expand_context((100, 100, 200, 200), 440, 440, 1.10) == pytest.approx(
        (95.0, 95.0, 205.0, 205.0)
    )


def test_expand_context_clamps_at_border():
    # 中心 (50,50)，宽高 100 -> 110，左上角到 -5 被夹到 0
    assert geo.expand_context((0, 0, 100, 100), 440, 440, 1.10) == pytest.approx(
        (0.0, 0.0, 105.0, 105.0)
    )


def test_to_crop_int_uses_floor_ceil():
    assert geo.to_crop_int((95.2, 95.7, 205.4, 205.9), 440, 440) == (95, 95, 206, 206)


def test_to_crop_int_rejects_degenerate():
    # 零面积浮点框 floor/ceil 后仍退化为零面积，必须报错而不是产出空裁剪
    with pytest.raises(geo.BoxError):
        geo.to_crop_int((10.0, 10.0, 10.0, 10.0), 440, 440)


def test_iou_hand_computed():
    # 交 10x5=50，并 100+50-50=100 -> 0.5
    assert geo.iou((0, 0, 10, 10), (0, 0, 10, 5)) == pytest.approx(0.5)
    assert geo.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert geo.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_matrix_shape_and_values():
    preds = [(0, 0, 10, 10), (20, 20, 30, 30)]
    gts = [(0, 0, 10, 10)]
    mat = geo.iou_matrix(preds, gts)
    assert mat.shape == (2, 1)
    assert mat[0, 0] == pytest.approx(1.0)
    assert mat[1, 0] == pytest.approx(0.0)


def test_crop_size_and_content():
    img = Image.new("L", (440, 440), 0)
    c = geo.crop(img, (100, 100, 200, 260))
    assert c.size == (100, 160)


def test_to_rgb_replicates_gray_and_preserves_rgb():
    gray = Image.new("L", (8, 8), 77)
    rgb = geo.to_rgb(gray)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (77, 77, 77)

    original = Image.new("RGB", (8, 8), (10, 20, 30))
    assert geo.to_rgb(original) is original


def test_load_image_upright_applies_exif_rotation(workdir):
    path = workdir / "rot.jpg"
    img = Image.new("L", (40, 20), 128)
    exif = Image.Exif()
    exif[0x0112] = 6  # 顺时针 90 度
    img.save(path, exif=exif)

    upright, info = geo.load_image_upright(str(path))
    assert info.orientation_raw == 6
    assert info.size_before == (40, 20)
    assert info.size_after == (20, 40)
    assert info.transposed is True
    assert upright.size == (20, 40)


def test_load_image_upright_noop_without_orientation(workdir):
    path = workdir / "plain.png"
    Image.new("L", (30, 50), 5).save(path)
    upright, info = geo.load_image_upright(str(path))
    assert info.transposed is False
    assert upright.size == (30, 50)
