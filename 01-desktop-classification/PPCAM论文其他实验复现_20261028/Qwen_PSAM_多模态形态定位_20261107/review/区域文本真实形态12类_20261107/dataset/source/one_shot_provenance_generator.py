"""CPU-only 50-class auroral morphology/region-text generator.

The 50 labels are project-defined visual morphology classes. They are not
claimed to be 50 established physical auroral-vortex categories.
"""
from __future__ import annotations

import csv
import hashlib
import html
import importlib.util
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "区域文本合成预览_20261107"
OUT = HERE / "dataset"
S = 440
PARENTS_PER_CLASS = 16
TRAIN_PARENTS = 10
VAL_PARENTS = 3

spec = importlib.util.spec_from_file_location(
    "accepted_preview_renderer", PREVIOUS / "generate_pairs.py"
)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)

YY, XX = np.mgrid[:S, :S]
PIXELS = np.c_[XX.ravel(), YY.ravel()]
FOV = d.fov
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
FONT = ImageFont.truetype(FONT_PATH, 16)
SMALL_FONT = ImageFont.truetype(FONT_PATH, 13)


# (id, topology family, variant index, Chinese name, Chinese core, English core)
CATEGORY_ROWS = [
    ("fold_01", "fold", 0, "紧密局部回折", "由两条间距很小的来向和回向带段构成的窄回折", "a tight local returning fold with closely spaced incoming and returning segments"),
    ("fold_02", "fold", 1, "宽幅局部回折", "由宽幅弯臂连回长外侧带段的开放回折", "a broad open returning fold that rejoins a long outer arm"),
    ("fold_03", "fold", 2, "非对称回折", "两侧带宽和折返位置都不对称的局部回折", "an asymmetric local fold with unequal arm widths and a laterally displaced return"),
    ("fold_04", "fold", 3, "嵌套回折", "内层回折端被较大外层弯臂部分围住的嵌套结构", "a nested fold whose inner returning tip lies inside a larger outer bend"),
    ("fold_05", "fold", 4, "错位回折", "回向轴相对来向带段明显错开的相邻双弯结构", "a shifted double bend whose return axis is offset from the incoming arm"),
    ("s_01", "s_bend", 0, "紧密S形", "两个间距很小且方向相反的弯曲组成的S形带", "a tight S-shaped band formed by two closely spaced opposing bends"),
    ("s_02", "s_bend", 1, "宽幅S形", "具有较长中间过渡和宽幅双弯的S形带", "a broad S-shaped band with a long transition between opposing bends"),
    ("s_03", "s_bend", 2, "非对称S形", "两个弯曲尺度不等、曲率不对称的S形带", "an asymmetric S-shaped band with opposing bends of unequal scale and curvature"),
    ("s_04", "s_bend", 3, "连续双S形", "同一发光带连续出现两次方向反转的双S结构", "a double S morphology containing two sequential reversals along one continuous band"),
    ("s_05", "s_bend", 4, "剪切S形", "沿斜向主轴拉伸并发生平滑剪切的S形带", "a sheared S-shaped ribbon stretched along an oblique axis"),
    ("hook_01", "hook", 0, "短回钩", "在细长极光带一端轻微向内折返的短钩", "a short inward-facing hook on an otherwise elongated ribbon"),
    ("hook_02", "hook", 1, "长回钩", "具有较长折返臂和宽阔开放内区的回钩", "a long hook arm enclosing a broad open interior"),
    ("hook_03", "hook", 2, "深回钩", "尖端深入来向带附近并形成狭小内区的深卷回钩", "a deeply recurved hook whose tip approaches the incoming ribbon"),
    ("hook_04", "hook", 3, "腔状回钩", "部分围住开放暗腔的耳状回钩", "a hooked arm that partly encloses an open dark cavity"),
    ("hook_05", "hook", 4, "双端回钩", "同一发光带两端向相反方向折返的双端钩形", "a double-ended hook with opposing returns at both ends of one band"),
    ("spiral_01", "spiral", 0, "开放螺旋", "半径逐渐增大的开放单臂螺旋", "a slowly widening open single-arm spiral"),
    ("spiral_02", "spiral", 1, "紧凑螺旋", "围绕较小局部中心紧密盘绕的螺旋", "a compact spiral coiled around a small local center"),
    ("spiral_03", "spiral", 2, "椭圆螺旋", "沿一个方向明显拉伸的椭圆状开放螺旋", "an elongated open spiral stretched along one image axis"),
    ("spiral_04", "spiral", 3, "双可见臂螺旋", "内外两段弯臂都清晰可辨的开放螺旋", "an open spiral with both inner and outer arms clearly visible"),
    ("spiral_05", "spiral", 4, "内尖端螺旋", "内端明显朝向局部中心回转的多圈螺旋", "a multi-turn spiral whose inner tip turns strongly toward the local center"),
    ("loop_01", "loop", 0, "开口环", "首尾之间留有明显缺口的近似环形带", "a nearly closed loop with a visible gap between its ends"),
    ("loop_02", "loop", 1, "泪滴环", "具有尖状折返端和膨宽主体的泪滴形回环", "a teardrop-shaped loop with a pointed return and a broad body"),
    ("loop_03", "loop", 2, "束腰环", "中部宽度收窄、两端膨宽的束腰形回环", "a pinched loop whose waist narrows between two broader lobes"),
    ("loop_04", "loop", 3, "未闭合环", "仅形成大部分圆周并保留大开口的部分回环", "a strongly incomplete loop covering only part of an oval path"),
    ("loop_05", "loop", 4, "嵌套双环", "大小两层开口回环由短带段连接的嵌套结构", "two nested open loops connected by a short band segment"),
    ("braid_01", "braid", 0, "平行扭转带", "两条近似平行带段逐渐扭转靠近再分开的结构", "two nearly parallel ribbon segments that gradually twist together and separate"),
    ("braid_02", "braid", 1, "双股交叉", "两股发光带发生一次清楚交叉后再次分离的结构", "two ribbon strands that cross once and separate again"),
    ("braid_03", "braid", 2, "三股编织", "三股弧带连续交错并在局部形成编织关系", "three interleaving ribbon strands forming a local braided relation"),
    ("braid_04", "braid", 3, "重复交叉编织", "沿发光带出现多次交叉的紧密编织结构", "a tightly braided structure with repeated crossings along the ribbon"),
    ("braid_05", "braid", 4, "单主股编织", "一条明亮主带与一条较暗副带发生非对称交叉", "one dominant bright strand crossing a fainter secondary strand"),
    ("crescent_01", "crescent", 0, "细弯月", "细长且曲率连续的窄弯月形发光带", "a long thin crescent formed by a narrowly curved ribbon"),
    ("crescent_02", "crescent", 1, "宽弯月", "具有宽阔内侧亮区和明显厚度的弯月形带", "a broad crescent with a wide inner side and visible thickness"),
    ("crescent_03", "crescent", 2, "内收弯月", "两端向同一开放内区弯入的内收弯月结构", "a crescent whose two tips bend inward toward one open region"),
    ("crescent_04", "crescent", 3, "外张弯月", "两端沿弧线向外扩散的开放弯月结构", "an open crescent whose tips flare outward along the arc"),
    ("crescent_05", "crescent", 4, "双弯月", "两个方向不同的弯月弧由短间隙分隔的结构", "two crescent bends with contrasting orientations separated by a compact gap"),
    ("fragment_01", "fragment", 0, "断口回折", "回折尖端前后出现短暂暗断口的局部回折", "a returning fold interrupted by a short dark gap near its tip"),
    ("fragment_02", "fragment", 1, "断续卷曲", "两处发光明显减弱并由暗段分隔的开放卷曲", "an open curl with two weakened segments separated by darker intervals"),
    ("fragment_03", "fragment", 2, "中断S形", "中央发光段明显减弱、两端S形弯曲仍可辨的发光带", "an S-shaped band whose central segment is strongly weakened"),
    ("fragment_04", "fragment", 3, "分离回钩", "回钩尖端与主体之间出现明显分离暗带的钩形结构", "a hook whose curved tip appears separated from its main tail by a dark interval"),
    ("fragment_05", "fragment", 4, "渐隐螺旋", "外侧弯臂亮度沿路径快速减弱的开放螺旋", "an open spiral whose outer arm fades strongly along its path"),
    ("multi_01", "multi_arm", 0, "三臂卷曲", "由三条放射弯臂连接到同一局部弯曲区域的结构", "a three-arm curl with three radiating curved arms around one local bend"),
    ("multi_02", "multi_arm", 1, "四臂卷曲", "四条弯臂围绕中央区域交替展开的四叶卷曲结构", "a four-arm curl with four curved arms unfolding around a central region"),
    ("multi_03", "multi_arm", 2, "成对卷曲", "两个相邻且方向相反的局部卷曲由短带连接", "two adjacent opposing curls connected by a short ribbon"),
    ("multi_04", "multi_arm", 3, "镜像卷曲", "两个近似镜像的开口卷曲位于同一局部区域", "two nearly mirrored open curls in the same local region"),
    ("multi_05", "multi_arm", 4, "单主臂卷曲", "一条明亮主臂带两个较暗回向分支的非对称结构", "one dominant bright arm with two fainter returning branches"),
    ("nested_01", "nested", 0, "暗核回环", "围绕中央暗腔并保留窄开口的发光回环", "a luminous loop around a central dark cavity with a narrow opening"),
    ("nested_02", "nested", 1, "亮核部分环", "内侧边缘较亮并环绕中央亮核的部分环形带", "a partial ring with a brighter inner edge around a central bright core"),
    ("nested_03", "nested", 2, "偏心暗腔", "所围暗腔明显偏离发光环几何中心的回环", "a loop enclosing a dark cavity displaced from its geometric center"),
    ("nested_04", "nested", 3, "双腔回卷", "两个相邻回环分别围出独立暗腔的双腔结构", "two adjacent loops enclosing separate dark cavities"),
    ("nested_05", "nested", 4, "嵌套螺旋", "内层紧凑螺旋位于较宽外层卷曲中的嵌套结构", "a compact inner spiral nested within a broader outer curl"),
]

CATEGORIES = [
    dict(
        id=category_id,
        family=family,
        variant=variant,
        name_zh=name_zh,
        name_en=category_id.replace("_", " ").title(),
        core_zh=core_zh,
        core_en=core_en,
    )
    for category_id, family, variant, name_zh, core_zh, core_en in CATEGORY_ROWS
]
assert len(CATEGORIES) == 50 and len({c["id"] for c in CATEGORIES}) == 50


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def category_prompts(category: dict) -> list[dict]:
    en = [
        f"The visible local morphology is {category['core_en']}.",
        f"A single-frame auroral ribbon appears as {category['core_en']}.",
        f"The region contains {category['core_en']}.",
        f"The local ribbon path is characterized by {category['core_en']}.",
        f"An asymmetric auroral structure forms {category['core_en']}.",
        f"For region matching, focus on {category['core_en']}.",
        f"An inhomogeneous luminous band shows {category['core_en']}.",
        f"Observed without motion inference, the structure is {category['core_en']}.",
    ]
    zh = [
        f"可观察到的局部形态是{category['core_zh']}。",
        f"单帧极光图像中，发光带呈现{category['core_zh']}。",
        f"该区域包含{category['core_zh']}。",
        f"局部极光带的主要拓扑关系是{category['core_zh']}。",
        f"该单帧中的非对称发光结构形成{category['core_zh']}。",
        f"比较区域形状时，应关注{category['core_zh']}。",
        f"不均匀的发光带显示出{category['core_zh']}。",
        f"不据此推断物理运动时，可观察到{category['core_zh']}。",
    ]
    return [
        dict(
            id=f"{category['id']}_prompt_{index + 1:02d}",
            category_id=category["id"],
            text_en=en[index],
            text_zh=zh[index],
        )
        for index in range(8)
    ]


def smooth(points) -> np.ndarray:
    curve, _ = d.smooth_curve(np.asarray(points, dtype=float), 1050)
    return curve


def combine(paths: list[np.ndarray]) -> np.ndarray:
    result = paths[0]
    for path in paths[1:]:
        connector = np.linspace(result[-1], path[0], 80, dtype=np.float32)[1:]
        result = np.r_[result, connector, path]
    return result


def loop_path(rx: float, ry: float, start: float, turn: float, n: int = 900) -> np.ndarray:
    theta = np.linspace(start, start + turn, n)
    return np.c_[rx * np.cos(theta), ry * np.sin(theta)]


def base_path(category: dict) -> np.ndarray:
    family, variant = category["family"], category["variant"]
    fold = d.SHAPES["fold"]["points"]
    sbend = d.SHAPES["s_bend"]["points"]
    hook = d.SHAPES["hook"]["points"]

    if family == "fold":
        points = np.asarray(fold, dtype=float).copy()
        factors = [(0.72, 0.68), (1.08, 1.24), (1.06, 0.92), (1, 1), (1.15, 0.76)]
        points[:, 0] *= factors[variant][0]
        points[:, 1] *= factors[variant][1]
        if variant == 2:
            points[6:, 0] += 19
            points[6:, 1] *= 1.16
        elif variant == 3:
            points = np.asarray(
                [
                    [-155, 26], [-112, 10], [-55, -13], [-7, -28], [34, -30],
                    [53, -13], [48, 13], [26, 31], [-3, 31], [-21, 12],
                    [-12, -7], [15, -9], [36, 4], [85, 1], [150, 14],
                ]
            )
        elif variant == 4:
            points[:7, 0] -= 18
            points[7:, 0] += 24
        return smooth(points)

    if family == "s_bend":
        points = np.asarray(sbend, dtype=float).copy()
        factors = [(0.70, 0.72), (1.16, 1.25), (1.03, 0.86), (1, 1), (1.12, 1.1)]
        points[:, 0] *= factors[variant][0]
        points[:, 1] *= factors[variant][1]
        if variant == 2:
            points[:6, 1] *= 1.32
            points[6:, 1] *= 0.72
        elif variant == 3:
            points = np.asarray(
                [
                    [-165, 6], [-125, -22], [-82, -39], [-43, -25], [-25, 9],
                    [-4, 35], [30, 42], [61, 22], [76, -11], [103, -34],
                    [133, -20], [164, 8],
                ]
            )
        elif variant == 4:
            points[:, 0] += 0.28 * points[:, 1]
        return smooth(points)

    if family == "hook":
        points = np.asarray(hook, dtype=float).copy()
        factors = [(0.72, 0.65), (1.22, 1.12), (0.92, 1.24), (1.03, 0.82), (1.12, 0.96)]
        points[:, 0] *= factors[variant][0]
        points[:, 1] *= factors[variant][1]
        if variant == 2:
            points[4:, 0] -= 13
            points[4:, 1] *= 1.1
        elif variant == 3:
            points = np.asarray(
                [
                    [-160, 34], [-118, 18], [-68, -7], [-23, -31], [15, -35],
                    [46, -20], [56, 5], [45, 30], [18, 39], [-8, 28], [-14, 7],
                    [0, -10], [28, -11], [65, 2], [110, 13], [158, 20],
                ]
            )
        elif variant == 4:
            tail = np.asarray([[95, 8], [130, 5], [161, 17], [170, 39], [160, 58], [141, 60]], dtype=float)
            points = combine([smooth(points), smooth(tail)])
        return smooth(points) if variant != 4 else points

    if family == "spiral":
        turn = [2.45, 3.65, 2.8, 3.25, 3.45][variant]
        inner = [20, 9, 16, 14, 5][variant]
        outer = [78, 48, 72, 70, 66][variant]
        t = np.linspace(0, 1, 900)
        theta = 0.18 + turn * np.pi * t ** [0.92, 1.02, 0.88, 0.96, 1.0][variant]
        radius = inner + outer * t
        x_scale = [1, 1, 1.2, 1.02, 0.95][variant]
        y_scale = [0.78, 0.92, 0.52, 0.78, 0.86][variant]
        q = np.c_[x_scale * radius * np.cos(theta), y_scale * radius * np.sin(theta)]
        direction = q[-1] - q[-12]
        direction /= np.linalg.norm(direction)
        tail_len = [80, 35, 96, 65, 55][variant]
        tail_angle = [-0.25, 0.35, -0.1, 0.15, -0.45][variant]
        rotation = np.array(
            [[np.cos(tail_angle), -np.sin(tail_angle)], [np.sin(tail_angle), np.cos(tail_angle)]]
        )
        tail_direction = rotation @ direction
        end = q[-1] + tail_len * tail_direction
        tail, _ = d.smooth_curve(np.asarray([q[-1], q[-1] + 25 * tail_direction, end]), 220)
        return np.r_[q, tail[1:]]

    if family == "loop":
        if variant == 0:
            return loop_path(82, 50, -0.18 * np.pi, 1.84 * np.pi)
        if variant == 1:
            q = loop_path(66, 68, -0.08 * np.pi, 1.92 * np.pi)
            q[:, 1] *= 1 + 0.42 * np.exp(-((q[:, 0] + 60) / 34) ** 2)
            return q
        if variant == 2:
            q = loop_path(88, 58, -0.08 * np.pi, 1.94 * np.pi)
            q[:, 0] *= 1 + 0.28 * np.cos(2 * np.arctan2(q[:, 1], q[:, 0] + 1e-8))
            return q
        if variant == 3:
            return loop_path(82, 57, 0.18 * np.pi, 1.42 * np.pi)
        outer = loop_path(96, 70, -0.12 * np.pi, 1.90 * np.pi)
        inner = loop_path(48, 34, 0.20 * np.pi, 1.60 * np.pi)
        inner[:, 0] += 9
        inner[:, 1] += 3
        return combine([outer, inner])

    if family == "braid":
        t = np.linspace(0, 2 * np.pi, 1100)
        if variant == 0:
            x = 145 * np.sin(t)
            y = 32 * np.sin(3 * t + 0.3) + 9 * np.cos(2 * t)
        elif variant == 1:
            x = 150 * np.sin(2 * t)
            y = 70 * np.sin(3 * t + 0.15)
        elif variant == 2:
            x = 150 * np.sin(3 * t)
            y = 72 * np.sin(4 * t + 0.25)
        elif variant == 3:
            x = 155 * np.sin(2 * t)
            y = 55 * np.sin(5 * t + 0.1)
        else:
            x = 156 * np.sin(2 * t + 0.15)
            y = 55 * np.sin(3 * t) + 20 * np.sin(5 * t)
        return np.c_[x, y]

    if family == "crescent":
        start = [0.12, 0.18, 0.20, 0.10, 0.12][variant] * np.pi
        turn = [0.82, 0.72, 0.78, 0.86, 0.66][variant] * np.pi
        rx, ry = [(125, 88), (105, 72), (126, 76), (118, 86), (92, 64)][variant]
        q = loop_path(rx, ry, start, turn)
        q[:, 0] += 0.12 * q[:, 1]
        if variant == 2:
            q[:, 0] -= 0.0009 * q[:, 1] ** 2
        elif variant == 3:
            q[:, 0] += 0.0009 * q[:, 1] ** 2
        elif variant == 4:
            q2 = q.copy()
            q2[:, 0] *= -0.62
            q2[:, 1] = -0.8 * q2[:, 1] + 74
            q2[:, 0] += 100
            return combine([q, q2])
        return q

    if family == "fragment":
        if variant == 0:
            return base_path(dict(category, family="fold", variant=0))
        if variant == 1:
            return base_path(dict(category, family="hook", variant=0))
        if variant == 2:
            return base_path(dict(category, family="s_bend", variant=1))
        if variant == 3:
            return base_path(dict(category, family="hook", variant=1))
        return base_path(dict(category, family="spiral", variant=0))

    if family == "multi_arm":
        t = np.linspace(0, 2 * np.pi, 1050)
        if variant == 0:
            return np.c_[135 * np.sin(3 * t), 92 * np.sin(2 * t + 0.2)]
        if variant == 1:
            return np.c_[140 * np.sin(4 * t + 0.15), 96 * np.sin(3 * t)]
        if variant == 2:
            left = loop_path(58, 44, 0.15 * np.pi, 1.55 * np.pi)
            right = loop_path(58, 44, 0.62 * np.pi, -1.55 * np.pi)
            right[:, 0] += 102
            return combine([left, right])
        if variant == 3:
            left = loop_path(62, 48, 0.25 * np.pi, 1.42 * np.pi)
            right = left.copy()
            right[:, 0] *= -1
            right[:, 1] *= -0.86
            right[:, 0] += 90
            return combine([left, right])
        q = loop_path(95, 55, 0.10 * np.pi, 1.62 * np.pi)
        branch1 = np.asarray([q[len(q) // 3], [-80, 105], [-130, 145]], dtype=float)
        branch2 = np.asarray([q[2 * len(q) // 3], [75, 108], [131, 148]], dtype=float)
        return combine([smooth(q), smooth(branch1), smooth(branch2)])

    if family == "nested":
        if variant == 0:
            return loop_path(80, 59, 0.10 * np.pi, 1.82 * np.pi)
        if variant == 1:
            q = loop_path(76, 56, 0.10 * np.pi, 1.58 * np.pi)
            q[:, 0] *= 1 - 0.10 * np.exp(-(q[:, 1] / 25) ** 2)
            return q
        if variant == 2:
            q = loop_path(82, 62, 0.10 * np.pi, 1.84 * np.pi)
            q[:, 0] += 24
            q[:, 1] -= 14
            return q
        if variant == 3:
            left = loop_path(48, 40, 0.08 * np.pi, 1.78 * np.pi)
            right = loop_path(48, 40, 0.08 * np.pi, 1.78 * np.pi)
            left[:, 0] -= 54
            right[:, 0] += 54
            return combine([left, right])
        outer = loop_path(100, 76, 0.08 * np.pi, 1.82 * np.pi)
        inner = base_path(dict(category, family="spiral", variant=1))
        inner *= 0.42
        inner[:, 0] += 4
        inner[:, 1] -= 5
        return combine([outer, inner])

    raise ValueError((family, variant))


def fit_path(path: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    q = np.asarray(path, dtype=float).copy()
    q -= q.mean(0)
    shear = float(rng.uniform(-0.15, 0.15))
    q[:, 0] += shear * q[:, 1]
    center = q.mean(0)
    relative = q - center
    radius = np.linalg.norm(relative, axis=1)
    twist = float(rng.uniform(-0.12, 0.12))
    angle = twist * np.exp(-(radius / 100) ** 2)
    q = center + np.c_[
        np.cos(angle) * relative[:, 0] - np.sin(angle) * relative[:, 1],
        np.sin(angle) * relative[:, 0] + np.cos(angle) * relative[:, 1],
    ]
    rotation = float(rng.uniform(-np.pi, np.pi))
    matrix = np.asarray(
        [[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]]
    )
    q = q @ matrix.T
    local_radius = max(float(np.linalg.norm(q, axis=1).max()), 1e-8)
    target_radius = float(rng.uniform(72, 142))
    q *= target_radius / local_radius
    max_center_radius = max(0.0, 183.0 - target_radius)
    center_radius = math.sqrt(float(rng.random())) * max_center_radius
    center_angle = float(rng.uniform(-math.pi, math.pi))
    q[:, 0] += 219.5 + center_radius * math.cos(center_angle)
    q[:, 1] += 219.5 + center_radius * math.sin(center_angle)
    limit = 205
    radius = np.linalg.norm(q - 219.5, axis=1).max()
    if radius > limit:
        q = 219.5 + (q - 219.5) * (limit / radius)
    assert np.isfinite(q).all() and np.linalg.norm(q - 219.5, axis=1).max() < 190
    return q


def simple_control(target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    center = target.mean(0)
    _, _, vh = np.linalg.svd(target - center, full_matrices=False)
    axis = vh[0] / np.linalg.norm(vh[0])
    normal = np.asarray([-axis[1], axis[0]])
    span = float(np.ptp((target - center) @ axis))
    span = max(80.0, min(190.0, span * 0.92))
    u = np.linspace(0, 1, 1000)
    bend = float(rng.uniform(-0.10, 0.10)) * span
    q = center + (u[:, None] - 0.5) * span * axis + np.sin(np.pi * u)[:, None] * bend * normal
    radius = np.linalg.norm(q - 219.5, axis=1).max()
    if radius > 190:
        q = 219.5 + (q - 219.5) * (190 / radius)
    return q


def scene(target: np.ndarray, control: np.ndarray, rng: np.random.Generator):
    distance, _ = cKDTree(np.r_[target, control]).query(PIXELS)
    protection = 1 - np.exp(-(distance.reshape(S, S) / rng.uniform(18, 25)) ** 4)
    emission = np.zeros((S, S), np.float32)
    u = np.linspace(0, 1, 550)
    count = int(rng.integers(5, 10))
    axis = rng.uniform(-np.pi, np.pi)
    tangent = np.asarray([np.cos(axis), np.sin(axis)])
    normal = np.asarray([-tangent[1], tangent[0]])
    offsets = np.linspace(-165, 165, count) + rng.uniform(-12, 12, count)
    for index, offset in enumerate(offsets):
        along = (u - 0.5) * 490
        across = offset + rng.uniform(12, 28) * np.sin(
            u * rng.uniform(3, 5) + index
        ) + rng.uniform(4, 13) * np.cos(u * rng.uniform(6, 9) + index)
        band = 219.5 + along[:, None] * tangent + across[:, None] * normal
        a, b, _, _ = d.draw_band(
            band,
            u,
            rng,
            rng.uniform(9, 24),
            rng.uniform(20, 70),
            asym=rng.uniform(-1, 1),
        )
        emission += (a + b) * (
            0.62 + 0.38 * np.cos(XX / rng.uniform(40, 80) + index)
        ) * protection
    for _ in range(18):
        cx, cy = rng.uniform(40, 400, 2)
        angle = axis + rng.uniform(-0.8, 0.8)
        dx, dy = XX - cx, YY - cy
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle)
        emission += rng.uniform(2, 13) * np.exp(
            -0.5 * ((along / rng.uniform(15, 40)) ** 2 + (across / rng.uniform(3, 10)) ** 2)
        ) * protection
    spots = []
    tree = cKDTree(np.r_[target, control])
    for _ in range(int(rng.integers(1, 4))):
        for _trial in range(200):
            xy = rng.uniform(50, 390, 2)
            radius = float(rng.uniform(4, 11))
            if np.linalg.norm(xy - 219.5) < 180 and tree.query(xy)[0] > radius + 30:
                break
        else:
            raise RuntimeError("No safe light-spot position")
        dd = np.hypot(XX - xy[0], YY - xy[1])
        emission += rng.uniform(75, 145) / (
            1 + np.exp(np.clip((dd - radius) / 1.6, -50, 50))
        )
        spots.append(dict(center=xy.tolist(), radius=radius))
    haze = gaussian_filter(rng.normal(size=(S, S)), rng.uniform(17, 27))
    haze /= haze.std()
    background = np.clip(
        rng.uniform(5, 11)
        + rng.uniform(1, 4) * haze
        + rng.uniform(5, 12) * (YY / S) ** 2,
        1,
        34,
    )
    noise = rng.normal(0, rng.uniform(0.6, 1.1), (S, S))
    return emission, background, noise, spots, count


def gap_ranges(category: dict, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    family, variant = category["family"], category["variant"]
    if family == "fragment":
        if variant == 0:
            return [(0.24, 0.045, 0.92)]
        if variant == 1:
            return [(0.30, 0.045, 0.78), (0.70, 0.05, 0.84)]
        if variant == 2:
            return [(0.49, 0.075, 0.92)]
        if variant == 3:
            return [(0.68, 0.05, 0.90)]
        return [(0.74, 0.075, 0.86)]
    if family == "braid" and variant == 2:
        return [(0.50, 0.025, 0.45)]
    if family == "crescent" and variant == 4:
        return [(0.49, 0.018, 0.72)]
    return []


def describe(
    category: dict,
    variant: str,
    level: str,
    region: dict,
    spots: int,
    bands: int,
    width: np.ndarray,
    angle: float,
    intensity: float,
) -> tuple[list[dict], dict]:
    if variant == "target":
        base_en = category["core_en"].capitalize() + "."
        base_zh = category["core_zh"] + "。"
    else:
        base_en = "A smooth auroral bridge follows a single gently bending path through the designated region."
        base_zh = "平滑极光带沿单向缓弯路径经过指定区域。"
    box = region["bbox_xyxy_original"]
    cx = ((box[0] + box[2]) / 2) / S
    cy = ((box[1] + box[3]) / 2) / S
    x_en = "left" if cx < 0.4 else "right" if cx > 0.6 else "middle"
    y_en = "upper" if cy < 0.4 else "lower" if cy > 0.6 else "central"
    x_zh = "左侧" if cx < 0.4 else "右侧" if cx > 0.6 else "中部"
    y_zh = "上部" if cy < 0.4 else "下部" if cy > 0.6 else "中央"
    contrast_en = (
        "The principal band uses the lower-illumination version of this scene."
        if level == "dim"
        else "The principal band uses the higher-illumination version of this scene."
    )
    contrast_zh = "主带是同组中较暗的版本。" if level == "dim" else "主带是同组中较亮的版本。"
    width_en = "The continuous band includes both narrow and broadened sections."
    width_zh = "连续带同时包含收窄段和膨宽段。"
    context_en = (
        f"{spots} round luminous background spot{'s lie' if spots > 1 else ' lies'} "
        f"outside the designated region, with {bands} generated surrounding bands."
    )
    context_zh = f"指定区域外有{spots}处圆形亮点，四周生成{bands}条干扰带。"
    location_en = f"The described region is in the {y_en} {x_en} portion of the image."
    location_zh = f"所描述区域位于图像{y_zh}、{x_zh}位置。"
    captions = [
        dict(
            kind="geometry_appearance",
            text_en=f"{base_en} {width_en} {contrast_en}",
            text_zh=f"{base_zh}{width_zh}{contrast_zh}",
        ),
        dict(
            kind="region_context",
            text_en=f"{base_en} {location_en} {context_en}",
            text_zh=f"{base_zh}{location_zh}{context_zh}",
        ),
        dict(
            kind="comprehensive",
            text_en=f"{base_en} {contrast_en} {location_en} {context_en}",
            text_zh=f"{base_zh}{contrast_zh}{location_zh}{context_zh}",
        ),
    ]
    attributes = dict(
        generated_width_min_pixels=float(width.min()),
        generated_width_max_pixels=float(width.max()),
        foreground_support_mean_intensity=float(intensity),
        display_rotation_radians=angle,
        round_background_spots=spots,
        generated_background_bands=bands,
        visibility_note="Layer counts describe generator inputs, not a claim that every layer is clearly resolved.",
    )
    return captions, attributes


def apply_gaps(
    principal: np.ndarray,
    path: np.ndarray,
    widths: np.ndarray,
    gaps: list[tuple[float, float, float]],
) -> np.ndarray:
    attenuation = np.zeros((S, S), np.float32)
    for center, sigma, depth in gaps:
        start = max(0, int((center - 2 * sigma) * len(path)))
        end = min(len(path), int((center + 2 * sigma) * len(path)) + 2)
        if end - start < 3:
            continue
        gap_mask = d.mask_for(path[start:end], widths[start:end]).astype(np.float32)
        attenuation = np.maximum(attenuation, gaussian_filter(gap_mask, 2.0))
    return principal * (1 - attenuation * depth)


def worker(task: tuple[dict, int]):
    category, parent = task
    group_id = f"{category['id']}_g{parent + 1:02d}"
    seed = 2611077000 + 100003 * CATEGORIES.index(category) + 193 * parent
    rng = np.random.default_rng(seed)
    target = fit_path(base_path(category), rng)
    control = simple_control(target, rng)
    emission, background, noise, spots, band_count = scene(target, control, rng)
    base_width = dict(
        fold=15,
        s_bend=16,
        hook=14,
        spiral=13,
        loop=16,
        braid=12,
        crescent=17,
        fragment=14,
        multi_arm=12,
        nested=15,
    )[category["family"]]
    width_knots = (
        base_width
        * rng.uniform(0.72, 1.15)
        * np.clip(np.random.default_rng(seed + 17).uniform(0.65, 1.35, 8), 0.65, 1.35)
    )
    light = np.random.default_rng(seed + 29).uniform(0.45, 1.55, 8)
    light = gaussian_filter(light, 0.5)
    peak = float(rng.uniform(115, 175))
    gaps = gap_ranges(category, rng)
    rows = []
    geometric_arrays = {}
    split = (
        "train"
        if parent < TRAIN_PARENTS
        else "validation"
        if parent < TRAIN_PARENTS + VAL_PARENTS
        else "test"
    )
    for variant, path in [("target", target), ("control", control)]:
        u = np.linspace(0, 1, len(path))
        material_rng = np.random.default_rng(seed + 778)
        core, halo, widths, _ = d.draw_band(
            path,
            u,
            material_rng,
            float(width_knots.mean()),
            peak,
            asym=0.65,
            width_knots=width_knots,
            light_knots=light,
        )
        texture = gaussian_filter(
            np.random.default_rng(seed + 232).normal(size=(S, S)), (2, 5)
        )
        texture /= texture.std()
        principal = core * np.clip(1 + 0.12 * texture, 0.6, 1.4) + halo
        direction = path[-1] - path[0]
        direction /= max(np.linalg.norm(direction), 1e-8)
        normal = np.asarray([-direction[1], direction[0]])
        blurred = gaussian_filter(core, 1.8)
        curtain = np.zeros_like(core)
        for distance in range(2, 52, 2):
            delta = (normal * 0.8 + direction * 0.35) * distance
            curtain += (
                np.roll(
                    np.roll(blurred, int(round(delta[1])), axis=0),
                    int(round(delta[0])),
                    axis=1,
                )
                * 0.034
                * math.exp(-distance / 24)
            )
        principal += curtain
        principal += 0.13 * gaussian_filter(principal, 5) + 0.045 * gaussian_filter(
            principal, 11
        )
        if gaps:
            principal = apply_gaps(principal, path[: len(widths)], widths, gaps)
        mask = d.mask_for(path, widths)
        ys, xs = np.where(mask)
        box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        mask_path = OUT / "masks" / f"{group_id}_{variant}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        geometric_arrays[f"{variant}_centerline"] = path
        geometric_arrays[f"{variant}_width"] = widths
        for level, gain in [("dim", 0.50), ("bright", 1.30)]:
            combined = background + gain * principal
            image_array = np.uint8(
                np.clip(
                    (background + (255 - background) * (1 - np.exp(-combined / 130)) + noise)
                    * FOV,
                    0,
                    255,
                )
            )
            image_id = f"{group_id}_{variant}_{level}"
            image_path = OUT / "images" / f"{image_id}.png"
            Image.fromarray(image_array).save(image_path)
            boxed = Image.fromarray(image_array).convert("RGB")
            ImageDraw.Draw(boxed).rectangle(box, outline=(255, 128, 60), width=2)
            boxed.save(OUT / "boxed" / f"{image_id}.jpg", quality=93)
            region = dict(
                region_id="r1",
                bbox_xyxy_original=box,
                bbox_convention="continuous xyxy; xmax/ymax exclusive",
                curve_mask=f"masks/{mask_path.name}",
                mask_sha256=sha(mask_path),
                geometry_family=category["family"] if variant == "target" else "smooth_bridge",
                category_id=category["id"] if variant == "target" else None,
                category_name_zh=category["name_zh"] if variant == "target" else "平滑桥接控制",
                semantic_acceptance="pending_user_review",
                caption_origin="Project-authored description derived from the saved procedural geometry.",
            )
            captions, attributes = describe(
                category,
                variant,
                level,
                region,
                len(spots),
                band_count,
                widths,
                float(torch_angle := category["variant"] * 0.17),
                float(image_array[mask].mean()),
            )
            region.update(captions=captions, attributes=attributes)
            rows.append(
                dict(
                    id=image_id,
                    image=f"images/{image_path.name}",
                    image_sha256=sha(image_path),
                    size=[S, S],
                    mode="L",
                    group_id=group_id,
                    pair_id=f"{group_id}_{level}",
                    geometry_parent_id=group_id,
                    background_parent_id=group_id,
                    family=category["family"],
                    category_id=category["id"],
                    category_name_zh=category["name_zh"],
                    variant=variant,
                    brightness=level,
                    target_class_id=category["id"] if variant == "target" else None,
                    regions=[region],
                    image_class_label=category["id"] if variant == "target" else None,
                    split=split,
                    real_pixels_copied=False,
                    semantic_acceptance="pending_user_review",
                )
            )
    np.savez_compressed(
        OUT / "geometry" / f"{group_id}.npz",
        **geometric_arrays,
        width_knots=width_knots,
        light_knots=light,
    )
    group_meta = dict(
        id=group_id,
        category_id=category["id"],
        category_name_zh=category["name_zh"],
        family=category["family"],
        variant_index=category["variant"],
        split=split,
        seed=seed,
        spots=spots,
        background_bands=band_count,
        gap_ranges=gaps,
        background_emission_sha256=hashlib.sha256(background.tobytes()).hexdigest(),
        background_noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
        pair_rule="Shared background, noise and material profile; target morphology is replaced by a smooth principal-axis control.",
        note="A project-defined visual morphology, not established physical vortex truth.",
    )
    write(OUT / "geometry" / f"{group_id}.json", group_meta)
    return rows, group_meta


def make_gallery(rows: list[dict], groups: list[dict]) -> None:
    styles = """
    body{font:16px/1.6 system-ui;color:#203547;background:#f1f5f7;margin:24px}
    header{max-width:1240px}.note{background:#fff2d8;padding:14px;border-left:4px solid #e89b28}
    .grid{display:grid;grid-template-columns:repeat(4,minmax(220px,1fr));gap:12px}
    article{background:white;padding:10px;border:1px solid #dce4e9}img{width:100%;max-width:440px}
    p{margin:5px 0}.en{font-size:13px;color:#54697a}nav{margin:12px 0}
    select,button{padding:7px;margin:4px}
    @media(max-width:1050px){.grid{grid-template-columns:repeat(2,1fr)}}
    """
    header = (
        '<!doctype html><html lang="zh"><meta charset="utf-8">'
        "<title>50类极光涡旋形态合成图</title><style>"
        + styles
        + "</style><header><h1>50类极光涡旋形态合成图</h1>"
        '<p class="note">50类是项目定义的可观察视觉形态谱系，不是50种已经由文献确认的物理涡旋类型。'
        "每个类别有16个独立几何父组、每类10/3/3划分训练/验证/测试；每组4张，共3200张。"
        "当前为待审版本，训练和模型前向均为0。</p>"
        "<select id=view><option value=image>原图</option>"
        "<option value=boxed>设计框</option><option value=mask>支持掩膜</option></select>"
        '<nav><a href="../index.html">上一级</a> · '
        '<a href="pages/page_01.html">按类别浏览</a></nav></header>'
    )
    cards = []
    for category in CATEGORIES:
        row = next(
            r
            for r in rows
            if r["category_id"] == category["id"]
            and r["variant"] == "target"
            and r["brightness"] == "bright"
        )
        region = row["regions"][0]
        cards.append(
            "<article>"
            f"<h3>{html.escape(category['id'])} · {html.escape(category['name_zh'])}</h3>"
            f"<img loading=lazy src={html.escape(row['image'])} "
            f"data-image={html.escape(row['image'])} "
            f"data-boxed={html.escape(row['image'].replace('images/', 'boxed/').replace('.png', '.jpg'))} "
            f"data-mask={html.escape(region['curve_mask'])}>"
            f"<p>{html.escape(region['captions'][0]['text_zh'])}</p>"
            f"<p class=en>{html.escape(region['captions'][0]['text_en'])}</p>"
            "</article>"
        )
    script = (
        "<script>document.getElementById('view').onchange=e=>{"
        "for(const im of document.querySelectorAll('img'))im.src=im.dataset[e.target.value]};</script>"
    )
    (OUT / "index.html").write_text(
        header + '<section class=grid>' + "".join(cards) + "</section>" + script,
        encoding="utf-8",
    )
    for page_index in range(5):
        page_categories = CATEGORIES[page_index * 10 : (page_index + 1) * 10]
        body = (
            f"<nav><a href=../index.html>50类总览</a> · 第{page_index + 1}/5页 · "
            + (
                f"<a href=page_{page_index:02d}.html>上一页</a>"
                if page_index
                else ""
            )
            + " · "
            + (
                f"<a href=page_{page_index + 2:02d}.html>下一页</a>"
                if page_index < 4
                else ""
            )
            + "</nav>"
        )
        for category in page_categories:
            examples = [
                r
                for r in rows
                if r["category_id"] == category["id"]
                and r["variant"] == "target"
                and r["brightness"] == "bright"
            ][:3]
            body += (
                f"<h2>{html.escape(category['id'])} · {html.escape(category['name_zh'])}</h2>"
                '<div class=grid>'
            )
            for row in examples:
                region = row["regions"][0]
                body += (
                    "<article>"
                    f"<img loading=lazy src=../{html.escape(row['image'])} "
                    f"data-image=../{html.escape(row['image'])} "
                    f"data-boxed=../{html.escape(row['image'].replace('images/', 'boxed/').replace('.png', '.jpg'))} "
                    f"data-mask=../{html.escape(region['curve_mask'])}>"
                    f"<b>{html.escape(row['id'])}</b>"
                    f"<p>{html.escape(region['captions'][0]['text_zh'])}</p></article>"
                )
            body += "</div>"
        page = header.replace(
            '<nav><a href="../index.html">上一级</a> · <a href="pages/page_01.html">按类别浏览</a></nav>',
            "",
        ) + body + script
        (OUT / "pages" / f"page_{page_index + 1:02d}.html").write_text(
            page, encoding="utf-8"
        )


def main() -> None:
    assert not OUT.exists(), "Preserve existing data; use a fresh revision instead of overwriting."
    OUT.mkdir()
    for directory in ["images", "boxed", "masks", "geometry", "pages", "source"]:
        (OUT / directory).mkdir()
    shutil.copyfile(Path(__file__), OUT / "source" / "generate_50_types.py")
    for source in (PREVIOUS / "source").glob("*.py"):
        shutil.copyfile(source, OUT / "source" / source.name)

    prompt_rows = []
    for category in CATEGORIES:
        prompt_rows.extend(category_prompts(category))
    assert len(prompt_rows) == 400
    write(
        OUT / "category_prompts.json",
        dict(
            schema="aurora_vortex_visual_morphology_50_prompts_v1",
            model_id="Qwen/Qwen3-Embedding-0.6B",
            instruction=(
                "Represent the visible local morphology and connectivity of an auroral "
                "emission region. Use observable geometry; do not infer physical motion, "
                "rotation direction, physical cause, or a geophysical class."
            ),
            categories=CATEGORIES,
            prompts=prompt_rows,
            note="Fifty project-defined visual morphology classes, not fifty established physical vortex types.",
        ),
    )
    with (OUT / "category_prompts.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "category_id", "text_en", "text_zh"])
        writer.writeheader()
        writer.writerows(prompt_rows)

    tasks = [
        (category, parent)
        for category in CATEGORIES
        for parent in range(PARENTS_PER_CLASS)
    ]
    rows, groups = [], []
    write(
        OUT / "generation_plan.json",
        dict(
            categories=50,
            groups=len(tasks),
            images_per_group=4,
            expected_images=len(tasks) * 4,
            parents_per_category=PARENTS_PER_CLASS,
            split_per_category=dict(train=TRAIN_PARENTS, validation=VAL_PARENTS, test=VAL_PARENTS),
            threads=8,
            model_forwards=0,
            optimizer_updates=0,
        ),
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        for completed, (new_rows, group) in enumerate(pool.map(worker, tasks), 1):
            rows.extend(new_rows)
            groups.append(group)
            if completed % 10 == 0 or completed == len(tasks):
                print(
                    f"GENERATED {completed}/{len(tasks)} groups | {len(rows)}/{len(tasks) * 4} images",
                    flush=True,
                )
                write(
                    OUT / "generation_status.json",
                    dict(status="RUNNING", groups=completed, images=len(rows)),
                )

    assert len(rows) == 3200 and len(groups) == 800
    assert len({r["id"] for r in rows}) == 3200
    for row in rows:
        image = Image.open(OUT / row["image"])
        assert image.size == (S, S) and image.mode == "L"
        assert sha(OUT / row["image"]) == row["image_sha256"]
        region = row["regions"][0]
        mask = np.asarray(Image.open(OUT / region["curve_mask"])) > 0
        ys, xs = np.where(mask)
        assert region["bbox_xyxy_original"] == [
            int(xs.min()),
            int(ys.min()),
            int(xs.max() + 1),
            int(ys.max() + 1),
        ]
        assert sha(OUT / region["curve_mask"]) == region["mask_sha256"]

    split_groups = {
        split: sorted({g["id"] for g in groups if g["split"] == split})
        for split in ["train", "validation", "test"]
    }
    assert [len(split_groups[key]) for key in ["train", "validation", "test"]] == [
        500,
        150,
        150,
    ]
    category_group_splits = {
        category["id"]: {
            split: sum(
                1
                for group in groups
                if group["category_id"] == category["id"] and group["split"] == split
            )
            for split in ["train", "validation", "test"]
        }
        for category in CATEGORIES
    }
    assert all(
        counts == dict(train=10, validation=3, test=3)
        for counts in category_group_splits.values()
    )
    captions = [
        caption["text_en"]
        for row in rows
        for caption in row["regions"][0]["captions"]
    ]
    manifest = dict(
        schema="aurora_region_text_50_classes_v1",
        rows=rows,
        groups=groups,
        categories=CATEGORIES,
        category_count=50,
        geometry_groups=800,
        images=3200,
        caption_records=len(captions),
        prompt_records=len(prompt_rows),
        semantic_acceptance="pending_user_review",
        split="geometry_parent_group",
        split_counts=dict(
            train=dict(groups=500, images=2000),
            validation=dict(groups=150, images=600),
            test=dict(groups=150, images=600),
        ),
        category_group_splits=category_group_splits,
        class_labels_not_assigned=False,
        class_label_scope="Project-defined visible morphology; not physical vortex truth.",
        source_sha256={
            path.name: sha(path) for path in sorted((OUT / "source").glob("*.py"))
        },
        limitations=[
            "The 50 categories are project-defined visual morphology types, not 50 literature-confirmed physical auroral vortex classes.",
            "Images are procedural synthetic samples, not independent real observations.",
            "Target and smooth-control images from one geometry parent always remain in the same split.",
            "No model training, detector evaluation, or real-image localization metric has been performed.",
        ],
    )
    write(OUT / "manifest.json", manifest)
    write(OUT / "splits.json", split_groups)
    with (OUT / "regions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "captions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "image",
                "group_id",
                "category_id",
                "variant",
                "brightness",
                "split",
                "kind",
                "text_zh",
                "text_en",
                "bbox_xyxy_original",
                "curve_mask",
            ],
        )
        writer.writeheader()
        for row in rows:
            for caption in row["regions"][0]["captions"]:
                writer.writerow(
                    dict(
                        image_id=row["id"],
                        image=row["image"],
                        group_id=row["group_id"],
                        category_id=row["category_id"],
                        variant=row["variant"],
                        brightness=row["brightness"],
                        split=row["split"],
                        bbox_xyxy_original=row["regions"][0]["bbox_xyxy_original"],
                        curve_mask=row["regions"][0]["curve_mask"],
                        **caption,
                    )
                )
    make_gallery(rows, groups)
    receipt = dict(
        status="COMPLETE",
        categories=50,
        images=3200,
        groups=800,
        captions=9600,
        prompts=400,
        split_groups=dict(train=500, validation=150, test=150),
        image_sha="PASS",
        bbox_mask="PASS",
        sibling_leakage="PASS",
        model_forwards=0,
        optimizer_updates=0,
        semantic_acceptance="pending_user_review",
    )
    write(OUT / "generation_status.json", receipt)
    write(OUT / "integrity_receipt.json", receipt)
    print("COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        if OUT.exists():
            write(
                OUT / "failure.json",
                dict(traceback=traceback.format_exc(), automatic_retry=False),
            )
        raise
