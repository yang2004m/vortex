"""Generate 12 source-backed visible auroral morphology categories.

These are multi-label shape descriptions, not mutually exclusive physical
classes. Continuous geometry and appearance sampling is used; there are no
named sub-variant labels.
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
REVIEW = HERE.parent
FIFTY = REVIEW / "区域文本合成50类_20261107" / "generate_50_types.py"
OUT = HERE / "dataset"
S = 440
GROUPS_PER_CATEGORY = 48
TRAIN_GROUPS = 32
VAL_GROUPS = 8
THREADS = 8

spec = importlib.util.spec_from_file_location("fifty_generator", FIFTY)
g50 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g50)
d = g50.d
YY, XX = g50.YY, g50.XX
PIXELS = g50.PIXELS
FOV = g50.FOV
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)


# The source IDs refer to 涡旋极光专家知识_文献核验草案_20261026.md.
CATEGORIES = [
    dict(
        id="spiral",
        name_zh="极光螺旋",
        name_en="Auroral spiral",
        role="主要可见结构",
        core_zh="一条连续发光带围绕局部中心卷绕并连接外侧弯臂",
        core_en="a continuous luminous band winds around a local center and connects to an outer curved arm",
        source_ids=["S01", "S02", "S03", "S11"],
        evidence="Peer-reviewed observations use spiral for this visible structure; complete symmetry is not required.",
    ),
    dict(
        id="curl",
        name_zh="极光卷曲",
        name_en="Auroral curl",
        role="主要可见结构",
        core_zh="一段发光弧在局部弯入开放卷曲，但没有形成多圈完整螺旋",
        core_en="an auroral arc bends into an open local curl without forming a complete multi-turn spiral",
        source_ids=["S05", "S06", "S10", "S11"],
        evidence="Curl is used for observed curved arc structures; scale and terminology vary across studies.",
    ),
    dict(
        id="fold",
        name_zh="极光弧局部回折",
        name_en="Arc fold",
        role="主要可见结构",
        core_zh="发光带在局部折返到来向带段旁，折返段与主带保持可追踪关系",
        core_en="a luminous arc returns beside its incoming segment while the folded and main sections remain traceable",
        source_ids=["S01", "S11", "K11"],
        evidence="Small-scale arc distortions and folds are directly reported in auroral observations.",
    ),
    dict(
        id="ordinary_arc",
        name_zh="普通极光弧",
        name_en="Ordinary auroral arc",
        role="基础结构/困难负例",
        core_zh="一条连续平滑的极光弧没有局部回折、完整卷绕或明显螺旋中心",
        core_en="a continuous smooth auroral arc without a local returning fold or a complete wound center",
        source_ids=["S06", "S14"],
        evidence="A smooth arc is a standard observed structure and an important control against over-calling vortices.",
    ),
    dict(
        id="rayed_arc",
        name_zh="射线弧",
        name_en="Rayed arc",
        role="易混结构",
        core_zh="一条弧带连接多条细长射线，射线沿弧带局部延伸",
        core_en="an auroral arc connects to several narrow ray-like extensions along its local length",
        source_ids=["S06"],
        evidence="Rays and rayed arcs are directly distinguished from curls in multispectral observations.",
    ),
    dict(
        id="diffuse_patch",
        name_zh="弥散亮斑",
        name_en="Diffuse patch",
        role="非卷绕对照",
        core_zh="与周围相比更亮的弥散发光斑块，没有可追踪的连续卷绕光带",
        core_en="a brighter diffuse luminous patch without a traceable continuous wound ribbon",
        source_ids=["S06", "S14"],
        evidence="Patches are an observed form distinct from curls and arcs; brightness alone does not imply a spiral.",
    ),
    dict(
        id="omega_band",
        name_zh="Omega 带",
        name_en="Omega band",
        role="大尺度易混结构",
        core_zh="宽沿弧带形成大型U形或Omega形起伏，但主体仍表现为连续弧带",
        core_en="a broad arc forms a large U-shaped or Omega-shaped undulation while remaining a continuous band",
        source_ids=["S14", "S15"],
        evidence="Omega bands have dedicated morphology studies and can be confused with vortex-like shapes.",
    ),
    dict(
        id="multiple_spiral",
        name_zh="多螺旋/涡旋列",
        name_en="Multiple spirals",
        role="多目标结构",
        core_zh="同一视场内存在两个或更多相互分离的局部螺旋结构",
        core_en="two or more spatially separate local spiral structures appear in the same image",
        source_ids=["S03", "S12"],
        evidence="Observed examples include multiple adjacent structures; a bright spot alone is not counted as one.",
    ),
    dict(
        id="core_arms",
        name_zh="亮核加弯臂",
        name_en="Core and arms",
        role="螺旋组成特征",
        core_zh="较亮局部核心连接两条或更多向外延伸的弯曲发光臂",
        core_en="a brighter local core connects to two or more curved luminous arms extending outward",
        source_ids=["S08"],
        evidence="A bright core with connected curved arms has been reported in observed spiral morphology.",
    ),
    dict(
        id="hook_ear",
        name_zh="钩形或耳状臂",
        name_en="Hook or ear form",
        role="候选组成特征",
        core_zh="一条发光臂向开放暗区内折返，形成钩形或耳状轮廓",
        core_en="a luminous arm turns inward beside an open darker interior, forming a hooked or ear-like outline",
        source_ids=["S11"],
        evidence="Hook/ear-like arms are observed, but a single hook does not by itself prove a mature spiral.",
    ),
    dict(
        id="dark_gap_cavity",
        name_zh="暗间隙或暗腔",
        name_en="Dark gap or cavity",
        role="局部可见特征",
        core_zh="明亮发光带围绕一个明显暗腔，或在不同带段之间形成清楚暗间隙",
        core_en="a luminous band surrounds a clear dark cavity or contains a distinct dark gap between ribbon sections",
        source_ids=["S11"],
        evidence="Dark gaps and cavities are visible in observed spiral cases and remain local shape features.",
    ),
    dict(
        id="dark_aurora_curl",
        name_zh="暗极光卷曲",
        name_en="Dark auroral curl",
        role="暗结构/独立范围",
        core_zh="较亮弥散极光内部出现清楚变暗的卷曲或暗环轮廓",
        core_en="a distinctly darkened curl or ring-like outline appears within a brighter diffuse aurora",
        source_ids=["S19"],
        evidence="Institution descriptions report black curls and dark auroral structures; peer-reviewed evidence is weaker than for bright spirals.",
    ),
]
assert len(CATEGORIES) == 12 and len({c["id"] for c in CATEGORIES}) == 12


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value) -> None:
    g50.write(path, value)


def prompts_for(category: dict) -> list[dict]:
    en = [
        f"The visible local morphology is {category['core_en']}.",
        f"A single-frame auroral image shows {category['core_en']}.",
        f"The region contains {category['core_en']}.",
        f"For visible-shape comparison, focus on {category['core_en']}.",
        f"An auroral structure with traceable texture forms {category['core_en']}.",
        f"Observed without motion inference, the structure shows {category['core_en']}.",
        f"The local luminous geometry is {category['core_en']}.",
        f"A candidate shape description for the region is {category['core_en']}.",
    ]
    zh = [
        f"可观察到的局部形态是{category['core_zh']}。",
        f"单帧极光图像中出现了{category['core_zh']}。",
        f"该区域包含{category['core_zh']}。",
        f"比较可见形状时，应关注{category['core_zh']}。",
        f"具有可追踪纹理的极光结构呈现{category['core_zh']}。",
        f"不推断运动时，该结构显示{category['core_zh']}。",
        f"局部发光几何关系是{category['core_zh']}。",
        f"该区域可使用的候选形状描述是{category['core_zh']}。",
    ]
    return [
        dict(
            id=f"{category['id']}_prompt_{index + 1:02d}",
            category_id=category["id"],
            category_name_zh=category["name_zh"],
            text_en=en[index],
            text_zh=zh[index],
        )
        for index in range(8)
    ]


def canonical_spiral(rng: np.random.Generator, compact: bool = False) -> np.ndarray:
    turns = float(rng.uniform(2.4, 3.8) if compact else rng.uniform(1.8, 3.2))
    inner = float(rng.uniform(8, 25) if compact else rng.uniform(18, 38))
    outer = float(rng.uniform(52, 82) if compact else rng.uniform(65, 105))
    t = np.linspace(0, 1, 900)
    theta = float(rng.uniform(-0.5, 0.5)) + turns * np.pi * t
    radius = inner + outer * t ** float(rng.uniform(0.82, 1.08))
    q = np.c_[
        radius * np.cos(theta) * float(rng.uniform(0.92, 1.12)),
        radius * np.sin(theta) * float(rng.uniform(0.68, 0.94)),
    ]
    tail_angle = float(rng.uniform(-0.8, 0.8))
    rot = np.asarray(
        [[np.cos(tail_angle), -np.sin(tail_angle)], [np.sin(tail_angle), np.cos(tail_angle)]]
    )
    direction = q[-1] - q[-12]
    direction /= max(np.linalg.norm(direction), 1e-8)
    direction = rot @ direction
    tail, _ = d.smooth_curve(
        np.asarray([q[-1], q[-1] + 28 * direction, q[-1] + 72 * direction]), 240
    )
    return np.r_[q, tail[1:]]


def place_curve(
    q: np.ndarray,
    center: tuple[float, float],
    target_radius: float,
) -> np.ndarray:
    q = np.asarray(q, dtype=float).copy()
    q -= q.mean(0)
    q *= target_radius / max(np.linalg.norm(q, axis=1).max(), 1e-8)
    q += np.asarray(center)
    return q


def ordinary_arc(rng: np.random.Generator) -> np.ndarray:
    x = np.linspace(-1, 1, 900)
    y = float(rng.uniform(-0.55, 0.55)) * x + float(rng.uniform(0.18, 0.48)) * x**2
    return g50.fit_path(np.c_[x * 165, y * 135], rng)


def omega_band(rng: np.random.Generator) -> np.ndarray:
    x = np.linspace(-1, 1, 950)
    y = (
        float(rng.uniform(-0.10, 0.10)) * x
        + float(rng.uniform(0.62, 0.84))
        * np.exp(-((x - float(rng.uniform(-0.04, 0.04))) / 0.48) ** 2)
    )
    return g50.fit_path(np.c_[x * 168, y * 135], rng)


def fold_curve(rng: np.random.Generator) -> np.ndarray:
    points = np.asarray(d.SHAPES["fold"]["points"], dtype=float).copy()
    points[:, 0] *= float(rng.uniform(0.82, 1.08))
    points[:, 1] *= float(rng.uniform(0.78, 1.12))
    return g50.fit_path(g50.smooth(points), rng)


def curl_curve(rng: np.random.Generator) -> np.ndarray:
    q = g50.loop_path(
        float(rng.uniform(55, 82)),
        float(rng.uniform(42, 70)),
        float(rng.uniform(-0.25, 0.2)) * np.pi,
        float(rng.uniform(1.22, 1.58)) * np.pi,
    )
    direction = q[-1] - q[-12]
    direction /= max(np.linalg.norm(direction), 1e-8)
    tail, _ = d.smooth_curve(
        np.asarray([q[-1], q[-1] + 35 * direction, q[-1] + 92 * direction]), 220
    )
    return g50.fit_path(np.r_[q, tail[1:]], rng)


def hook_curve(rng: np.random.Generator) -> np.ndarray:
    points = np.asarray(d.SHAPES["hook"]["points"], dtype=float).copy()
    points[:, 0] *= float(rng.uniform(0.82, 1.1))
    points[:, 1] *= float(rng.uniform(0.78, 1.18))
    return g50.fit_path(g50.smooth(points), rng)


def cavity_curve(rng: np.random.Generator) -> np.ndarray:
    q = g50.loop_path(
        float(rng.uniform(70, 92)),
        float(rng.uniform(52, 76)),
        float(rng.uniform(-0.15, 0.15)) * np.pi,
        float(rng.uniform(1.72, 1.92)) * np.pi,
    )
    return g50.fit_path(q, rng)


def multiple_spirals(rng: np.random.Generator) -> list[np.ndarray]:
    first = canonical_spiral(rng, compact=True)
    second = canonical_spiral(rng, compact=True)
    first = place_curve(first, (float(rng.uniform(120, 155)), float(rng.uniform(190, 250))), float(rng.uniform(62, 78)))
    second = place_curve(second, (float(rng.uniform(285, 320)), float(rng.uniform(190, 250))), float(rng.uniform(62, 78)))
    return [first, second]


def core_arm_paths(rng: np.random.Generator) -> tuple[list[np.ndarray], np.ndarray, float]:
    center = np.asarray([float(rng.uniform(175, 265)), float(rng.uniform(180, 260))])
    count = int(rng.integers(3, 5))
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False) + float(rng.uniform(-0.25, 0.25))
    paths = []
    for angle in angles:
        length = float(rng.uniform(105, 155))
        bend = float(rng.uniform(-0.55, 0.55))
        endpoint = center + length * np.asarray([np.cos(angle), np.sin(angle)])
        midpoint = center + 0.55 * length * np.asarray(
            [np.cos(angle + bend), np.sin(angle + bend)]
        )
        path, _ = d.smooth_curve(np.asarray([center, midpoint, endpoint]), 420)
        paths.append(path)
    return paths, center, float(rng.uniform(12, 22))


def build_structure(category: dict, rng: np.random.Generator):
    category_id = category["id"]
    if category_id == "spiral":
        return dict(paths=[g50.fit_path(canonical_spiral(rng), rng)])
    if category_id == "curl":
        return dict(paths=[curl_curve(rng)])
    if category_id == "fold":
        return dict(paths=[fold_curve(rng)])
    if category_id in {"ordinary_arc", "rayed_arc"}:
        return dict(paths=[ordinary_arc(rng)], rays=category_id == "rayed_arc")
    if category_id == "diffuse_patch":
        center = np.asarray([float(rng.uniform(155, 285)), float(rng.uniform(155, 285))])
        return dict(
            paths=[],
            patch_center=center,
            patch_radii=np.asarray([float(rng.uniform(42, 76)), float(rng.uniform(30, 65))]),
            patch_angle=float(rng.uniform(-np.pi, np.pi)),
        )
    if category_id == "omega_band":
        return dict(paths=[omega_band(rng)])
    if category_id == "multiple_spiral":
        return dict(paths=multiple_spirals(rng))
    if category_id == "core_arms":
        paths, center, core_radius = core_arm_paths(rng)
        return dict(paths=paths, core_center=center, core_radius=core_radius)
    if category_id == "hook_ear":
        return dict(paths=[hook_curve(rng)])
    if category_id == "dark_gap_cavity":
        return dict(paths=[cavity_curve(rng)], gap=True)
    if category_id == "dark_aurora_curl":
        return dict(paths=[curl_curve(rng)], dark=True)
    raise ValueError(category_id)


def path_width(path: np.ndarray, rng: np.random.Generator, category_id: str):
    base = 8.5 if category_id in {"dark_aurora_curl", "dark_gap_cavity"} else float(rng.uniform(9, 17))
    knots = base * np.clip(
        np.random.default_rng(int(rng.integers(0, 2**31 - 1))).uniform(0.72, 1.3, 8),
        0.65,
        1.4,
    )
    return knots


def ray_components(path: np.ndarray, rng: np.random.Generator):
    field = np.zeros((S, S), np.float32)
    support = np.zeros((S, S), bool)
    indices = np.linspace(70, len(path) - 70, int(rng.integers(6, 11)), dtype=int)
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    normals = np.c_[-tangent[:, 1], tangent[:, 0]]
    for index in indices:
        direction = normals[index] * (1 if rng.random() < 0.75 else -1)
        length = float(rng.uniform(28, 88))
        line = path[index] + np.linspace(0, length, 70)[:, None] * direction
        u = np.linspace(0, 1, len(line))
        core, halo, _, _ = d.draw_band(
            line,
            u,
            rng,
            float(rng.uniform(0.8, 2.0)),
            float(rng.uniform(18, 44)),
            asym=0.2,
        )
        field += core + halo
        mask = d.mask_for(line, np.full(len(line), float(rng.uniform(0.8, 2.0))))
        support |= mask
    return field, support


def patch_components(structure: dict, rng: np.random.Generator):
    cx, cy = structure["patch_center"]
    rx, ry = structure["patch_radii"]
    angle = structure["patch_angle"]
    dx, dy = XX - cx, YY - cy
    along = dx * np.cos(angle) + dy * np.sin(angle)
    across = -dx * np.sin(angle) + dy * np.cos(angle)
    profile = np.exp(-0.5 * ((along / rx) ** 2 + (across / ry) ** 2))
    texture = gaussian_filter(rng.normal(size=(S, S)), (5, 9))
    texture /= max(texture.std(), 1e-8)
    field = profile * np.clip(1 + 0.18 * texture, 0.55, 1.4)
    mask = profile > 0.22
    return field, mask


def core_component(structure: dict):
    cx, cy = structure["core_center"]
    radius = structure["core_radius"]
    distance = np.hypot(XX - cx, YY - cy)
    return np.exp(-0.5 * (distance / radius) ** 2), distance <= radius


def caption_set(category: dict, level: str, region_index: int) -> list[dict]:
    base_en = category["core_en"].capitalize() + "."
    base_zh = category["core_zh"] + "。"
    contrast_en = (
        "The structure uses the lower-illumination version of this scene."
        if level == "dim"
        else "The structure uses the higher-illumination version of this scene."
    )
    contrast_zh = "该结构使用同组较暗亮度版本。" if level == "dim" else "该结构使用同组较亮亮度版本。"
    region_en = f" This is visible region {region_index} of the annotated structure."
    region_zh = f"这是已标注结构的第{region_index}个可见区域。"
    return [
        dict(kind="shape", text_en=base_en, text_zh=base_zh),
        dict(
            kind="shape_and_contrast",
            text_en=f"{base_en} {contrast_en}",
            text_zh=f"{base_zh}{contrast_zh}",
        ),
        dict(
            kind="region_and_shape",
            text_en=f"{base_en}{region_en}",
            text_zh=f"{base_zh}{region_zh}",
        ),
    ]


def worker(task: tuple[dict, int]):
    category, parent = task
    group_id = f"{category['id']}_g{parent + 1:02d}"
    seed = 2611079000 + 100003 * CATEGORIES.index(category) + 193 * parent
    rng = np.random.default_rng(seed)
    split = (
        "train"
        if parent < TRAIN_GROUPS
        else "validation"
        if parent < TRAIN_GROUPS + VAL_GROUPS
        else "test"
    )
    structure = build_structure(category, rng)
    paths = structure["paths"]
    all_points = (
        np.r_[*paths]
        if paths
        else np.asarray([[structure["patch_center"][0], structure["patch_center"][1]]])
    )
    scene_emission, background, noise, spots, band_count = g50.scene(
        all_points, all_points, rng
    )

    widths = [path_width(path, rng, category["id"]) for path in paths]
    path_masks = [
        d.mask_for(path, np.interp(np.linspace(0, 1, len(path)), np.linspace(0, 1, len(widths[index])), widths[index]))
        for index, path in enumerate(paths)
    ]
    region_supports = [mask.copy() for mask in path_masks]

    principal = np.zeros((S, S), np.float32)
    if category["id"] == "diffuse_patch":
        patch_field, patch_mask = patch_components(structure, rng)
        principal += 2.55 * patch_field
        region_supports = [patch_mask]
    else:
        for index, path in enumerate(paths):
            if category["id"] == "dark_aurora_curl":
                continue
            u = np.linspace(0, 1, len(path))
            core, halo, rendered_width, _ = d.draw_band(
                path,
                u,
                rng,
                float(np.mean(widths[index])),
                float(rng.uniform(120, 175)),
                asym=0.55,
                width_knots=widths[index],
                light_knots=np.clip(rng.uniform(0.55, 1.35, 8), 0.5, 1.4),
            )
            principal += core + 0.75 * halo
            path_masks[index] = d.mask_for(path, rendered_width)
            region_supports[index] = path_masks[index]
        if structure.get("rays"):
            ray_field, ray_mask = ray_components(paths[0], rng)
            principal += ray_field
            region_supports[0] |= ray_mask
        if "core_center" in structure:
            core_field, core_mask = core_component(structure)
            principal += 1.7 * core_field
            region_supports[0] |= core_mask
            region_supports = [np.logical_or.reduce(region_supports)]

    if category["id"] == "dark_gap_cavity":
        path = paths[0]
        center = np.asarray([path[:, 0].mean(), path[:, 1].mean()])
        rx = max(18.0, 0.58 * float(np.ptp(path[:, 0])))
        ry = max(14.0, 0.58 * float(np.ptp(path[:, 1])))
        cavity_profile = np.exp(-0.5 * (((XX - center[0]) / rx) ** 2 + ((YY - center[1]) / ry) ** 2))
        principal *= 1 - 0.76 * cavity_profile
        region_supports[0] = path_masks[0]

    region_masks = []
    region_boxes = []
    for index, support in enumerate(region_supports):
        ys, xs = np.where(support)
        if not len(xs):
            raise RuntimeError(f"Empty support: {group_id} region {index}")
        mask_path = OUT / "masks" / f"{group_id}_r{index + 1}.png"
        Image.fromarray(support.astype(np.uint8) * 255).save(mask_path)
        region_masks.append(mask_path)
        region_boxes.append(
            [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        )

    dark_field = None
    dark_mask = None
    if category["id"] == "dark_aurora_curl":
        path = paths[0]
        distance, _ = cKDTree(path).query(PIXELS)
        distance = distance.reshape(S, S)
        dark_mask = distance < max(5.0, float(np.mean(widths[0])) * 0.55)
        texture = gaussian_filter(
            np.random.default_rng(seed + 71).normal(size=(S, S)), 24
        )
        texture /= max(texture.std(), 1e-8)
        diffuse = (
            48
            + 64 * np.exp(-0.5 * (distance / 82.0) ** 2)
            + 9 * texture
        ) * FOV
        dark_attenuation = np.exp(-0.5 * (distance / 7.5) ** 2)
        dark_field = diffuse * (1 - 0.82 * dark_attenuation)
        region_supports[0] = dark_mask
        mask_path = OUT / "masks" / f"{group_id}_r1.png"
        Image.fromarray(dark_mask.astype(np.uint8) * 255).save(mask_path)
        region_masks = [mask_path]
        ys, xs = np.where(dark_mask)
        region_boxes = [[int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]]

    rows = []
    for level, gain in [("dim", 0.52), ("bright", 1.3)]:
        if category["id"] == "dark_aurora_curl":
            emission = dark_field * gain
        else:
            emission = scene_emission + gain * principal
        image = np.uint8(
            np.clip(
                (background + (255 - background) * (1 - np.exp(-np.maximum(emission, 0) / 130)) + noise)
                * FOV,
                0,
                255,
            )
        )
        image_id = f"{group_id}_{level}"
        image_path = OUT / "images" / f"{image_id}.png"
        Image.fromarray(image).save(image_path)
        boxed = Image.fromarray(image).convert("RGB")
        draw = ImageDraw.Draw(boxed)
        for box in region_boxes:
            draw.rectangle(box, outline=(255, 128, 60), width=2)
        boxed.save(OUT / "boxed" / f"{image_id}.jpg", quality=94)

        regions = []
        for region_index, (mask_path, box) in enumerate(
            zip(region_masks, region_boxes), 1
        ):
            regions.append(
                dict(
                    region_id=f"r{region_index}",
                    bbox_xyxy_original=box,
                    bbox_convention="continuous xyxy; xmax/ymax exclusive",
                    curve_mask=f"masks/{mask_path.name}",
                    mask_sha256=sha(mask_path),
                    category_id=category["id"],
                    category_name_zh=category["name_zh"],
                    semantic_role=category["role"],
                    captions=caption_set(category, level, region_index),
                    caption_origin="Project-authored description of the saved visible geometry.",
                )
            )
        rows.append(
            dict(
                id=image_id,
                image=f"images/{image_path.name}",
                image_sha256=sha(image_path),
                size=[S, S],
                mode="L",
                group_id=group_id,
                geometry_parent_id=group_id,
                background_parent_id=group_id,
                category_id=category["id"],
                category_name_zh=category["name_zh"],
                shape_labels=[category["id"]],
                brightness=level,
                regions=regions,
                split=split,
                semantic_acceptance="pending_user_review",
                real_pixels_copied=False,
            )
        )

    geometry = dict(
        group_id=group_id,
        category_id=category["id"],
        split=split,
        seed=seed,
        paths=[path.tolist() for path in paths],
        widths=[width.tolist() for width in widths],
        spots=spots,
        background_bands=band_count,
        background_emission_sha256=hashlib.sha256(scene_emission.tobytes()).hexdigest(),
        background_noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),
        note="Continuous geometry sampling only; no named sub-variant label.",
    )
    np.savez_compressed(
        OUT / "geometry" / f"{group_id}.npz",
        **{f"path_{index}": path for index, path in enumerate(paths)},
        **{f"width_{index}": width for index, width in enumerate(widths)},
    )
    write(OUT / "geometry" / f"{group_id}.json", geometry)
    return rows, dict(
        id=group_id,
        category_id=category["id"],
        split=split,
        regions=len(region_masks),
    )


def gallery(rows: list[dict]) -> None:
    styles = """
    body{font:16px/1.6 system-ui;color:#203547;background:#f1f5f7;margin:24px}
    header{max-width:1240px}.note{background:#fff2d8;padding:14px;border-left:4px solid #e89b28}
    .grid{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:14px}
    article{background:white;padding:12px;border:1px solid #dce4e9}img{width:100%;max-width:440px}
    p{margin:5px 0}.en{font-size:13px;color:#54697a}nav{margin:12px 0}
    select,button{padding:7px;margin:4px}
    @media(max-width:1000px){.grid{grid-template-columns:1fr}}
    """
    header = (
        '<!doctype html><html lang="zh"><meta charset="utf-8">'
        "<title>12类真实可观察极光形态</title><style>"
        + styles
        + "</style><header><h1>12类真实可观察极光形态</h1>"
        '<p class="note">这些是文献或观测资料支持的可见形状词条，不是50种人为变体，也不表示12种已确认的物理涡旋机制。'
        "每类有48个独立几何父组，按32/8/8组划分训练、验证、测试；每组建模不附加子类变体标签。"
        "真实图像中多个标签可以同时出现。</p>"
        "<select id=view><option value=image>原图</option>"
        "<option value=boxed>设计框</option><option value=mask>支撑区域</option></select>"
        '<nav><a href="../index.html">上一级</a> · '
        '<a href="all/index.html">全部1152张图</a> · '
        '<a href="category_prompts.csv">96条类别提示</a> · '
        '<a href="captions.csv">区域描述</a></nav></header>'
    )
    cards = []
    for category in CATEGORIES:
        row = next(
            row
            for row in rows
            if row["category_id"] == category["id"] and row["brightness"] == "bright"
        )
        region = row["regions"][0]
        cards.append(
            "<article>"
            f"<h3>{html.escape(category['name_zh'])} · {html.escape(category['name_en'])}</h3>"
            f"<p><b>{html.escape(category['role'])}</b></p>"
            f"<img loading=lazy src={html.escape(row['image'])} "
            f"data-image={html.escape(row['image'])} "
            f"data-boxed={html.escape(row['image'].replace('images/', 'boxed/').replace('.png', '.jpg'))} "
            f"data-mask={html.escape(region['curve_mask'])}>"
            f"<p>{html.escape(category['core_zh'])}。</p>"
            f"<p class=en>{html.escape(category['core_en'].capitalize())}.</p>"
            f"<p class=en>Evidence: {html.escape(', '.join(category['source_ids']))}</p>"
            "</article>"
        )
    script = (
        "<script>document.getElementById('view').onchange=e=>{"
        "for(const im of document.querySelectorAll('img'))im.src=im.dataset[e.target.value]};</script>"
    )
    (OUT / "index.html").write_text(
        header + '<section class="grid">' + "".join(cards) + "</section>" + script,
        encoding="utf-8",
    )


def main() -> None:
    assert not OUT.exists(), "Preserve existing output; use a new revision."
    OUT.mkdir()
    for directory in ["images", "boxed", "masks", "geometry", "source"]:
        (OUT / directory).mkdir()
    shutil.copyfile(Path(__file__), OUT / "source" / "generate_12_real.py")
    shutil.copyfile(FIFTY.parent / "generate_50_types.py", OUT / "source" / "one_shot_provenance_generator.py")
    for source in (REVIEW / "区域文本合成预览_20261107" / "source").glob("*.py"):
        shutil.copyfile(source, OUT / "source" / source.name)

    prompt_rows = []
    for category in CATEGORIES:
        prompt_rows.extend(prompts_for(category))
    assert len(prompt_rows) == 96
    prompt_doc = dict(
        schema="aurora_real_visible_morphology_12_prompts_v1",
        note="Twelve source-backed visible shape descriptors; multi-label and not mutually exclusive physical classes.",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        instruction=(
            "Represent the visible local morphology and connectivity of an auroral "
            "emission region. Use observable geometry; do not infer physical motion, "
            "rotation direction, scale, or formation mechanism."
        ),
        categories=CATEGORIES,
        prompts=prompt_rows,
    )
    write(OUT / "category_prompts.json", prompt_doc)
    with (OUT / "category_prompts.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "category_id", "category_name_zh", "text_en", "text_zh"],
        )
        writer.writeheader()
        writer.writerows(prompt_rows)

    tasks = [
        (category, parent)
        for category in CATEGORIES
        for parent in range(GROUPS_PER_CATEGORY)
    ]
    write(
        OUT / "generation_plan.json",
        dict(
            categories=12,
            groups=len(tasks),
            images_per_group=2,
            expected_images=len(tasks) * 2,
            split_per_category=dict(train=TRAIN_GROUPS, validation=VAL_GROUPS, test=VAL_GROUPS),
            threads=THREADS,
            model_forwards=0,
            optimizer_updates=0,
        ),
    )
    rows, groups = [], []
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        for completed, (new_rows, group) in enumerate(pool.map(worker, tasks), 1):
            rows.extend(new_rows)
            groups.append(group)
            if completed % 8 == 0 or completed == len(tasks):
                print(
                    f"GENERATED {completed}/{len(tasks)} groups | {len(rows)}/{len(tasks) * 2} images",
                    flush=True,
                )
                write(
                    OUT / "generation_status.json",
                    dict(status="RUNNING", groups=completed, images=len(rows)),
                )
    assert len(rows) == 1152 and len(groups) == 576
    for row in rows:
        image = Image.open(OUT / row["image"])
        assert image.size == (S, S) and image.mode == "L"
        assert sha(OUT / row["image"]) == row["image_sha256"]
        for region in row["regions"]:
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
        split: sorted({group["id"] for group in groups if group["split"] == split})
        for split in ["train", "validation", "test"]
    }
    assert [len(split_groups[split]) for split in ["train", "validation", "test"]] == [
        384,
        96,
        96,
    ]
    category_counts = {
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
        counts == dict(train=32, validation=8, test=8)
        for counts in category_counts.values()
    )
    caption_count = sum(len(region["captions"]) for row in rows for region in row["regions"])
    manifest = dict(
        schema="aurora_real_visible_morphology_12_v1",
        rows=rows,
        groups=groups,
        categories=CATEGORIES,
        category_count=12,
        geometry_groups=576,
        images=1152,
        captions=caption_count,
        prompts=96,
        label_policy="multi-label; categories may co-occur and are not mutually exclusive physical classes",
        semantic_acceptance="pending_user_review",
        split="geometry_parent_group",
        split_counts=dict(
            train=dict(groups=384, images=768),
            validation=dict(groups=96, images=192),
            test=dict(groups=96, images=192),
        ),
        category_group_splits=category_counts,
        source_ids_used=sorted(
            {source for category in CATEGORIES for source in category["source_ids"]}
        ),
        source_sha256={
            path.name: sha(path) for path in sorted((OUT / "source").glob("*.py"))
        },
        limitations=[
            "Synthetic images are not independent observed events.",
            "The 12 labels are visible shape descriptors, not confirmed physical mechanisms.",
            "Labels can co-occur; do not force one label per real image.",
            "Dark-aurora evidence is weaker and partly institution-level.",
            "No detector training or real-image localization evaluation has been performed.",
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
                "region_id",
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
            for region in row["regions"]:
                for caption in region["captions"]:
                    writer.writerow(
                        dict(
                            image_id=row["id"],
                            image=row["image"],
                            group_id=row["group_id"],
                            category_id=row["category_id"],
                            region_id=region["region_id"],
                            brightness=row["brightness"],
                            split=row["split"],
                            bbox_xyxy_original=region["bbox_xyxy_original"],
                            curve_mask=region["curve_mask"],
                            **caption,
                        )
                    )
    gallery(rows)
    receipt = dict(
        status="COMPLETE",
        categories=12,
        images=1152,
        groups=576,
        captions=caption_count,
        prompts=96,
        split_groups=dict(train=384, validation=96, test=96),
        category_group_splits=category_counts,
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
