"""Generate a small review set with all-sky-image-like style.

Real images in 000/1 and 000/11 are used only to inspect style distributions.
Their pixels are not copied into the generated training candidates.
"""
from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
REVIEW = HERE.parent
GENERATOR = REVIEW / "区域文本真实形态12类_20261107" / "generate_12_real.py"
OUT = HERE / "dataset_v2"
S = 440
FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
spec = importlib.util.spec_from_file_location("real12_generator", GENERATOR)
g12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g12)
d = g12.d
PIXELS = np.c_[np.mgrid[:S, :S][1].ravel(), np.mgrid[:S, :S][0].ravel()]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def fov_mask(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    margin = float(rng.uniform(8, 22))
    inset = float(rng.uniform(78, 118))
    points = [
        (inset, margin),
        (S - inset, margin),
        (S - margin, inset),
        (S - margin, S - inset),
        (S - inset, S - margin),
        (inset, S - margin),
        (margin, S - inset),
        (margin, inset),
    ]
    image = Image.new("L", (S, S))
    ImageDraw.Draw(image).polygon(points, fill=255)
    mask = gaussian_filter(np.asarray(image, np.float32) / 255.0, 0.7)
    return mask, dict(points=points, margin=margin, inset=inset)


def cloud_background(rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    fields = []
    for sigma, weight in [
        (float(rng.uniform(28, 58)), float(rng.uniform(6, 18))),
        (float(rng.uniform(10, 24)), float(rng.uniform(2, 9))),
        (float(rng.uniform(4, 9)), float(rng.uniform(0.5, 3.0))),
    ]:
        value = gaussian_filter(rng.normal(size=(S, S)), sigma)
        value /= max(float(value.std()), 1e-8)
        fields.append(weight * value)
    cloud = np.sum(fields, axis=0)
    yy, xx = np.mgrid[:S, :S]
    direction = float(rng.uniform(-1, 1))
    gradient = (
        float(rng.uniform(-0.8, 0.8)) * (xx / S - 0.5)
        + direction * (yy / S - 0.5)
    )
    base = float(rng.uniform(3, 13))
    background = np.clip(base + cloud + float(rng.uniform(2, 10)) * gradient, 0, 55)
    meta = dict(
        base=base,
        cloud_mean=float(cloud.mean()),
        cloud_std=float(cloud.std()),
        gradient=direction,
    )
    return background.astype(np.float32), meta


def organic_path(path: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    q = np.asarray(path, dtype=float).copy()
    tangent = np.gradient(q, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    low = gaussian_filter1d(rng.normal(size=len(q)), 28)
    low /= max(float(low.std()), 1e-8)
    medium = gaussian_filter1d(rng.normal(size=len(q)), 9)
    medium /= max(float(medium.std()), 1e-8)
    q += normal * low[:, None] * float(rng.uniform(4.0, 14.0))
    q += normal * medium[:, None] * float(rng.uniform(0.6, 2.4))
    return q


def broad_background_bands(
    rng: np.random.Generator, avoid_points: np.ndarray
) -> tuple[np.ndarray, int]:
    field = np.zeros((S, S), np.float32)
    tree = cKDTree(avoid_points)
    count = int(rng.integers(4, 9))
    for index in range(count):
        for _ in range(80):
            x0 = rng.uniform(30, 410)
            y0 = rng.uniform(55, 385)
            angle = rng.uniform(-0.45, 0.45) + (0 if rng.random() < 0.7 else np.pi / 2)
            length = rng.uniform(130, 360)
            curve = rng.uniform(-35, 35)
            t = np.linspace(-0.5, 0.5, 520)
            tangent = np.asarray([np.cos(angle), np.sin(angle)])
            normal = np.asarray([-tangent[1], tangent[0]])
            q = (
                np.asarray([x0, y0])
                + t[:, None] * length * tangent
                + curve * (t**2 - 0.08)[:, None] * normal
            )
            if tree.query(q, k=1)[0].min() > 14:
                break
        u = np.linspace(0, 1, len(q))
        core, halo, _, _ = d.draw_band(
            q,
            u,
            rng,
            float(rng.uniform(22, 58)),
            float(rng.uniform(2.5, 17)),
            asym=float(rng.uniform(-0.8, 0.8)),
        )
        field += 0.65 * core + 0.9 * halo
    return field, count


def apply_point_sources(
    image: np.ndarray,
    rng: np.random.Generator,
    fov: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    result = image.astype(np.float32).copy()
    records = []
    for _ in range(int(rng.integers(0, 5))):
        cx = float(rng.uniform(35, 405))
        cy = float(rng.uniform(35, 405))
        radius = float(rng.uniform(0.6, 2.4))
        amplitude = float(rng.uniform(12, 72))
        sigma = float(rng.uniform(0.7, 2.8))
        yy, xx = np.mgrid[:S, :S]
        distance = np.hypot(xx - cx, yy - cy)
        result += amplitude * np.exp(-0.5 * ((distance - radius) / sigma) ** 2) * fov
        records.append(dict(center=[cx, cy], radius=radius, amplitude=amplitude))
    return np.clip(result, 0, 255), records


def render_curve_structure(
    category: dict,
    structure: dict,
    rng: np.random.Generator,
    fov: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    paths = [organic_path(path, rng) for path in structure["paths"]]
    if category["id"] == "diffuse_patch":
        cx, cy = structure["patch_center"]
        rx, ry = structure["patch_radii"]
        angle = structure["patch_angle"]
        yy, xx = np.mgrid[:S, :S]
        dx, dy = xx - cx, yy - cy
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle)
        blob = np.exp(-0.5 * ((along / rx) ** 2 + (across / ry) ** 2))
        texture = gaussian_filter(rng.normal(size=(S, S)), (8, 18))
        texture /= max(float(texture.std()), 1e-8)
        emission = float(rng.uniform(50, 105)) * np.clip(
            blob * (1 + 0.35 * texture), 0, None
        )
        mask = blob > 0.24
        return emission, [mask], dict(background_bands=0)

    avoid = np.r_[*paths]
    emission = np.zeros((S, S), np.float32)
    masks = []
    details = []
    for path_index, path in enumerate(paths):
        tangent = np.gradient(path, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
        normal = np.c_[-tangent[:, 1], tangent[:, 0]]
        u = np.linspace(0, 1, len(path))
        base_width = float(rng.uniform(13, 32))
        width_knots = base_width * np.clip(
            gaussian_filter1d(rng.uniform(0.42, 1.5, 27), 1.0), 0.42, 1.65
        )
        peak = float(rng.uniform(105, 205))
        light = gaussian_filter1d(rng.uniform(0.18, 1.5, 33), 0.8)
        if rng.random() < 0.72:
            gap_center = float(rng.uniform(0.18, 0.82))
            gap_width = float(rng.uniform(0.018, 0.055))
            light *= 1 - float(rng.uniform(0.35, 0.8)) * np.exp(
                -0.5
                * (
                    (np.linspace(0, 1, len(light)) - gap_center)
                    / gap_width
                )
                ** 2
            )
        core, halo, widths, _ = d.draw_band(
            path,
            u,
            rng,
            base_width,
            peak,
            asym=float(rng.uniform(-0.35, 0.75)),
            width_knots=width_knots,
            light_knots=light,
        )
        principal = core + float(rng.uniform(0.45, 0.8)) * halo
        # Parallel filaments and width changes produce the layered structure
        # commonly visible in the supplied all-sky images.
        for filament in range(int(rng.integers(2, 6))):
            offset_amount = (
                float(rng.uniform(-20, 20))
                + 6 * np.sin(u * rng.uniform(2, 5) + rng.uniform(0, 2 * np.pi))
            )
            offset = normal * offset_amount[:, None]
            q = path + offset
            fcore, fhalo, _, _ = d.draw_band(
                q,
                u,
                rng,
                float(rng.uniform(1.2, 7.0)),
                peak * float(rng.uniform(0.04, 0.24)),
                asym=float(rng.uniform(-0.8, 0.8)),
            )
            principal += fcore + 0.45 * fhalo
        if category["id"] == "rayed_arc":
            ray, ray_mask = g12.ray_components(path, rng)
            principal += 0.7 * ray
            masks.append(d.mask_for(path, widths * 1.35) | ray_mask)
        else:
            masks.append(d.mask_for(path, widths * 1.35))
        emission += principal
        details.append(
            dict(
                path_index=path_index,
                width_mean=float(np.mean(widths)),
                width_min=float(np.min(widths)),
                width_max=float(np.max(widths)),
                peak=peak,
            )
        )
    if "core_center" in structure:
        cx, cy = structure["core_center"]
        yy, xx = np.mgrid[:S, :S]
        distance = np.hypot(xx - cx, yy - cy)
        core = np.exp(-0.5 * (distance / structure["core_radius"]) ** 2)
        emission += float(rng.uniform(60, 115)) * core
        masks = [np.logical_or.reduce(masks) | (core > 0.18)]
    background_bands, band_count = broad_background_bands(rng, avoid)
    emission += background_bands
    return emission, masks, dict(background_bands=band_count, layers=details)


def render_dark_curl(
    category: dict,
    structure: dict,
    rng: np.random.Generator,
    fov: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    path = organic_path(structure["paths"][0], rng)
    distance, _ = cKDTree(path).query(PIXELS)
    distance = distance.reshape(S, S)
    cloud = gaussian_filter(rng.normal(size=(S, S)), float(rng.uniform(18, 42)))
    cloud /= max(float(cloud.std()), 1e-8)
    diffuse = np.clip(
        float(rng.uniform(55, 95))
        + float(rng.uniform(10, 28)) * cloud
        + float(rng.uniform(35, 75)) * np.exp(-0.5 * (distance / 95) ** 2),
        0,
        None,
    )
    dark_profile = np.exp(-0.5 * (distance / float(rng.uniform(5, 12))) ** 2)
    emission = diffuse * (1 - float(rng.uniform(0.65, 0.88)) * dark_profile)
    mask = distance < float(rng.uniform(6, 13))
    return emission, [mask], dict(background_bands=0)


def render(category: dict, parent: int):
    seed = 2611081000 + 100003 * g12.CATEGORIES.index(category) + 193 * parent
    rng = np.random.default_rng(seed)
    structure = g12.build_structure(category, rng)
    fov, fov_meta = fov_mask(rng)
    if category["id"] == "dark_aurora_curl":
        emission, masks, structure_meta = render_dark_curl(
            category, structure, rng, fov
        )
    else:
        emission, masks, structure_meta = render_curve_structure(
            category, structure, rng, fov
        )
    background, background_meta = cloud_background(rng)
    # Local bloom and asymmetric smearing mimic optical/PSF effects without
    # forcing every target into a clean, uniformly bright curve.
    emission = (
        emission
        + 0.20 * gaussian_filter(emission, float(rng.uniform(2.0, 5.0)))
        + 0.24 * gaussian_filter(emission, float(rng.uniform(8.0, 18.0)))
    )
    exposure = float(rng.uniform(0.55, 1.55))
    gamma = float(rng.uniform(0.82, 1.35))
    image = background + (255 - background) * (
        1 - np.exp(-emission * exposure / 190)
    )
    image = np.clip(image, 0, 255)
    image = 255 * np.power(image / 255, gamma)
    band = gaussian_filter1d(rng.normal(size=S), 4)
    image += (1.1 + 0.5 * band)[None, :]
    noise_sigma = float(rng.uniform(1.0, 4.2))
    noise = rng.normal(0, noise_sigma, (S, S))
    noise += 0.35 * gaussian_filter(rng.normal(size=(S, S)), 2.0)
    image = np.clip(image + noise, 0, 255) * fov
    image, points = apply_point_sources(image, rng, fov)
    boxes = []
    for mask in masks:
        ys, xs = np.where(mask)
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)])
    return (
        seed,
        np.uint8(np.clip(image, 0, 255)),
        masks,
        boxes,
        dict(
            fov=fov_meta,
            background=background_meta,
            structure=structure_meta,
            exposure=exposure,
            gamma=gamma,
            noise_sigma=noise_sigma,
            point_sources=points,
        ),
    )


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    assert not OUT.exists(), "Preserve existing preview; create another revision."
    OUT.mkdir()
    for folder in ["images", "boxed", "masks"]:
        (OUT / folder).mkdir()
    rows = []
    for category in g12.CATEGORIES:
        for parent in range(3):
            group_id = f"{category['id']}_realstyle_{parent + 1:02d}"
            seed, image, masks, boxes, meta = render(category, parent)
            image_path = OUT / "images" / f"{group_id}.jpg"
            Image.fromarray(image).save(image_path, quality=91, subsampling=2)
            boxed = Image.fromarray(image).convert("RGB")
            draw = ImageDraw.Draw(boxed)
            for box in boxes:
                draw.rectangle(box, outline=(255, 128, 60), width=2)
            boxed.save(OUT / "boxed" / f"{group_id}.jpg", quality=91, subsampling=2)
            regions = []
            for index, (mask, box) in enumerate(zip(masks, boxes), 1):
                mask_path = OUT / "masks" / f"{group_id}_r{index}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                regions.append(
                    dict(
                        region_id=f"r{index}",
                        bbox_xyxy_original=box,
                        curve_mask=f"masks/{mask_path.name}",
                        mask_sha256=sha(mask_path),
                    )
                )
            rows.append(
                dict(
                    id=group_id,
                    category_id=category["id"],
                    category_name_zh=category["name_zh"],
                    image=f"images/{image_path.name}",
                    image_sha256=sha(image_path),
                    seed=seed,
                    regions=regions,
                    render=meta,
                )
            )
            print("GENERATED", group_id, flush=True)
    write(
        OUT / "manifest.json",
        dict(
            rows=rows,
            categories=g12.CATEGORIES,
            images=len(rows),
            note="Style-review only. Generated images do not copy reference pixels.",
        ),
    )
    styles = """
    body{font:16px/1.6 system-ui;background:#eef3f5;color:#1f3547;margin:22px}
    .grid{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:14px}
    article{background:#fff;padding:10px;border:1px solid #d7e0e5}img{width:100%;max-width:440px}
    .note{background:#fff1d6;padding:12px}select{padding:7px}@media(max-width:900px){.grid{grid-template-columns:1fr}}
    """
    cards = []
    for category in g12.CATEGORIES:
        for row in [row for row in rows if row["category_id"] == category["id"]]:
            region = row["regions"][0]
            cards.append(
                "<article>"
                f"<h3>{html.escape(category['name_zh'])}</h3>"
                f"<img loading=lazy src={row['image']} data-image={row['image']} "
                f"data-boxed={row['image'].replace('images/', 'boxed/')} "
                f"data-mask={region['curve_mask']}>"
                f"<p>{html.escape(row['id'])}</p>"
                f"<p>曝光 {row['render']['exposure']:.2f}，噪声 {row['render']['noise_sigma']:.2f}</p>"
                "</article>"
            )
    page = (
        '<!doctype html><html lang="zh"><meta charset="utf-8">'
        "<title>真实风格涡旋极光预览</title><style>"
        + styles
        + "</style><h1>真实风格涡旋极光预览</h1>"
        '<p class="note">36张候选风格样图。参考000/1与000/11的真实外观，仅模仿视场、背景、纹理、噪声和光学响应，没有复制参考图像素。'
        "当前仅用于视觉验收，未进入训练。</p>"
        "<select id=view><option value=image>原图</option><option value=boxed>设计框</option>"
        "<option value=mask>支撑区域</option></select>"
        '<div class="grid">'
        + "".join(cards)
        + "</div><script>document.getElementById('view').onchange=e=>{"
        "for(const im of document.querySelectorAll('img'))im.src=im.dataset[e.target.value]};</script>"
    )
    (OUT / "index.html").write_text(page, encoding="utf-8")
    write(
        OUT / "receipt.json",
        dict(
            status="PASS",
            images=len(rows),
            categories=12,
            images_per_category=3,
            model_forwards=0,
            optimizer_updates=0,
            reference_dirs=[str(Path(r"C:\Users\DeepLearningGroup\Desktop\classification\000\1")), str(Path(r"C:\Users\DeepLearningGroup\Desktop\classification\000\11"))],
            pixels_copied_from_references=False,
        ),
    )


if __name__ == "__main__":
    main()
