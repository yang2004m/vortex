"""CPU-only procedural curve pilot. No real pixels are copied into synthetic data."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter


BASE = Path(__file__).resolve().parent
ROOT = BASE / "pilot_v2_seed26"
REVIEW = BASE.parent / "automatic_annotation_321_20261101" / "scope_220"
SEED = 26
N = 440
SS = 2
MAX_BYTES = 256 * 1024**2
FONT = "C:/Windows/Fonts/msyh.ttc"
REFERENCE_IDS = ["I1e46d724d28c76aa3034", "Icefe37274e70e08382c3", "I4d0108cedaf2554bdb9c", "I110129396ff7146d44c8", "I4b6a09cd6010c562bc9b", "I424dd19594fc9fa2b3bb", "I43feb11c52dec2feb7be", "I841b12858dfd891f15a3"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def resample(points, count=420):
    points = np.asarray(points, dtype=float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    good = np.r_[True, np.diff(s) > 1e-10]
    s, points = s[good], points[good]
    u = np.linspace(0, s[-1], count)
    return np.stack([np.interp(u, s, points[:, i]) for i in range(2)], axis=1)


def normals(points):
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)


def local_curve(family, rng, index):
    params = {}
    if family == "s_curve":
        t = np.linspace(-1, 1, 600)
        amplitude = float(rng.uniform(0.70, 1.40))
        depth = float(rng.uniform(0.85, 1.45))
        asym = float(rng.uniform(-0.20, 0.20))
        linear = float(rng.uniform(-0.12, 0.32) if index < 12 else rng.uniform(0.45, 0.90))
        x = linear * t + amplitude * np.sin(np.pi * t) + asym * t**2
        y = depth * t + rng.uniform(-0.10, 0.10) * t**2
        points = np.c_[x, y]
        params.update(amplitude=amplitude, depth=depth, asymmetry=asym, linear_component=linear, construction="continuous asymmetric S or fold; x=k*t+a*sin(pi*t)+c*t^2, y=b*t+d*t^2")
    elif family == "spiral_curve":
        u = np.linspace(0, 1, 700)
        turns = float(rng.uniform(0.68, 0.94) if index < 8 else rng.uniform(1.04, 1.64))
        angle = u * turns * 2 * np.pi
        inner = float(rng.uniform(0.07, 0.18))
        if index % 2:
            radius = inner + (1 - inner) * u**1.25
            mode = "power-spaced open spiral"
        else:
            growth = float(rng.uniform(1.8, 2.7))
            radius = inner + (1 - inner) * (np.exp(growth * u) - 1) / (np.exp(growth) - 1)
            mode = "exponentially spaced spiral"
        points = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
        points[:, 1] *= float(rng.uniform(0.66, 1.02))
        params.update(turns=turns, inner_radius=inner, construction=mode)
    elif family == "ordinary_arc":
        t = np.linspace(-1, 1, 450)
        points = np.c_[t, rng.uniform(0.22, 0.65) * t**2]
        params.update(construction="ordinary single-curvature arc; not a claimed real-aurora negative")
    elif family == "crossing_curves":
        t = np.linspace(-1, 1, 450)
        points = np.c_[t, 0.30 * t + 0.12 * t**2]
        params.update(construction="two crossing simple curves without coherent roll-in")
    else:
        t = np.linspace(-1, 1, 450)
        points = np.c_[t, 0.17 * np.sin(np.pi * t)]
        params.update(construction="broken or separated shallow bend; procedural geometry negative only")
    return resample(points), params


def place(points, rng, family):
    points = points - (points.min(axis=0) + points.max(axis=0)) / 2
    span = np.ptp(points, axis=0).max()
    extent = float(rng.uniform(116, 208) if family != "spiral_curve" else rng.uniform(103, 190))
    points *= extent / span
    angle = float(rng.uniform(-np.pi, np.pi))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = points @ rot.T
    center = rng.uniform(162, 278, 2)
    points += center
    return points, {"max_extent_before_rotation": extent, "rotation_radians": angle, "center": center.tolist()}


def tube_mask(points, widths, keep=None):
    normal = normals(points)
    keep = np.ones(len(points), dtype=bool) if keep is None else keep
    mask = Image.new("L", (N * SS, N * SS))
    draw = ImageDraw.Draw(mask)
    indices = np.flatnonzero(keep)
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    for group in groups:
        if len(group) < 2:
            continue
        p = points[group]
        w = widths[group, None]
        no = normal[group]
        poly = np.r_[p + no * w / 2, (p - no * w / 2)[::-1]]
        draw.polygon([tuple(v * SS) for v in poly], fill=255)
        for i in (group[0], group[-1]):
            x, y = points[i] * SS
            r = widths[i] * SS / 2
            draw.ellipse((x-r, y-r, x+r, y+r), fill=255)
    return np.asarray(mask.resize((N, N), Image.Resampling.LANCZOS), dtype=np.float32) / 255


def extended_context(points, width, rng):
    segments = []
    for end in (0, -1):
        origin = points[end]
        delta = (points[0] - points[7]) if end == 0 else (points[-1] - points[-8])
        direction = delta / np.linalg.norm(delta)
        normal = np.array([-direction[1], direction[0]])
        t = np.linspace(0, float(rng.uniform(100, 190)), 180)
        bend = rng.uniform(-0.0023, 0.0023)
        q = origin + t[:, None] * direction + (bend * t**2)[:, None] * normal
        good = (q[:, 0] >= -30) & (q[:, 0] <= N + 30) & (q[:, 1] >= -30) & (q[:, 1] <= N + 30)
        q = q[good]
        if len(q) > 2:
            w = np.linspace(width, width * rng.uniform(0.6, 1.8), len(q))
            segments.append((q, w))
    return segments


def luminosity(points, widths, rng, keep=None):
    body = tube_mask(points, widths, keep)
    normal = normals(points)
    filaments = np.zeros_like(body)
    t = np.linspace(0, 1, len(points))
    for fraction in (-0.43, -0.22, 0.05, 0.31):
        wave = np.sin(t * rng.uniform(15, 33) + rng.uniform(0, 6.28)) * widths * 0.045
        q = points + normal * (fraction * widths + wave)[:, None]
        fmask = tube_mask(q, np.maximum(0.7, widths * rng.uniform(0.08, 0.18)), keep)
        filaments += fmask * rng.uniform(0.15, 0.35)
    fine = gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), (3.0, 1.0))
    coarse = gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), 10)
    coarse /= max(coarse.std(), 1e-6)
    modulation = np.clip(0.82 + 0.23 * coarse + fine * 0.5, 0.26, 1.5)
    core = (0.45 * body + 0.43 * filaments) * modulation
    glow = gaussian_filter(body, 4.8) * 0.30 + gaussian_filter(body, 13) * 0.15
    light = np.maximum(gaussian_filter(core, 1.15), 0) + glow
    return body, light


def background(rng):
    yy, xx = np.mgrid[:N, :N]
    r = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2)
    fov = np.clip((N / 2 - r) / 2.0, 0, 1)
    low = gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), 21)
    low /= max(low.std(), 1e-6)
    mid = gaussian_filter(rng.normal(0, 1, (N, N)).astype(np.float32), 4)
    mid /= max(mid.std(), 1e-6)
    bg = np.clip(rng.uniform(7, 16) + low * rng.uniform(1.5, 4.0) + mid * 0.7, 1, 32)
    return bg, fov


def continuous_bbox(mask):
    ys, xs = np.where(mask >= 0.5)
    if not len(xs):
        return None
    # The upper values are outer pixel edges; area uses (x2-x1)*(y2-y1).
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def build_record(family, index, number):
    seed = SEED * 100000 + number
    rng = np.random.default_rng(seed)
    points, params = local_curve(family, rng, index)
    points, placement = place(points, rng, family)
    params.update(placement)
    base_width = float(rng.uniform(10.5, 24.0))
    if family == "spiral_curve":
        u = np.linspace(0, 1, len(points))
        widths = base_width * (0.44 + 0.64 * u)
    else:
        u = np.linspace(0, 1, len(points))
        widths = base_width * (0.72 + 0.30 * np.sin(np.pi * u) + 0.12 * np.sin(5 * u + rng.uniform(0, 6.28)))
    keep = None
    if family == "disconnected_bend":
        keep = ~(((u > 0.30) & (u < 0.42)) | ((u > 0.66) & (u < 0.73)))
    body, light = luminosity(points, widths, rng, keep)
    all_body = body.copy()
    if family == "crossing_curves":
        center = np.array(params["center"])
        other = points - center
        other = other @ np.array([[0.1, -0.995], [0.995, 0.1]]).T + center
        other_body, other_light = luminosity(other, widths * 0.90, rng)
        all_body = np.maximum(all_body, other_body)
        light += other_light
    positive = family in ("s_curve", "spiral_curve")
    target = body if positive else np.zeros_like(body)
    bbox = continuous_bbox(target) if positive else None
    assert positive == (bbox is not None)
    context = []
    context_light = np.zeros_like(body)
    if family == "s_curve" and index % 3 != 0:
        for q, w in extended_context(points, float(widths[0]), rng):
            _, cl = luminosity(q, w, rng)
            context_light += cl * rng.uniform(0.65, 1.0)
            context.append(q.round(4).tolist())
    bg, fov = background(rng)
    background_curves = []
    if number % 4 != 0:
        tbg = np.linspace(-1.8, 1.8, 300)
        qbg = np.c_[tbg, rng.uniform(0.17, 0.36) * tbg**2]
        qbg -= (qbg.min(axis=0) + qbg.max(axis=0)) / 2
        qbg *= rng.uniform(95, 145)
        abg = rng.uniform(-np.pi, np.pi)
        rbg = np.array([[np.cos(abg), -np.sin(abg)], [np.sin(abg), np.cos(abg)]])
        qbg = qbg @ rbg.T + rng.uniform(150, 310, 2)
        mbg = tube_mask(qbg, np.full(len(qbg), rng.uniform(8, 20)))
        bg += gaussian_filter(mbg, rng.uniform(7, 14)) * rng.uniform(28, 75)
        background_curves.append(qbg.round(4).tolist())
    intensity = float(rng.uniform(235, 390))
    clean = (7 + all_body * 210) * fov
    signal = intensity * (light + context_light)
    auroral = bg + signal
    auroral += rng.normal(0, rng.uniform(0.6, 1.3), (N, N))
    auroral *= fov
    clean = np.uint8(np.clip(clean, 0, 255))
    auroral = np.uint8(np.clip(auroral, 0, 255))
    prefix = {"s_curve": "S", "spiral_curve": "SP", "ordinary_arc": "NA", "crossing_curves": "NX", "disconnected_bend": "NB"}[family]
    image_id = f"{prefix}_{index + 1:03d}"
    target_mask = Image.fromarray(np.uint8(target >= 0.5) * 255)
    curve_mask = Image.fromarray(np.uint8(all_body >= 0.5) * 255)
    target_mask.save(ROOT / "masks" / f"{image_id}_target.png")
    curve_mask.save(ROOT / "masks" / f"{image_id}_rendered_curve.png")
    views = {}
    for domain, arr in (("clean", clean), ("auroral", auroral)):
        path = ROOT / "images" / domain / f"{image_id}.png"
        Image.fromarray(arr).save(path)
        views[domain] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
    if bbox:
        assert all(0 <= v <= N for v in bbox)
        assert 18 < bbox[0] < bbox[2] < N - 18 and 18 < bbox[1] < bbox[3] < N - 18
    params.update(base_width=base_width, exposure_scale=intensity)
    return {"id": image_id, "geometry_seed": seed, "pair_group_id": image_id, "width": N, "height": N,
            "curve_family": family, "shape_target_present": positive, "real_auroral_vortex_label": None,
            "bbox_xyxy_continuous": bbox, "centerline_xy": points.round(4).tolist(),
            "width_profile_pixels": widths.round(4).tolist(), "context_centerlines_xy": context,
            "background_arc_centerlines_xy": background_curves,
            "visible_parameter_ranges": "all centerline points" if keep is None else [[0, 0.30], [0.42, 0.66], [0.73, 1]],
            "target_mask": f"masks/{image_id}_target.png", "rendered_curve_mask": f"masks/{image_id}_rendered_curve.png",
            "parameters": params, "views": views,
            "target_extent_rule": "visible local core tube only; connected context tails and diffuse glow are excluded",
            "split": "UNASSIGNED_PILOT_DESIGN_SET", "human_quality_review": "pending"}


def preview(records, name, overlay=False):
    tile, gap, label_h = 280, 16, 42
    columns = 4
    rows = math.ceil(len(records) / columns)
    width = columns * tile + (columns + 1) * gap
    height = 90 + rows * (tile + label_h + gap)
    sheet = Image.new("RGB", (width, height), "#eef2f6")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT, 21)
    small = ImageFont.truetype(FONT, 17)
    title = {"S形曲线预览": "S形/局部折返 · 程序合成预览", "螺旋曲线预览": "开口卷入/螺旋 · 程序合成预览", "自动标注核对": "自动框与中心线 · 16个独立几何样本"}[name]
    draw.text((20, 15), title, fill="#20334a", font=font)
    draw.text((20, 49), "参考真实灰度极光的外观特征；非真实照片、非物理仿真。", fill="#526579", font=small)
    for i, rec in enumerate(records):
        image = Image.open(ROOT / rec["views"]["auroral"]["path"]).convert("RGB")
        if overlay:
            d = ImageDraw.Draw(image)
            if rec["bbox_xyxy_continuous"]:
                d.rectangle(rec["bbox_xyxy_continuous"], outline="#ffdb57", width=2)
            d.line([tuple(p) for p in rec["centerline_xy"]], fill="#53e4f3", width=1)
        image = image.resize((tile, tile), Image.Resampling.LANCZOS)
        x = gap + (i % columns) * (tile + gap)
        y = 90 + (i // columns) * (tile + label_h + gap)
        sheet.paste(image, (x, y))
        subtype = {"s_curve": "S形", "spiral_curve": "螺旋", "ordinary_arc": "普通弧", "crossing_curves": "交叉", "disconnected_bend": "断裂弯曲"}[rec["curve_family"]]
        draw.text((x + 6, y + tile + 6), f'{rec["id"]}  {subtype}', fill="#20334a", font=small)
    path = ROOT / "previews" / f"{name}.png"
    sheet.save(path)
    return path.relative_to(ROOT).as_posix()


def export_coco(records):
    images, annotations = [], []
    iid = 0
    for rec in records:
        for domain, view in rec["views"].items():
            iid += 1
            images.append({"id": iid, "file_name": view["path"], "width": N, "height": N, "geometry_group_id": rec["id"], "render_domain": domain})
            box = rec["bbox_xyxy_continuous"]
            if box:
                x1, y1, x2, y2 = box
                mask = np.asarray(Image.open(ROOT / rec["target_mask"])) > 0
                annotations.append({"id": len(annotations) + 1, "image_id": iid, "category_id": 1 if rec["curve_family"] == "s_curve" else 2,
                                    "bbox": [x1, y1, x2-x1, y2-y1], "area": int(mask.sum()), "iscrowd": 0,
                                    "mask_file": rec["target_mask"], "geometry_group_id": rec["id"]})
    write_json(ROOT / "annotations_coco.json", {"info": {"description": "Procedural curve geometry pilot; category names are not physical vortex labels; no split assigned"},
               "images": images, "annotations": annotations, "categories": [{"id": 1, "name": "s_curve"}, {"id": 2, "name": "spiral_curve"}]})


def reference_receipt():
    manifest = json.loads((REVIEW / "data/manifest.json").read_text(encoding="utf-8"))
    byid = {r["id"]: r for r in manifest["records"]}
    result = []
    for ident in REFERENCE_IDS:
        record = byid[ident]
        src = Path(record["image_path"])
        assert sha(src) == record["sha256"]
        rev = sorted((REVIEW / "human_reviews" / ident).glob("revision_*.json"))[-1]
        h = json.loads(rev.read_text(encoding="utf-8"))
        assert h["status"] == "approved_complete" and h["decision"] == "target_present"
        result.append({"image_id": ident, "index": record["index"], "filename": record["filename"], "source_path": str(src),
                       "source_sha256": record["sha256"], "review_revision_file": str(rev), "review_revision_sha256": sha(rev),
                       "use": "assistant visually inspected whole original; qualitative morphology/appearance reference only",
                       "copied_into_generated_pixels": False, "blind_test_eligible": False,
                       "future_split_rule": "This reference and its observation-event/parent/near-duplicate family are design/development exposed; do not silently use as unseen test."})
    write_json(ROOT / "reference_receipt.json", {"references": result,
               "observations": ["Asymmetric localized folds embedded in longer luminous ribbons", "uneven brightness and width, bright ridge with diffuse halo", "faint and saturated examples show ambiguous boundaries; no automatic physical inference"],
               "spiral_reference_boundary": "The eight inspected references primarily illustrate S/fold morphology; mathematical spirals are constructed rather than claimed fitted to a verified snail-shell reference.",
               "original_images_modified": False, "annotation_files_modified": False})


def main():
    if shutil.disk_usage(BASE).free < 20 * 1024**3:
        raise RuntimeError("Disk free space below 20 GiB guard")
    ROOT.mkdir(exist_ok=False)
    for sub in ("images/clean", "images/auroral", "masks", "previews"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    reference_receipt()
    records = []
    for family, count in (("s_curve", 24), ("spiral_curve", 24), ("ordinary_arc", 8), ("crossing_curves", 4), ("disconnected_bend", 4)):
        for index in range(count):
            records.append(build_record(family, index, len(records) + 1))
    write_json(ROOT / "geometry_manifest.json", {"schema": "procedural_auroral_shape_pilot_v2", "seed": SEED,
               "coordinate_system": "continuous original pixel xyxy; top-left origin; upper limits are outer edges; no +1 area correction",
               "geometry_count": len(records), "rendered_image_count": len(records) * 2, "generated_image_resolution": [N, N],
               "labels_are": "procedural curve geometry, not verified auroral-vortex physical labels", "records": records})
    export_coco(records)
    chosen_s = [records[i] for i in (0, 1, 4, 8, 12, 15, 19, 22)]
    chosen_sp = [records[24 + i] for i in (0, 3, 7, 9, 12, 15, 19, 22)]
    previews = [preview(chosen_s, "S形曲线预览"), preview(chosen_sp, "螺旋曲线预览"), preview(chosen_s + chosen_sp, "自动标注核对", True)]
    checks = []
    for rec in records:
        target = np.asarray(Image.open(ROOT / rec["target_mask"])) > 0
        assert continuous_bbox(target.astype(float)) == rec["bbox_xyxy_continuous"]
        for view in rec["views"].values():
            image = Image.open(ROOT / view["path"])
            assert image.size == (N, N) and image.mode == "L"
            assert sha(ROOT / view["path"]) == view["sha256"]
        checks.append({"id": rec["id"], "mask_box_consistency": "PASS", "image_shape_SHA": "PASS"})
    size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    if size > MAX_BYTES:
        raise RuntimeError("Generated pilot exceeds 256 MiB guard; retained outputs for audit")
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED, "geometry_count": len(records),
               "class_counts": dict(Counter(r["curve_family"] for r in records)), "rendered_image_count": len(records) * 2,
               "positive_rendered_images": 96, "empty_target_rendered_images": 32,
               "render_views_of_same_geometry_are_not_independent": True, "future_split": "UNASSIGNED; group clean/auroral views, augmentations and geometry near-duplicates together",
               "reference_images_and_events_design_exposed": True, "split_created": False,
               "real_pixels_in_synthetic_images": False, "physical_simulation": False,
               "training_started": False, "optimizer_updates": 0, "model_forwards": 0, "GPU_calls": 0,
               "artifact_bytes_before_receipt": size, "artifact_budget_bytes": MAX_BYTES,
               "revision": "v2: wider asymmetric ribbons, more visible S bends, variable brightness, contextual tails and diffuse background arcs",
               "checks": checks, "assistant_visual_review": "pending actual generated-image inspection", "human_quality_review": "pending",
               "preview_paths": previews, "generator_path": str(Path(__file__).resolve()), "generator_sha256": sha(Path(__file__).resolve())}
    write_json(ROOT / "generation_receipt.json", receipt)
    print(json.dumps({"output": str(ROOT), "geometry_count": len(records), "class_counts": receipt["class_counts"], "images": len(records) * 2, "bytes": size, "checks": "PASS", "previews": previews}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
