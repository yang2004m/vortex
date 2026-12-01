from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy import ndimage


ROOT = Path(r"C:\Users\DeepLearningGroup\Desktop\classification")
OUT = Path(__file__).resolve().parent / "annotations"
DIRS = [ROOT / "000" / "1", ROOT / "000" / "11"]
CATEGORIES = [
    {"id": "spiral", "name": "极光螺旋"},
    {"id": "curl", "name": "极光卷曲"},
    {"id": "fold", "name": "极光弧局部回折"},
    {"id": "ordinary_arc", "name": "普通极光弧"},
    {"id": "rayed_arc", "name": "射线弧"},
    {"id": "diffuse_patch", "name": "弥散亮斑"},
    {"id": "omega_band", "name": "Omega 带"},
    {"id": "multiple_spiral", "name": "多螺旋/涡旋列"},
    {"id": "core_arms", "name": "亮核加弯臂"},
    {"id": "hook_ear", "name": "钩形或耳状臂"},
    {"id": "dark_gap_cavity", "name": "暗间隙或暗腔"},
    {"id": "dark_aurora_curl", "name": "暗极光卷曲"},
]


def threshold_otsu(values: np.ndarray) -> float:
    histogram, edges = np.histogram(values, bins=256, range=(0, 256))
    total = values.size
    weights = histogram / total
    cumulative = np.cumsum(weights)
    means = np.cumsum(weights * (edges[:-1] + 0.5))
    global_mean = means[-1]
    numerator = (global_mean * cumulative - means) ** 2
    denominator = np.maximum(cumulative * (1 - cumulative), 1e-12)
    best = int(np.argmax(numerator[1:-1] / denominator[1:-1]) + 1)
    return float(best)


def candidate_boxes(path: Path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    foreground = gray > 6
    if foreground.sum() < 1000:
        foreground[:] = True
    values = gray[foreground]
    threshold = threshold_otsu(values)
    binary = (gray * foreground) > (threshold + 8)
    binary = ndimage.binary_opening(binary, iterations=2)
    binary = ndimage.binary_closing(binary, iterations=2)
    labels, count = ndimage.label(binary)
    boxes = []
    for label in range(1, count + 1):
        component = labels == label
        if component.sum() < 90:
            continue
        ys, xs = np.where(component)
        box = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
        area = float(component.sum())
        bbox_area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
        fill = area / bbox_area
        intensity = float(gray[component].mean())
        if fill > 0.9:
            continue
        boxes.append(
            dict(
                bbox_xyxy=box,
                area=area,
                fill_ratio=fill,
                mean_intensity=intensity,
                origin="classical_brightness_proposal",
            )
        )
    boxes.sort(key=lambda item: (item["mean_intensity"], item["area"]), reverse=True)
    return boxes[:3]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for directory in DIRS:
        for path in sorted(directory.glob("*.jpg")):
            image_id = path.stem
            relative = path.relative_to(ROOT).as_posix()
            entries.append(
                dict(
                    image_id=image_id,
                    image_url="/" + relative,
                    source_dir=directory.name,
                    candidates=candidate_boxes(path),
                    annotation=None,
                )
            )
    document = dict(
        categories=CATEGORIES,
        images=entries,
        note="Candidate boxes are classical brightness proposals. Types are for human review and are never auto-committed.",
    )
    (OUT / "prelabels.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(len(entries))


if __name__ == "__main__":
    main()
