"""Small CPU property audit and explicitly draft-only synthetic previews."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from synthetic import (TARGET_MIN_CONTIGUOUS_TURN, TARGET_MIN_RADIUS_CHANGE,
                       TARGET_MIN_VISIBLE_TURN, double_angle, generate_sample, sample_seed)


def digest_array(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def font(size=14):
    return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)


def preview(sample, output):
    size = sample["meta"]["size"]
    image = Image.fromarray(np.uint8(np.clip(np.moveaxis(sample["image"], 0, -1), 0, 1) * 255))
    boxes = image.copy()
    draw = ImageDraw.Draw(boxes)
    for i, (x1, y1, x2, y2) in enumerate(sample["boxes"]):
        draw.rectangle((float(x1), float(y1), float(x2), float(y2)), outline=(0, 255, 160), width=2)
        draw.text((float(x1), max(0, float(y1)-15)), f"T{i+1}", font=font(13), fill=(0, 255, 160), stroke_width=1, stroke_fill=(0, 0, 0))
    prob = cv2.resize(sample["curve"][0], (size, size), interpolation=cv2.INTER_NEAREST)
    curve = Image.fromarray(np.uint8(np.clip(prob, 0, 1) * 255)).convert("RGB")
    # Hue encodes undirected angle; invalid areas black. This is diagnostic,
    # not a publication colormap and not used as training input.
    encoded = sample["tangent"]
    angle = np.mod(np.arctan2(encoded[1], encoded[0]), 2*np.pi) / (2*np.pi)
    valid = sample["tangent_valid"][0]
    hsv = np.stack((angle * 179, np.ones_like(angle)*255, valid * 255), -1).astype(np.uint8)
    tangent = Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)).resize((size, size), Image.Resampling.NEAREST)
    header = 45
    canvas = Image.new("RGB", (size*4, size+header), "#f4f4f4")
    labels = ("Rendered input", "Visible target boxes", "All visible curves", "Reliable double-angle")
    for col, (panel, label) in enumerate(zip((image, boxes, curve, tangent), labels)):
        canvas.paste(panel, (col*size, header))
        ImageDraw.Draw(canvas).text((col*size+7, 24), label, font=font(12), fill="black")
    ImageDraw.Draw(canvas).text((7, 4), f"DRAFT SYNTHETIC / index {sample['meta']['index']} / {len(sample['boxes'])} targets / not aurora ground truth", font=font(13), fill="black")
    canvas.save(output)


def main():
    started = time.time()
    output = ROOT / "checks" / "synthetic_preview_draft"
    output.mkdir(exist_ok=True)
    checked = 0
    counts = {i: 0 for i in range(4)}
    stats = []
    samples = []
    for index in range(160):
        sample = generate_sample(index, "properties")
        samples.append(sample) if index < 16 else None
        for key, shape in (("image", (3, 224, 224)), ("curve", (1, 56, 56)),
                           ("tangent", (2, 56, 56)), ("tangent_valid", (1, 56, 56))):
            arr = sample[key]
            assert arr.shape == shape and arr.dtype == np.float32, (index, key, arr.shape, arr.dtype)
            assert np.isfinite(arr).all(), (index, key)
            checked += 1
        assert 0 <= sample["image"].min() <= sample["image"].max() <= 1
        assert 0 <= sample["curve"].min() <= sample["curve"].max() <= 1
        valid = sample["tangent_valid"][0] > 0
        assert set(np.unique(sample["tangent_valid"])) <= {0.0, 1.0}
        assert np.all(sample["tangent"][:, ~valid] == 0)
        np.testing.assert_allclose(np.linalg.norm(sample["tangent"][:, valid], axis=0), 1, atol=1e-6)
        assert np.all(sample["curve"][0, valid] > 0), index
        boxes = sample["boxes"]
        assert boxes.shape == (sample["meta"]["num_targets"], 4)
        assert np.isfinite(boxes).all() and (boxes >= 0).all() and (boxes <= 224).all()
        assert (boxes[:, 2:] > boxes[:, :2]).all()
        cells = np.floor((boxes[:, :2] + boxes[:, 2:]) / 8).astype(int)
        assert len(set(map(tuple, cells))) == len(boxes)
        instances = sample["meta"]["instances"]
        targets = [x for x in instances if x["is_target"]]
        assert len(targets) == len(boxes)
        for target, box in zip(targets, boxes):
            assert target["visible_turn_radians"] >= TARGET_MIN_VISIBLE_TURN
            assert target["longest_contiguous_turn_radians"] >= TARGET_MIN_CONTIGUOUS_TURN
            assert target["visible_radius_change_fraction"] >= TARGET_MIN_RADIUS_CHANGE
            np.testing.assert_array_equal(target["visible_box"], box)
        if not targets:
            assert boxes.size == 0 and all(not t["is_target"] for t in instances)
        counts[len(boxes)] += 1
        for item in instances:
            stats.append({k: item[k] for k in ("is_target", "family", "width", "softness", "contrast", "visible_fraction")})
        checked += 12 + len(targets)*4
    assert all(counts.values()), counts
    # Domain separation and repeatability include actual pixels and labels.
    for index in range(5):
        a, b = generate_sample(index, "repeat"), generate_sample(index, "repeat")
        c = generate_sample(index, "other_split")
        for key in ("image", "curve", "tangent", "tangent_valid", "boxes"):
            np.testing.assert_array_equal(a[key], b[key])
        assert a["meta"] == b["meta"]
        assert sample_seed(index, "repeat") != sample_seed(index, "other_split")
        assert digest_array(a["image"]) != digest_array(c["image"])
        checked += 8
    # Vector sign does not change an undirected tangent; in image coordinates
    # a clockwise angle phi transforms the double-angle by rotation 2*phi.
    theta = np.linspace(-np.pi, np.pi, 101)
    vectors = np.c_[np.cos(theta), np.sin(theta)]
    encoded = double_angle(vectors)
    np.testing.assert_allclose(encoded, double_angle(-vectors), atol=1e-12)
    for phi in (0, np.pi/6, np.pi/2, np.pi):
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        double_rot = np.array([[np.cos(2*phi), -np.sin(2*phi)], [np.sin(2*phi), np.cos(2*phi)]])
        np.testing.assert_allclose(double_angle(vectors @ rot.T), encoded @ double_rot.T, atol=1e-12)
        checked += 1
    # Accepted alternate size and invalid-background fail-fast rules.
    assert generate_sample(0, "size_check", size=128)["curve"].shape == (1, 32, 32)
    for bad in (np.full((224,224), np.nan), np.ones((200,224,3)), np.ones((224,224))*2):
        try:
            generate_sample(0, "invalid_background", background=bad)
        except ValueError:
            checked += 1
        else:
            raise AssertionError("invalid background accepted")
    chosen = []
    # Prespecified first 12 samples; no selection by aesthetic/result quality.
    for sample in samples[:12]:
        filename = f"sample_{sample['meta']['index']:03d}_draft.png"
        preview(sample, output / filename)
        (output / filename.replace("_draft.png", "_meta.json")).write_text(json.dumps(sample["meta"], indent=2), encoding="utf-8")
        chosen.append({"index":sample["meta"]["index"], "file":str(output/filename),
                       "sha256": hashlib.sha256((output/filename).read_bytes()).hexdigest(),
                       "num_targets":len(sample["boxes"])})
    rows = [Image.open(output / Path(x["file"]).name).convert("RGB") for x in chosen]
    sheet = Image.new("RGB", (rows[0].width, sum(x.height for x in rows)), "white")
    y = 0
    for row in rows:
        sheet.paste(row, (0,y)); y += row.height
    sheet.save(output / "contact_draft.png")
    result = {"status":"PASS", "stage":"CPU property checks; previews DRAFT pending actual visual review",
              "sample_count":160, "property_assertions":checked, "target_count_distribution":counts,
              "seconds":time.time()-started, "previews":chosen,
              "source_sha256":hashlib.sha256((ROOT/"code"/"synthetic.py").read_bytes()).hexdigest(),
              "test_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "appearance_summary":{str(label):{key:float(np.mean([x[key] for x in stats if x["is_target"]==label]))
                                                for key in ("width","softness","contrast","visible_fraction")}
                                    for label in (False,True)},
              "limitations":["Synthetic curl is a curriculum concept, not real auroral ontology.",
                             "Finite property checks are not independent visual acceptance.",
                             "Box covers a visible soft footprint threshold; does not assert a physical vortex centre.",
                             "Appearance distributions are shared; no claim of equal finite-sample statistics."]}
    (ROOT/"checks"/"synthetic_properties.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("previews", "limitations")},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
