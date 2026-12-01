"""CPU evidence for the single prelaunch ridge-hint refinement.

This compares the archived prelaunch v1, bilateral-only proposal, and final
fixed peak+centrality formula on analytic images and four already selected
unlabelled-for-geometry examples.  It does not use localisation GT or infer
classification/localisation improvement.  Masks below only select analytic
measurement bands; no such mask is passed to either feature implementation.
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old_path = ROOT / "review" / "prelaunch_v1" / "geometry_features.py"
new_path = ROOT / "code" / "geometry_features.py"
old = load_module("archived_geometry_v1", old_path)
new = load_module("refined_geometry", new_path)


@torch.no_grad()
def bilateral_only(image):
    batch, _, height, width = image.shape
    ys, xs = torch.meshgrid(torch.arange(height).float(), torch.arange(width).float(), indexing="ij")
    candidates = []
    for sigma in old.HESSIAN_SIGMAS:
        xx, xy, yy = old._hessian(image, sigma)
        diff = xx - yy
        delta = torch.sqrt(diff.square() + 4 * xy.square())
        low, high = 0.5 * (xx + yy - delta), 0.5 * (xx + yy + delta)
        major = (-low).clamp_min(0)
        major = torch.where(major > 1e-6, major, torch.zeros_like(major))
        ratio = high.abs() / (major + 1e-8)
        response = (-torch.expm1(-(major / old.RESPONSE_SCALE).square())
                    * torch.exp(-0.5 * (ratio / old.RIDGE_RATIO_BETA).square())
                    * ((low < 0) & (high.abs() <= major)))
        theta = 0.5 * torch.atan2(2 * xy, diff)
        normal_x, normal_y = -torch.sin(theta)[:, 0], torch.cos(theta)[:, 0]
        horizontal, _ = old._kernels(sigma, str(image.device))
        gaussian = horizontal[0:1]
        radius = gaussian.shape[-1] // 2
        smoothed = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="reflect"), gaussian)
        smoothed = F.conv2d(F.pad(smoothed, (0, 0, radius, radius), mode="reflect"), gaussian.transpose(-2, -1))
        drops = []
        for sign in (-1, 1):
            grid = torch.stack((2 * (xs + 0.5 + sign * 2 * sigma * normal_x) / width - 1,
                                2 * (ys + 0.5 + sign * 2 * sigma * normal_y) / height - 1), dim=-1)
            drops.append(smoothed - F.grid_sample(smoothed, grid, mode="bilinear", padding_mode="border", align_corners=False))
        plus, minus = drops
        balance = (2 * torch.minimum(plus, minus).clamp_min(0) / (plus.abs() + minus.abs() + 1e-8)).clamp(0, 1)
        candidates.append(response * balance)
    return torch.stack(candidates).amax(0)[0, 0]


def metrics(ridge, region, baseline):
    selected = ridge[region]
    return dict(band_max=selected.max().item(), band_mean=selected.mean().item(),
                band_retained_mass=(selected.sum() / baseline[region].sum().clamp_min(1e-8)).item(),
                whole_image_max=ridge.max().item(), whole_image_mean=ridge.mean().item())


def main():
    torch.set_num_threads(4)
    coordinates = torch.arange(128).float() - 63.5
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    radius = torch.sqrt(x.square() + y.square())
    cases = {
        "vertical_step": (0.05 + 0.8 * (x >= 0).float(), (x.abs() < 15), "abs(x)<15"),
        "rectangle_step": (0.05 + 0.8 * ((x.abs() < 40) & (y.abs() < 40)).float(),
                           ((x.abs() - 40).abs() < 15) & (y.abs() < 25), "abs(abs(x)-40)<15 and abs(y)<25; excludes corners"),
        "circle_step": (0.05 + 0.8 * (radius < 42).float(), (radius - 42).abs() < 15, "abs(radius-42)<15"),
        "gaussian_line": (0.05 + 0.8 * torch.exp(-0.5 * (y / 2.5).square()),
                          (y.abs() < 8) & (x.abs() < 30), "abs(y)<8 and abs(x)<30"),
        "dim_gaussian_line": (0.05 + 0.05 * torch.exp(-0.5 * (y / 2.5).square()),
                              (y.abs() < 8) & (x.abs() < 30), "abs(y)<8 and abs(x)<30"),
        "gaussian_arc": (0.05 + 0.8 * torch.exp(-0.5 * ((radius - 32) / 2.5).square()),
                         (radius - 32).abs() < 8, "abs(radius-32)<8"),
        "near_border_gaussian_line": (0.05 + 0.8 * torch.exp(-0.5 * ((y + 58) / 2.5).square()),
                                     ((y + 58).abs() < 8) & (x.abs() < 30), "abs(y+58)<8 and abs(x)<30; peak 5.5px from top edge"),
    }
    synthetic = {}
    for name, (intensity, region, region_description) in cases.items():
        image = (2 * intensity - 1)[None, None]
        baseline = old.compute_geometry(image, 8)["full"][0, 0]
        refined = new.compute_geometry(image, 8)["full"][0, 0]
        intermediate = bilateral_only(intensity[None, None])
        synthetic[name] = dict(measurement_band=region_description,
                               archived_v1=metrics(baseline, region, baseline),
                               bilateral_only=metrics(intermediate, region, baseline),
                               fixed_peak_and_centrality=metrics(refined, region, baseline))
    arrays = ROOT / "reports" / "source_data" / "raw_q1_geometry_examples_arrays.npz"
    data = np.load(arrays)
    real = {}
    intensity_hashes = {}
    for index in range(4):
        intensity = torch.from_numpy(data[f"case{index}_intensity"])[None, None]
        intensity_hashes[str(index)] = hashlib.sha256(intensity.numpy().tobytes()).hexdigest()
        baseline = old.compute_geometry(2 * intensity - 1)["full"][0, 0]
        refined = new.compute_geometry(2 * intensity - 1)["full"][0, 0]
        real[str(index)] = dict(total_retained_mass=(refined.sum() / baseline.sum()).item(),
                                old_q99=baseline.quantile(0.99).item(), new_q99=refined.quantile(0.99).item(),
                                old_mean=baseline.mean().item(), new_mean=refined.mean().item())
    record = dict(status="completed_cpu_only", source_v1_sha256=sha(old_path),
                  source_refined_sha256=sha(new_path), probe_sha256=sha(Path(__file__)),
                  preselected_intensities_sha256=sha(arrays), torch_version=torch.__version__,
                  preselected_intensity_tensor_sha256=intensity_hashes,
                  cpu_threads=torch.get_num_threads(), manual_spatial_labels_used=False,
                  formula="v1_response * bilateral_balance * major^2/(major^2 + sigma^2*|grad(I_sigma)|^2 + 1e-12)",
                  sigma=[2, 4, 8], normal_sampling_distance="2*sigma", synthetic=synthetic,
                  preselected_four_real_images=real,
                  limitations=["Response attenuation is not localisation improvement or proof that shortcuts are eliminated.",
                               "Rectangle corner responses remain: full-image and flat-edge metrics are both reported.",
                               "Asymmetric, overlapping, very broad or border-adjacent real arcs may be attenuated.",
                               "No mask/crop, class label, localisation GT, or image-wise min/max enters the new feature."])
    destination = ROOT / "review" / "geometry_peak_support_evidence.json"
    destination.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(status=record["status"], output=str(destination),
                          synthetic_summary={name: values["fixed_peak_and_centrality"] for name, values in synthetic.items()},
                          preselected_four_real_images=real), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
