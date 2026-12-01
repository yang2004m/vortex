"""Decode signed Digital Typhoon HDF5 samples using project-local h5py only.

The old asset manifest and raw HDF files are immutable.  The new manifest binds
the wheel, vendor files, script, raw sources, fixed Kelvin mapping and PNGs.
No spatial labels are inferred, assigned or used here.  No GPU is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
VENDOR = ROOT / "vendor"
SOURCE_MANIFEST_SHA = "c442ff8e187ab0465e30bc8bc4ac04b70fdceae39a55747b0edafec9114a3e6e"
WHEEL_NAME = "h5py-3.10.0-cp310-cp310-win_amd64.whl"
WHEEL_SHA = "93dd840bd675787fc0b016f7a05fc6efe37312a08849d9dd4053fd0377b1357f"
LOW_K, HIGH_K = 180.0, 330.0
OUTPUT_MANIFEST = ASSETS / "typhoon_decode_manifest.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def json_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, (str, float, int, bool)) or value is None:
        return value
    return str(value)


def load_tools():
    # Official CPython310 wheel lives exclusively in the new project vendor.
    sys.path.insert(0, str(VENDOR))
    import h5py
    import numpy as np
    from PIL import Image
    module_path = Path(h5py.__file__).resolve()
    if not module_path.is_relative_to(VENDOR.resolve()) or h5py.__version__ != "3.10.0":
        raise RuntimeError(f"Unapproved h5py module: {module_path}, {h5py.__version__}")
    if np.__version__ != "1.23.5":
        raise RuntimeError(f"Original NumPy changed: {np.__version__}")
    return h5py, np, Image


def decode():
    source_path = ASSETS / "asset_manifest.json"
    if sha(source_path) != SOURCE_MANIFEST_SHA:
        raise RuntimeError("Frozen original asset_manifest signature mismatch")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    originals = source["external"]["digital_typhoon"]["images"]
    if len(originals) != 32:
        raise RuntimeError("Expected exactly 32 originally signed HDF5 files")
    wheel = ASSETS / "wheels" / WHEEL_NAME
    if sha(wheel) != WHEEL_SHA:
        raise RuntimeError("Official PyPI wheel SHA mismatch")
    pypi_path = ASSETS / "wheels" / "h5py_3.10.0.pypi.original.json"
    pypi = json.loads(pypi_path.read_text(encoding="utf-8"))
    published_wheel = next(x for x in pypi["urls"] if x["filename"] == WHEEL_NAME)
    if published_wheel["digests"]["sha256"] != WHEEL_SHA:
        raise RuntimeError("PyPI publisher wheel checksum mismatch")
    h5py, np, Image = load_tools()
    records = []
    arrays = []
    for original in originals:
        raw_path = ASSETS / original["path"]
        if raw_path.stat().st_size != original["bytes"] or sha(raw_path) != original["sha256"]:
            raise RuntimeError(f"Signed raw HDF5 changed: {raw_path}")
        fields = []
        with h5py.File(raw_path, "r") as handle:
            root_attrs = {str(k): json_value(v) for k, v in handle.attrs.items()}
            def visit(name, item):
                info = {"name": name, "kind": type(item).__name__,
                        "attrs": {str(k): json_value(v) for k, v in item.attrs.items()}}
                if isinstance(item, h5py.Dataset):
                    info.update(shape=list(item.shape), dtype=str(item.dtype))
                fields.append(info)
            handle.visititems(visit)
            data = handle["Data"][()]
            attrs = {str(k): json_value(v) for k, v in handle["Data"].attrs.items()}
        if attrs.get("units") != "K (kelvin)" or attrs.get("long_name") != "Brightness temperature":
            raise RuntimeError(f"Unconfirmed physical units/quantity: {raw_path.name}: {attrs}")
        if data.shape != (512, 512) or not np.issubdtype(data.dtype, np.floating) or not np.isfinite(data).all():
            raise RuntimeError(f"Unexpected image shape/type/nonfinite data: {raw_path.name}")
        if data.min() < 100 or data.max() > 400:
            raise RuntimeError(f"Unexpected physical-temperature anomaly: {raw_path.name}")
        intensity = np.rint(255.0 * np.clip((HIGH_K - data) / (HIGH_K - LOW_K), 0.0, 1.0)).astype(np.uint8)
        native = Image.fromarray(intensity, mode="L").convert("RGB")
        resized = native.resize((224, 224), resample=Image.Resampling.LANCZOS)
        stem = raw_path.stem
        out512 = ASSETS / "external" / "digital_typhoon" / "decoded_512" / (stem + ".png")
        out224 = ASSETS / "external" / "digital_typhoon" / "decoded_224" / (stem + ".png")
        for path, im in [(out512, native), (out224, resized)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path, format="PNG")
        exact_130 = data == 130.0
        edge_130_count = int(np.count_nonzero(exact_130[[0, -1], :])
                             + np.count_nonzero(exact_130[1:-1, :][:, [0, -1]]))
        # A broad constant-130 K plateau touching the crop border is a data
        # quality flag, not a semantic/spatial target.  Root approved exclusion
        # before any model training; all raw and derived files remain intact.
        suspected_edge_fill = bool(np.count_nonzero(exact_130) >= 1024 and edge_130_count > 0)
        quality_flags = ["constant_130_K_edge_region"] if suspected_edge_fill else []
        records.append({"source": record(raw_path), "source_asset_manifest_sha256": SOURCE_MANIFEST_SHA,
                        "archive_member": original["archive_member"], "source_url": original["source_url"],
                        "license": "CC-BY-4.0", "root_attributes": root_attrs, "hdf_fields": fields,
                        "shape": list(data.shape), "dtype": str(data.dtype), "quantity": "Brightness temperature",
                        "unit": "K (kelvin)", "all_finite": True, "min_K": float(data.min()), "max_K": float(data.max()),
                        "mean_K": float(data.mean()), "std_K": float(data.std()),
                        "clipped_below_180_K_pixels": int(np.count_nonzero(data < LOW_K)),
                        "clipped_above_330_K_pixels": int(np.count_nonzero(data > HIGH_K)),
                        "exact_130_K_pixels": int(np.count_nonzero(exact_130)),
                        "exact_130_K_edge_pixels": edge_130_count,
                        "training_eligible": not suspected_edge_fill, "quality_flags": quality_flags,
                        "quality_reason": "Excluded from auxiliary training: broad constant 130 K plateau touches image edge and is visible as a white border wedge; suspected missing/coverage artifact, not assigned a formal publisher missing-value meaning" if suspected_edge_fill else "No constant-130 K edge-region anomaly detected; all pixels finite",
                        "image_path": out224.relative_to(ROOT).as_posix(), "image_sha256": sha(out224),
                        "spatial_label": None, "semantic_label": None,
                        "png_512": record(out512), "png_224": record(out224),
                        "label_semantics": "Unlabeled typhoon infrared appearance; no vortex box, arm mask, center label, or auroral positive label"})
        arrays.append(intensity)
        print(f"Decoded {len(records)}/32 {raw_path.name} [{data.min():.3f},{data.max():.3f}] K", flush=True)
    os.environ["MPLCONFIGDIR"] = str(ASSETS / "evidence" / "typhoon_mpl_cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 8, figsize=(16, 10.2), dpi=160)
    for axis, item, arr in zip(axes.flat, records, arrays):
        axis.imshow(arr, cmap="gray", vmin=0, vmax=255)
        tokens = Path(item["source"]["path"]).stem.split("-")
        suffix = " [QC]" if not item["training_eligible"] else ""
        axis.set_title(tokens[0] + "\n" + tokens[1] + suffix, fontsize=8)
        axis.axis("off")
    fig.suptitle("Digital Typhoon: 32 unlabeled samples | fixed 180-330 K, colder = brighter\nClustered convenience sample; [QC] excluded from training; no auroral boxes or masks", fontsize=12)
    fig.subplots_adjust(left=.01, right=.99, bottom=.015, top=.88, hspace=.38, wspace=.10)
    contact = ASSETS / "evidence" / "typhoon_contact_32.png"
    fig.savefig(contact, facecolor="white")
    plt.close(fig)
    vendor_files = [record(path) for path in sorted(VENDOR.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]
    old_hash_after = sha(source_path)
    if old_hash_after != SOURCE_MANIFEST_SHA:
        raise RuntimeError("Original asset manifest changed during decoding")
    manifest = {
        "schema_version": 1, "status": "decoded_pending_root_binding",
        "created_utc": datetime.now(timezone.utc).isoformat(), "script": record(Path(__file__)),
        "frozen_original_asset_manifest": record(source_path), "original_manifest_unchanged": True,
        "decoder": {"module_path": str(Path(h5py.__file__).resolve()), "h5py_version": h5py.__version__,
                    "hdf5_version": h5py.version.hdf5_version, "numpy_version": np.__version__,
                    "interpreter": sys.executable, "local_vendor_only": True, "installed_into_D_environment": False,
                    "wheel": record(wheel), "pypi_metadata": record(pypi_path),
                    "wheel_url": published_wheel["url"], "license": "BSD-3-Clause", "vendor_files": vendor_files,
                    "license_files": [x for x in vendor_files if Path(x["path"]).name.upper().startswith("LICENSE")],
                    "acquisition_evidence": [record(ASSETS / "wheels" / name) for name in
                                             ("pip_local_runner.py", "pip_download.log", "pip_download_retry.log",
                                              "pip_download_registry_free.log", "pip_install_vendor.log")]},
        "source": {"name": "Digital Typhoon V3-2025.R2, WP-1", "count": len(records),
                   "doi": "10.20783/DIAS.664", "license": "CC-BY-4.0",
                   "attribution": "Digital Typhoon Dataset (National Institute of Informatics), doi:10.20783/DIAS.664",
                   "sampling": source["external"]["digital_typhoon"]["sampling"],
                   "license_evidence": record(ASSETS / source["external"]["digital_typhoon"]["license_evidence"]["path"])},
        "mapping": {"quantity_evidence": "Every HDF Data dataset attrs long_name='Brightness temperature', units='K (kelvin)' verified",
                    "formula": "uint8(rint(255 * clip((330 - temperature_K) / 150, 0, 1)))",
                    "low_K": LOW_K, "high_K": HIGH_K, "colder_is_brighter": True,
                    "bounds_rationale": "Predeclared broad fixed physical-temperature display range (180-330 K), identical for all samples; not learned from per-image extrema and not claimed to be the publisher's recommended normalization",
                    "per_image_minmax": False, "native_shape": [512, 512], "derived_shape": [224, 224],
                    "resize": "Pillow LANCZOS after fixed physical mapping; RGB channels identical"},
        "records": records, "images512": [x["png_512"] for x in records],
        "training_eligible_count": sum(x["training_eligible"] for x in records),
        "excluded_count": sum(not x["training_eligible"] for x in records),
        "quality_rule": "Before any model training, root approved excluding a broad exact-130 K edge plateau (>=1024 pixels and touches image edge); other low-temperature clouds are retained. Raw and all PNGs are preserved.",
        "contact_sheet": record(contact), "gpu_used": False,
        "scope": "Small clustered appearance pilot only; image-level tropical cyclone meaning is not auroral spatial ground truth; no box/mask/center labels inferred",
        "anomalies": [{"source": x["source"]["path"], "quality_flags": x["quality_flags"],
                       "reason": x["quality_reason"], "pixels": x["exact_130_K_pixels"],
                       "training_eligible": False} for x in records if x["quality_flags"]],
        "acquisition_addendum": {"wheel_download_attempts": 3,
                                 "failed_attempt_logs_preserved": True,
                                 "initial_frozen_accounted_network_bytes": source["network_bytes_received"],
                                 "additional_network_conservative_upper_bound_bytes": 13 * 1024 * 1024,
                                 "combined_conservative_upper_bound_bytes": source["network_bytes_received"] + 13 * 1024 * 1024,
                                 "budget_bytes": 256 * 1024 * 1024,
                                 "note": "Allowance covers both complete 2.7 MB wheel transfers, initial metadata failure, PyPI metadata and failed retries. No archive or new image source was downloaded."}}
    write_json(OUTPUT_MANIFEST, manifest)
    print(f"Wrote {OUTPUT_MANIFEST.name}; SHA256 {sha(OUTPUT_MANIFEST)}", flush=True)


def verify():
    obj = json.loads(OUTPUT_MANIFEST.read_text(encoding="utf-8"))
    if sha(ASSETS / "asset_manifest.json") != SOURCE_MANIFEST_SHA:
        raise RuntimeError("Original asset manifest no longer matches frozen signature")
    count = 0
    for entry in [obj["script"], obj["frozen_original_asset_manifest"], obj["decoder"]["wheel"],
                  obj["decoder"]["pypi_metadata"], obj["contact_sheet"], obj["source"]["license_evidence"],
                  *obj["decoder"]["vendor_files"]]:
        path = ROOT / entry["path"]
        assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
        count += 1
    h5py, np, Image = load_tools()
    for entry in obj["records"]:
        for key in ("source", "png_512", "png_224"):
            p = ROOT / entry[key]["path"]
            assert p.stat().st_size == entry[key]["bytes"] and sha(p) == entry[key]["sha256"]
            count += 1
        with h5py.File(ROOT / entry["source"]["path"], "r") as f:
            arr = f["Data"][()]
        expected = np.rint(255 * np.clip((HIGH_K - arr) / (HIGH_K - LOW_K), 0, 1)).astype(np.uint8)
        with Image.open(ROOT / entry["png_512"]["path"]) as im:
            actual = np.asarray(im)
        assert actual.shape == (512, 512, 3) and np.array_equal(actual[..., 0], expected)
        assert np.array_equal(actual[..., 1], expected) and np.array_equal(actual[..., 2], expected)
        native = Image.fromarray(expected, "L").convert("RGB")
        with Image.open(ROOT / entry["png_224"]["path"]) as im:
            assert np.array_equal(np.asarray(im), np.asarray(native.resize((224, 224), Image.Resampling.LANCZOS)))
        assert entry["spatial_label"] is None and entry["semantic_label"] is None
        assert entry["image_path"] == entry["png_224"]["path"] and entry["image_sha256"] == entry["png_224"]["sha256"]
    assert sum(x["training_eligible"] for x in obj["records"]) == 31
    print(json.dumps({"status": "PASS", "verified_file_records": count, "source_images": 32,
                      "native_pixels_recomputed": 32 * 512 * 512, "resized_pixels_recomputed": 32 * 224 * 224,
                      "original_asset_manifest_unchanged": True, "gpu_used": False,
                      "decode_manifest_sha256": sha(OUTPUT_MANIFEST)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--decode", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    decode() if args.decode else verify()
