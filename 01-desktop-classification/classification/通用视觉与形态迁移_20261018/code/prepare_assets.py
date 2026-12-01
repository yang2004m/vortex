"""Acquire a bounded, attributable external morphology pilot; never fetch whole archives.

Only assets/ and review/assets_probe*.json are written.  Upstream model code is
copied byte-for-byte after verifying its old manifest, and never edited here.
The JPEG/HDF samples are unlabeled appearance data, not auroral spatial truth.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
OLD_ASSETS = ROOT.parent / "空间形态方案对照_20261017" / "assets"
LIMIT = 256 * 1024 * 1024
USER_AGENT = "MorphologyTransferResearch/1.0 (bounded public research samples)"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def record_file(path):
    return {"path": str(Path(path).relative_to(ASSETS)).replace("\\", "/"),
            "bytes": Path(path).stat().st_size, "sha256": digest(path)}


class BoundedNetwork:
    def __init__(self):
        self.base = ASSETS / "evidence" / "network"
        self.base.mkdir(parents=True, exist_ok=True)
        self.logpath = self.base / "download_log.json"
        self.log = json.loads(self.logpath.read_text(encoding="utf-8")) if self.logpath.exists() else {
            "schema_version": 1, "budget_bytes": LIMIT, "network_bytes_received": 0,
            "records": [], "created_utc": now()}
        if not self.logpath.exists():
            write_json(self.logpath, self.log)
        if "initial_probe_allowance_bytes" not in self.log:
            # Earlier manual official metadata/64 KiB Range probes totaled well
            # below this conservative allowance; no large archive was fetched.
            self.log["initial_probe_allowance_bytes"] = 2 * 1024 * 1024
            self.log["initial_probe_note"] = "Pre-script read-only official metadata and <=65558-byte Range probes; conservatively reserve 2 MiB; final source metadata/license evidence re-fetched and preserved below"
            self.log["network_bytes_received"] += 2 * 1024 * 1024
        for rec in self.log["records"]:
            if "status" not in rec:
                # A previously interrupted read may have received part of this
                # response: conservatively reserve its entire requested range.
                upper = (rec["range_stop_exclusive"] - rec["range_start"]) if rec.get("range_start") is not None else 2 * 1024 * 1024
                self.log["network_bytes_received"] += upper
                rec.update(status="interrupted", completed_utc=now(),
                           error="Previous acquisition process interrupted during response; full requested range conservatively charged to byte budget",
                           conservatively_accounted_bytes=upper)
        write_json(self.logpath, self.log)

    def fetch(self, url, *, start=None, stop=None, max_bytes=2 * 1024 * 1024):
        for attempt in range(3):
            try:
                return self._fetch_once(url, start=start, stop=stop, max_bytes=max_bytes)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 2:
                    raise
                print(f"Retry {attempt + 1}/2 after network error: {type(exc).__name__}", flush=True)
                time.sleep(1)

    def _fetch_once(self, url, *, start=None, stop=None, max_bytes=2 * 1024 * 1024):
        if start is not None:
            assert stop is not None and 0 <= start < stop
            max_bytes = stop - start
        key = digest_bytes(f"{url}|{start}|{stop}".encode())
        for old in self.log["records"]:
            if old.get("key") == key and old.get("status") == "complete":
                p = self.base / old["local_file"]
                if not p.exists() or digest(p) != old["sha256"]:
                    raise RuntimeError(f"Existing download evidence corrupt: {p}")
                return p.read_bytes(), old
        remaining = LIMIT - self.log["network_bytes_received"]
        if max_bytes > remaining:
            raise RuntimeError("Network byte budget would be exceeded")
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if start is not None:
            headers["Range"] = f"bytes={start}-{stop - 1}"
        rec = {"key": key, "url": url, "range_start": start,
               "range_stop_exclusive": stop, "requested_utc": now()}
        self.log["records"].append(rec)
        write_json(self.logpath, self.log)
        # Fail closed on a server ignoring Range: no archive response is read.
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                rec["http_status"] = response.status
                rec["response_headers"] = dict(response.headers)
                rec["resolved_url"] = response.url
                if start is not None:
                    if response.status != 206:
                        raise RuntimeError(f"Server ignored Range (HTTP {response.status})")
                    expected = f"bytes {start}-{stop - 1}/"
                    if not response.headers.get("Content-Range", "").startswith(expected):
                        raise RuntimeError("Content-Range mismatch")
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > max_bytes:
                    raise RuntimeError("Declared response size exceeds bounded maximum; body not read")
                payload = response.read(max_bytes)
                self.log["network_bytes_received"] += len(payload)
                rec["received_bytes"] = len(payload)
                if payload:
                    partial = self.base / f"{key}.bin"
                    partial.write_bytes(payload)
                    rec.update(local_file=partial.name, sha256=digest_bytes(payload))
                if len(payload) > max_bytes:
                    raise RuntimeError("Bounded response exceeded requested maximum")
                if start is not None and len(payload) != stop - start:
                    raise RuntimeError("Truncated range")
            output = self.base / f"{key}.bin"
            output.write_bytes(payload)
            rec.update(status="complete", received_bytes=len(payload), sha256=digest_bytes(payload),
                       local_file=output.name, completed_utc=now())
            write_json(self.logpath, self.log)
            return payload, rec
        except Exception as exc:
            rec.update(status="failed", error=f"{type(exc).__name__}: {exc}", completed_utc=now())
            write_json(self.logpath, self.log)
            raise


class RemoteZipIO(io.RawIOBase):
    """Read-only seekable ZIP backed by exact bounded HTTP ranges."""
    def __init__(self, network, url, size):
        self.net, self.url, self.size, self.pos = network, url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        if self.pos < 0:
            raise ValueError("Negative seek")
        return self.pos

    def read(self, count=-1):
        stop = self.size if count < 0 else min(self.size, self.pos + count)
        if stop <= self.pos:
            return b""
        if stop - self.pos > 96 * 1024 * 1024:
            raise RuntimeError("Refusing archive read larger than 96 MiB")
        payload, _ = self.net.fetch(self.url, start=self.pos, stop=stop)
        self.pos = stop
        return payload


class LocalHeaderSampler:
    """Sample original ZIP members by local headers without its giant directory.

    Byte anchors deliberately give a small diagnostic convenience sample, not a
    random or representative sample.  Every extracted member is CRC validated.
    """
    BLOCK = 128 * 1024

    def __init__(self, net, url, size):
        self.net, self.url, self.size = net, url, size
        self.cache = {}

    def read(self, offset, count):
        if count < 0 or count > 8 * 1024 * 1024 or offset < 0 or offset + count > self.size:
            raise RuntimeError("Unsafe remote ZIP local-header read")
        data = bytearray()
        while count:
            block_start = offset // self.BLOCK * self.BLOCK
            if block_start not in self.cache:
                self.cache[block_start], _ = self.net.fetch(self.url, start=block_start, stop=min(self.size, block_start + self.BLOCK))
            block = self.cache[block_start]
            first = offset - block_start
            take = min(count, len(block) - first)
            if take <= 0:
                raise RuntimeError("Unexpected empty ZIP block")
            data.extend(block[first:first + take])
            offset += take
            count -= take
        return bytes(data)

    def header(self, offset):
        h = struct.unpack("<4s5H3I2H", self.read(offset, 30))
        signature, version, flags, method, mt, md, crc, compressed, original, name_len, extra_len = h
        if signature != b"PK\x03\x04" or flags & 1 or method not in (0, 8) or name_len > 1024 or extra_len > 4096:
            raise ValueError("Not a supported independent ZIP local member")
        variable = self.read(offset + 30, name_len + extra_len)
        name = variable[:name_len].decode("utf-8" if flags & 0x800 else "cp437")
        extra = variable[name_len:]
        if original == 0xffffffff or compressed == 0xffffffff:
            while extra:
                kind, length = struct.unpack("<HH", extra[:4])
                content, extra = extra[4:4 + length], extra[4 + length:]
                if kind == 1:
                    if original == 0xffffffff:
                        original, content = struct.unpack("<Q", content[:8])[0], content[8:]
                    if compressed == 0xffffffff:
                        compressed = struct.unpack("<Q", content[:8])[0]
                    break
        data_offset = offset + 30 + name_len + extra_len
        if compressed < 0 or data_offset + compressed > self.size:
            raise ValueError("Implausible ZIP member")
        return {"filename": name, "file_size": original, "compress_size": compressed, "uses_descriptor": bool(flags & 8),
                "CRC": crc, "method": method, "local_header_offset": offset,
                "data_offset": data_offset, "next_offset": data_offset + compressed}

    def member_bytes(self, h):
        if h["uses_descriptor"]:
            if h["method"] != 8:
                raise RuntimeError("Streaming descriptor on a non-deflated ZIP member is unsupported")
            decompressor = zlib.decompressobj(-15)
            raw_parts, compressed_size, original_size = [], 0, 0
            while not decompressor.eof:
                block = self.read(h["data_offset"] + compressed_size, 64 * 1024)
                part = decompressor.decompress(block)
                raw_parts.append(part)
                original_size += len(part)
                compressed_size += len(block) - len(decompressor.unused_data)
                if compressed_size > 8 * 1024 * 1024 or original_size > 4 * 1024 * 1024:
                    raise RuntimeError("Streaming ZIP member exceeds sample cap")
            raw = b"".join(raw_parts)
            descriptor_start = h["data_offset"] + compressed_size
            descriptor = self.read(descriptor_start, 16)
            skip = 4 if descriptor.startswith(b"PK\x07\x08") else 0
            crc, stated_compressed, stated_original = struct.unpack("<3I", descriptor[skip:skip + 12])
            if stated_compressed != compressed_size or stated_original != original_size:
                raise RuntimeError("Streaming ZIP descriptor size mismatch")
            h.update(CRC=crc, compress_size=compressed_size, file_size=original_size,
                     next_offset=descriptor_start + skip + 12)
        else:
            compressed = self.read(h["data_offset"], h["compress_size"])
            raw = compressed if h["method"] == 0 else zlib.decompress(compressed, -15)
        if len(raw) != h["file_size"] or zlib.crc32(raw) != h["CRC"]:
            raise RuntimeError("ZIP member length/CRC mismatch")
        return raw

    def extract(self, fractions, per_anchor, extensions):
        seen = set()
        for fraction in fractions:
            anchor = int(fraction * self.size)
            if anchor == 0:
                position = 0
            else:
                position, found = anchor, False
                for scan_count in range(16):
                    scan_start = anchor + scan_count * self.BLOCK
                    scan = self.read(scan_start, min(self.BLOCK + 3, self.size - scan_start))
                    cursor = scan.find(b"PK\x03\x04")
                    while cursor >= 0:
                        try:
                            candidate = self.header(scan_start + cursor)
                            if candidate["filename"].lower().endswith(extensions) and 0 < candidate["file_size"] <= 4 * 1024 * 1024:
                                position, found = scan_start + cursor, True
                                break
                        except (ValueError, UnicodeError, struct.error):
                            pass
                        cursor = scan.find(b"PK\x03\x04", cursor + 1)
                    if found:
                        break
                if not found:
                    raise RuntimeError(f"No image local header within 2 MiB after fixed byte anchor {fraction}")
            obtained = 0
            for _ in range(8192):
                h = self.header(position)
                if not h["filename"].lower().endswith(extensions) or Path(h["filename"]).name.startswith("._") or "__MACOSX/" in h["filename"]:
                    if h["uses_descriptor"]:
                        self.member_bytes(h)
                    position = h["next_offset"]
                    continue
                if h["filename"] in seen:
                    if h["uses_descriptor"]:
                        self.member_bytes(h)
                    position = h["next_offset"]
                    continue
                if not h["uses_descriptor"] and not 0 < h["file_size"] <= 4 * 1024 * 1024:
                    raise RuntimeError("Unexpected sample member size")
                raw = self.member_bytes(h)
                position = h["next_offset"]
                seen.add(h["filename"])
                h["anchor_fraction"] = fraction
                h["anchor_ordinal"] = obtained
                yield h, raw
                obtained += 1
                if obtained == per_anchor:
                    break
            if obtained != per_anchor:
                raise RuntimeError("Unable to obtain fixed sample count")


def copy_teacher(manifest):
    source_manifest = OLD_ASSETS / "teacher_asset_manifest.json"
    teacher = json.loads(source_manifest.read_text(encoding="utf-8"))
    assert teacher["code_commit"] == "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
    assert teacher["weights_sha256"] == "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
    output = []
    for item in teacher["files"]:
        source = OLD_ASSETS / item["path"]
        target = ASSETS / item["path"]
        if source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
            raise RuntimeError(f"Source teacher signature mismatch: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != item["sha256"]:
                raise RuntimeError(f"Existing new teacher signature mismatch: {target}")
        else:
            shutil.copyfile(source, target)
        if target.stat().st_size != item["bytes"] or digest(target) != item["sha256"]:
            raise RuntimeError(f"Copied teacher signature mismatch: {target}")
        output.append({**record_file(target), "acquisition": "copied_verified",
                       "copied_from": str(source), "original_source_url": item.get("source_url"),
                       "original_download_url": item.get("download_url"), "license": "Apache-2.0"})
    new_manifest = ASSETS / source_manifest.name
    if new_manifest.exists() and digest(new_manifest) != digest(source_manifest):
        raise RuntimeError("Existing copied teacher manifest differs")
    if not new_manifest.exists():
        shutil.copyfile(source_manifest, new_manifest)
    manifest["teacher"] = {
        "status": "copied_verified", "model": teacher["model_name"], "commit": teacher["code_commit"],
        "license": teacher["license"], "manifest": record_file(new_manifest), "files": output,
        "official_code_modified": False, "network_required_for_loading": False,
        "source_old_manifest_sha256": digest(source_manifest)}
    print(f"Teacher copied: {len(output)} verified files", flush=True)


def galaxy_sample(net, manifest):
    api = "https://zenodo.org/api/records/3565489"
    payload, api_rec = net.fetch(api)
    meta = json.loads(payload)
    if meta["metadata"]["license"]["id"] != "cc-by-4.0":
        raise RuntimeError("Unexpected GZ2 license; manual review required")
    archive = next(item for item in meta["files"] if item["key"] == "images_gz2.zip")
    url, size = archive["links"]["self"], archive["size"]
    readme = next(item for item in meta["files"] if item["key"] == "README.txt")
    readme_bytes, _ = net.fetch(readme["links"]["self"])
    base = ASSETS / "external" / "galaxy_zoo2"
    base.mkdir(parents=True, exist_ok=True)
    (base / "README.original.txt").write_bytes(readme_bytes)
    (base / "zenodo_record.original.json").write_bytes(payload)
    images = []
    manifest["external"]["galaxy_zoo2"] = {
        "status": "acquiring", "source": "Galaxy Zoo 2 original images, Zenodo 3565489",
        "record_url": "https://zenodo.org/records/3565489", "license": "CC-BY-4.0",
        "license_evidence": record_file(base / "zenodo_record.original.json"), "images": images,
        "sampling": "First 32 actual JPEG/PNG image local members in original ZIP order; AppleDouble side files excluded by filename",
        "purpose": "Unlabeled convenience appearance sample; no spatial ground truth"}
    sampler = LocalHeaderSampler(net, url, size)
    for entry, data in sampler.extract([0.0], 32, (".jpg", ".jpeg", ".png")):
            name = Path(entry["filename"]).name
            dest = base / "images" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != data:
                raise RuntimeError(f"Existing GZ2 raw bytes differ: {dest}")
            dest.write_bytes(data)
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                dimensions = list(im.size)
                im.verify()
            images.append({**record_file(dest), "archive_member": entry["filename"], "crc32": f"{entry['CRC']:08x}",
                           "dimensions": dimensions, "sampling_anchor_fraction": entry["anchor_fraction"],
                           "sampling_ordinal": entry["anchor_ordinal"], "local_header_offset": entry["local_header_offset"],
                           "source_url": url, "license": "CC-BY-4.0", "spatial_label": None,
                           "semantic_label": None, "label_semantics": "No catalogue labels acquired; unlabeled galaxy appearance only"})
            print(f"GZ2 {len(images)}/32 {name}", flush=True)
    manifest["external"]["galaxy_zoo2"] = {
        "status": "downloaded_small_sample", "source": "Galaxy Zoo 2 original images (Zenodo version 3565489)",
        "record_url": "https://zenodo.org/records/3565489", "doi": "10.5281/zenodo.3565489",
        "license": "CC-BY-4.0", "license_evidence": record_file(base / "zenodo_record.original.json"),
        "attribution": "Willett et al. (2013), Galaxy Zoo 2; image release doi:10.5281/zenodo.3565489",
        "archive_total_bytes": size, "archive_publisher_checksum": archive["checksum"],
        "full_archive_downloaded": False, "full_archive_checksum_verified": False,
        "member_integrity": "ZIP CRC32 plus local SHA256; full 3.35 GB archive deliberately not downloaded",
        "sampling": "First 32 image local members in original ZIP order; no visual/label filtering; fixed prefix convenience sample",
        "archive_image_member_count": None, "sample_count": len(images), "images": images,
        "scope": "Unlabeled auxiliary appearance pilot. Not all samples are spiral; not representative of full catalogue; no auroral spatial truth.",
        "usage": "Only non-spatial-label appearance/consistency adaptation or diagnostics; never galaxy-class/automatic arcs as vortex ground truth"}


def typhoon_sample(net, manifest):
    page = "https://agora.ex.nii.ac.jp/digital-typhoon/dataset/V3/index.html.en"
    payload, _ = net.fetch(page)
    text = payload.decode("utf-8")
    if "Creative Commons Attribution 4.0" not in text:
        raise RuntimeError("Typhoon official license text missing")
    base = ASSETS / "external" / "digital_typhoon"
    base.mkdir(parents=True, exist_ok=True)
    (base / "V3_download_license.original.html").write_bytes(payload)
    url = "https://agora.ex.nii.ac.jp/digital-typhoon/dataset/archive/standard/V3-2025.R2/WP-1.zip"
    _, probe = net.fetch(url, start=0, stop=1)
    size = int(probe["response_headers"].get("Content-Range", probe["response_headers"].get("content-range")).split("/")[-1])
    images = []
    manifest["external"]["digital_typhoon"] = {
        "status": "acquiring", "source": "Digital Typhoon V3-2025.R2, WP channel 1",
        "record_url": page, "doi": "10.20783/DIAS.664", "license": "CC-BY-4.0",
        "license_evidence": record_file(base / "V3_download_license.original.html"), "images": images,
        "sampling": "First 8 HDF images after each archive byte fraction 0,.25,.5,.75; no visual filtering",
        "purpose": "Unlabeled clustered convenience sample; HDF decoding pending if h5py unavailable; no spatial ground truth"}
    sampler = LocalHeaderSampler(net, url, size)
    for entry, data in sampler.extract([0.0, 0.25, 0.5, 0.75], 8, (".h5", ".hdf5")):
            name = Path(entry["filename"]).name
            dest = base / "raw_hdf5" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != data:
                raise RuntimeError(f"Existing typhoon raw bytes differ: {dest}")
            dest.write_bytes(data)
            import numpy as np
            from PIL import Image
            try:
                import h5py
            except ImportError:
                h5py = None
            extra_record = {"decode_status": "pending_h5py_unavailable_no_dependency_changes",
                            "dimensions": None, "spatial_label": None, "semantic_label": None}
            if h5py is not None:
                with h5py.File(io.BytesIO(data), "r") as f:
                    if "Data" not in f:
                        raise RuntimeError(f"Missing HDF dataset Data; keys {list(f.keys())}")
                    arr = f["Data"][()]
                if arr.shape != (512, 512) or not np.isfinite(arr).all():
                    raise RuntimeError("Unexpected typhoon array shape/nonfinite values")
                # Fixed physical display range, same for every image; no sample-specific contrast tuning.
                display = np.round(255 * (1 - (np.clip(arr.astype(np.float32), 180, 330) - 180) / 150)).astype(np.uint8)
                display_path = base / "images" / (Path(name).stem + ".png")
                display_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(display).save(display_path)
                extra_record = {"decode_status": "verified", "dimensions": [512, 512],
                                "dtype": str(arr.dtype), "value_range": [float(arr.min()), float(arr.max())],
                                "derived_display": record_file(display_path)}
            images.append({**record_file(dest), "archive_member": entry["filename"], "crc32": f"{entry['CRC']:08x}",
                           "sampling_anchor_fraction": entry["anchor_fraction"], "sampling_ordinal": entry["anchor_ordinal"],
                           "local_header_offset": entry["local_header_offset"], "source_url": url, "license": "CC-BY-4.0",
                           "spatial_label": None, "semantic_label": None, **extra_record,
                           "label_semantics": "Typhoon-centered calibrated infrared brightness-temperature image; no arm masks or vortex boxes acquired"})
            print(f"Typhoon {len(images)}/32 {name}", flush=True)
    manifest["external"]["digital_typhoon"] = {
        "status": "downloaded_raw_sample_decode_pending" if h5py is None else "downloaded_small_sample", "source": "Digital Typhoon V3-2025.R2, WP channel 1",
        "record_url": page, "doi": "10.20783/DIAS.664", "license": "CC-BY-4.0",
        "license_evidence": record_file(base / "V3_download_license.original.html"),
        "attribution": "Digital Typhoon Dataset (National Institute of Informatics), doi:10.20783/DIAS.664",
        "archive_total_bytes": size, "archive_publisher_sha256": "c439934cf66d5d1e856eca20c881a270538b210d1158c435757256ceafbc9687",
        "full_archive_downloaded": False, "full_archive_checksum_verified": False,
        "member_integrity": "ZIP CRC32 plus local SHA256; full approximately 59 GB archive deliberately not downloaded",
        "sampling": "First 8 HDF images at/after each original archive byte fraction 0, .25, .5, .75 (first valid HDF local header within 2 MiB); no visual/metadata filtering; clustered convenience sample",
        "archive_image_member_count": None, "sample_count": len(images), "images": images,
        "display_transform": "Pending h5py decoder in unchanged environment" if h5py is None else "uint8 round(255*(1-(clip(K,180,330)-180)/150)); fixed across all images; original HDF5 preserved",
        "scope": "Unlabeled small auxiliary appearance pilot; center-crop bias; not representative; no auroral spatial truth",
        "usage": "Only appearance/consistency adaptation or diagnostics. Do not train all centers as auroral vortex locations."}


def cpu_check(manifest):
    import torch
    torch.set_num_threads(2)
    teacher = json.loads((ASSETS / "teacher_asset_manifest.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ASSETS / teacher["code_directory"]))
    from dinov2.hub.backbones import dinov2_vits14
    start = time.perf_counter()
    model = dinov2_vits14(pretrained=False).cpu().eval()
    state = torch.load(ASSETS / teacher["weights"], map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=True)
    with torch.inference_mode():
        out = model.forward_features(torch.zeros(1, 3, 224, 224))
    patch = out["x_norm_patchtokens"]
    assert tuple(patch.shape) == (1, 256, 384) and bool(torch.isfinite(patch).all())
    check = {"status": "PASS", "utc": now(), "device": "cpu", "gpu_used": False,
             "torch_version": torch.__version__, "threads": 2,
             "state_dict_keys": len(state), "strict_reload": True, "reload_result": str(result),
             "input_shape": [1, 3, 224, 224], "patch_tokens_shape": list(patch.shape),
             "finite": True, "seconds": time.perf_counter() - start,
             "offline_load": "sys.path.insert(0, assets/code_directory); from dinov2.hub.backbones import dinov2_vits14; model=dinov2_vits14(pretrained=False); model.load_state_dict(torch.load(assets/weights,map_location='cpu',weights_only=True),strict=True)",
             "input_normalization": "RGB /255 then ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]",
             "important": "Keep official default img_size=518 for strict positional-embedding load; runtime spatial input may be a multiple of 14. Official code unchanged."}
    write_json(ROOT / "review" / "assets_probe_dino_cpu.json", check)
    manifest["teacher_cpu_check"] = check
    print("Offline DINO CPU strict reload and forward PASS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--copy-teacher", action="store_true")
    parser.add_argument("--galaxy", action="store_true")
    parser.add_argument("--typhoon", action="store_true")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / "asset_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "schema_version": 1, "created_utc": now(), "external": {},
        "limits": {"max_network_bytes": LIMIT, "max_images_per_source": 64},
        "purpose": "Bounded feasibility pilot, not foundation-model pretraining scale; no external image is auroral spatial ground truth"}
    net = BoundedNetwork()
    tasks = [("teacher", args.all or args.copy_teacher, lambda: copy_teacher(manifest)),
             ("galaxy_zoo2", args.all or args.galaxy, lambda: galaxy_sample(net, manifest)),
             ("digital_typhoon", args.all or args.typhoon, lambda: typhoon_sample(net, manifest)),
             ("teacher_cpu_check", args.all or args.cpu_check, lambda: cpu_check(manifest))]
    failures = []
    for name, enabled, func in tasks:
        if not enabled:
            continue
        try:
            func()
        except Exception as exc:
            failure = {"status": "pending", "utc": now(), "reason": f"{type(exc).__name__}: {exc}"}
            if name in ("galaxy_zoo2", "digital_typhoon"):
                partial = manifest["external"].get(name, {})
                manifest["external"][name] = {**partial, **failure, "sample_count": len(partial.get("images", []))}
            else:
                manifest[name + "_failure"] = failure
            failures.append({"task": name, **failure})
            print(f"PENDING {name}: {failure['reason']}", flush=True)
        finally:
            manifest["updated_utc"] = now()
            manifest["network_bytes_received"] = net.log["network_bytes_received"]
            manifest["download_log"] = record_file(net.logpath)
            write_json(path, manifest)
    manifest["updated_utc"] = now()
    manifest["network_bytes_received"] = net.log["network_bytes_received"]
    manifest["network_initial_probe_allowance_bytes"] = net.log.get("initial_probe_allowance_bytes", 0)
    manifest["download_log"] = record_file(net.logpath)
    write_json(path, manifest)
    pending_sources = {name: entry["status"] for name, entry in manifest["external"].items()
                       if entry.get("status") != "downloaded_small_sample"}
    probe = {"utc": now(), "status": "complete_with_pending" if failures or pending_sources else "complete",
             "asset_manifest": record_file(path), "network_bytes_received": net.log["network_bytes_received"],
             "limit_bytes": LIMIT, "failures": failures, "pending_sources": pending_sources,
             "source_code_sha256": digest(Path(__file__))}
    write_json(ROOT / "review" / "assets_probe_summary.json", probe)
    print(json.dumps(probe, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
