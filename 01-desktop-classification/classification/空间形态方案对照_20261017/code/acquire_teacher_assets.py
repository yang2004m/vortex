"""Acquire only public official DINOv2 assets; never installs or executes code.

Run with python -B. All writes remain inside this experiment. This script does
not request, discover, or use credentials, and does not access DINOv3 weights.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
REPO = "https://github.com/facebookresearch/dinov2"
WEIGHT_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
CODE = ASSETS / f"dinov2_{COMMIT}"


def fetch(url, attempts=4):
    error = None
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers={"User-Agent": "classification-research-asset-audit"}), timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError, OSError) as exc:
            error = exc
            if attempt + 1 < attempts:
                time.sleep(1 + attempt)
    raise error


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    tree_url = f"https://api.github.com/repos/facebookresearch/dinov2/git/trees/{COMMIT}?recursive=1"
    tree_bytes = fetch(tree_url)
    tree = json.loads(tree_bytes)
    tree_path = ASSETS / "dinov2_tree_api.json"
    tree_path.write_bytes(tree_bytes)
    selected = {
        "LICENSE", "README.md", "MODEL_CARD.md", "dinov2/__init__.py",
        "dinov2/models/__init__.py", "dinov2/models/vision_transformer.py",
        "dinov2/data/transforms.py", "dinov2/hub/backbones.py", "dinov2/hub/utils.py",
    }
    selected.update(item["path"] for item in tree["tree"]
                    if item["type"] == "blob" and item["path"].startswith("dinov2/layers/")
                    and item["path"].endswith(".py"))
    records = []
    for item in tree["tree"]:
        name = item["path"]
        if name not in selected:
            continue
        target = CODE / name
        blob_url = f"https://api.github.com/repos/facebookresearch/dinov2/git/blobs/{item['sha']}"
        if not target.exists():
            blob = json.loads(fetch(blob_url))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(blob["content"]))
        record = dict(path=target.relative_to(ASSETS).as_posix(), bytes=target.stat().st_size,
                      sha256=sha(target), github_blob_sha=item["sha"], download_url=blob_url,
                      source_url=f"https://github.com/facebookresearch/dinov2/blob/{COMMIT}/{name}")
        records.append(record)
        print("code", name, record["sha256"], flush=True)
    target = ASSETS / "dinov2_vits14_pretrain.pth"
    if not target.exists():
        temporary = target.with_suffix(".pth.part")
        print("downloading public official DINOv2 weights", flush=True)
        with urlopen(Request(WEIGHT_URL, headers={"User-Agent": "classification-research-asset-audit"}), timeout=60) as response:
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        os.replace(temporary, target)
    records.append(dict(path=target.name, bytes=target.stat().st_size, sha256=sha(target),
                        download_url=WEIGHT_URL, source_url=WEIGHT_URL))
    records.append(dict(path=tree_path.name, bytes=tree_path.stat().st_size, sha256=sha(tree_path),
                        download_url=tree_url, source_url=tree_url))
    manifest = dict(schema_version=1, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                    model_name="dinov2_vits14", architecture="ViT-S/14", dimension=384,
                    model_family="DINOv2", code_repository=REPO, code_commit=COMMIT,
                    code_directory=CODE.relative_to(ASSETS).as_posix(), weights=target.name,
                    weights_sha256=sha(target), license="Apache-2.0 (official LICENSE; model card)",
                    public_download=True, authentication_used=False, installed_packages=False,
                    default_teacher_image_size=280, patch_size=14, default_dense_grid=[20, 20],
                    files=sorted(records, key=lambda item: item["path"]))
    (ASSETS / "teacher_asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(ASSETS / "teacher_asset_manifest.json"),
                      "weights_sha256": manifest["weights_sha256"], "file_count": len(records)}), flush=True)


if __name__ == "__main__":
    main()
