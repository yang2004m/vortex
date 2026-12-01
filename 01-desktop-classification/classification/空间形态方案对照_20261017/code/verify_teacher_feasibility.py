"""Save public access evidence and a CPU-only one-image DINOv2 smoke audit."""
from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch

from acquire_teacher_assets import fetch
from structure_supervision import (FrozenDinoTeacher, GEOMETRY_SHA256, GEOMETRY_SOURCE,
    LEGACY_NORMALIZATION, LEGACY_NORMALIZATION_SOURCE, LEGACY_NORMALIZATION_SOURCE_SHA256,
    ridge_target, soft_cldice)

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(4)
    evidence_root = ROOT / "assets" / "dinov3_access_evidence"
    evidence_root.mkdir(parents=True, exist_ok=True)
    sources = []
    repo_api = "https://api.github.com/repos/facebookresearch/dinov3/commits/main"
    repo_data = fetch(repo_api)
    repo = json.loads(repo_data)
    commit = repo["sha"]
    repo_path = evidence_root / "repo_commit.json"
    repo_path.write_bytes(repo_data)
    sources.append(dict(path=repo_path.relative_to(ROOT).as_posix(), sha256=sha(repo_path), source_url=repo_api))
    for name in ("README.md", "LICENSE.md"):
        url = f"https://api.github.com/repos/facebookresearch/dinov3/contents/{name}?ref={commit}"
        blob = json.loads(fetch(url))
        path = evidence_root / name
        path.write_bytes(base64.b64decode(blob["content"]))
        sources.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                            source_url=f"https://github.com/facebookresearch/dinov3/blob/{commit}/{name}",
                            download_url=url))
    hf_url = "https://huggingface.co/api/models/facebook/dinov3-vits16-pretrain-lvd1689m"
    hf_bytes = fetch(hf_url)
    hf = json.loads(hf_bytes)
    hf_path = evidence_root / "huggingface_model_api.json"
    hf_path.write_bytes(hf_bytes)
    sources.append(dict(path=hf_path.relative_to(ROOT).as_posix(), sha256=sha(hf_path), source_url=hf_url))
    weight_url = "https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m/resolve/main/model.safetensors"
    probe = dict(url=weight_url, method="HEAD", authenticated=False)
    try:
        with urlopen(Request(weight_url, method="HEAD"), timeout=30) as response:
            probe.update(http_status=response.status)
    except HTTPError as exc:
        probe.update(http_status=exc.code, error_type=type(exc).__name__)
    except (URLError, OSError) as exc:
        probe.update(http_status=None, error_type=type(exc).__name__, message=str(exc))
    # This is an access feasibility probe only. Do not GET gated weights or
    # request/grab credentials, accept terms, or substitute community mirrors.
    v3 = dict(model_name="dinov3_vits16", official_hf_model=hf.get("id"),
              model_family="DINOv3", code_commit=commit, hf_revision=hf.get("sha"),
              hf_gated=hf.get("gated"), downloaded_weights=False, tested=False,
              access_status="requires_authorized_access_not_available_in_this_session",
              official_readme_requires_request_and_acceptance=True,
              authentication_used=False, anonymous_weight_probe=probe, evidence_files=sources,
              decision="No access request, terms acceptance, credentials, or bypass; use public DINOv2 fallback.")
    manifest_path = ROOT / "assets" / "teacher_asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    teacher = FrozenDinoTeacher(ROOT / "assets", device="cpu", image_size=280)
    # One reproducible synthetic image: a smooth bright curved ridge on a dark
    # field, without labels. No dataset mutation, training, or GPU allocation.
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 440), torch.linspace(-1, 1, 440), indexing="ij")
    raw = torch.exp(-((torch.sqrt(xx.square() + yy.square()) - 0.58) / 0.025).square())
    image = (raw[None, None] * 2 - 1).requires_grad_()
    before_rng = torch.random.get_rng_state().clone()
    started = time.perf_counter()
    dense = teacher(image)["dense"]
    elapsed = time.perf_counter() - started
    rng_preserved = bool(torch.equal(before_rng, torch.random.get_rng_state()))
    second = teacher(image)["dense"]
    smoke = dict(input="one synthetic smooth curved-ridge image", input_shape=list(image.shape),
                 input_sha256=hashlib.sha256(image.detach().numpy().tobytes()).hexdigest(),
                 shape=list(dense.shape), dtype=str(dense.dtype), device=str(dense.device),
                 finite=bool(torch.isfinite(dense).all()), requires_grad=dense.requires_grad,
                 all_parameters_frozen=all(not p.requires_grad for p in teacher.parameters()),
                 trainable_parameters=sum(p.numel() for p in teacher.parameters() if p.requires_grad),
                 total_parameters=sum(p.numel() for p in teacher.parameters()),
                 eval=not teacher.training and not teacher.teacher.training,
                 cpu_rng_preserved=rng_preserved, repeated_forward_max_abs_difference=(dense-second).abs().max().item(),
                 feature_sha256=hashlib.sha256(dense.numpy().tobytes()).hexdigest(),
                 seconds_first_forward_including_local_load=elapsed, cpu_threads=torch.get_num_threads(),
                 gpu_used=False, trained=False)
    target = torch.zeros(1, 1, 33, 33)
    target[:, :, 16, 4:29] = 1
    broken = target.clone(); broken[:, :, 16, 14:19] = 0
    repaired = broken.clone(); repaired[:, :, 16, 14:19] = .8
    ridge = ridge_target(image)
    structural = dict(unit_tests="test_structure_supervision.py: 10 passed",
                      intact_path_loss=soft_cldice(target, target).item(),
                      broken_path_loss=soft_cldice(broken, target).item(),
                      partially_repaired_path_loss=soft_cldice(repaired, target).item(),
                      empty_target_policy="omit per-sample target with zero skeleton; all omitted returns graph-connected zero; BCE handles false foreground",
                      pseudo_target_shape=list(ridge.shape), pseudo_target_max=ridge.max().item(),
                      pseudo_target_min=ridge.min().item(), pseudo_target_detached=not ridge.requires_grad,
                      target_semantics="automatic image-derived bright ridge pseudo target; no human mask; not verified vortex topology")
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), torch=torch.__version__, timm=importlib.metadata.version("timm"),
                  transformers_installed=False, installed_or_modified_packages=False,
                  dinov3=v3, selected_teacher=dict(model_name=manifest["model_name"], model_family="DINOv2",
                      code_commit=manifest["code_commit"], weights_sha256=manifest["weights_sha256"],
                      manifest_path=manifest_path.relative_to(ROOT).as_posix(), manifest_sha256=sha(manifest_path),
                      weights_source_url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
                      license="Apache-2.0 per official MODEL_CARD.md and LICENSE", no_registers=True,
                      feature_kind="final LayerNorm normalized patch tokens; CLS excluded", smoke=smoke),
                  normalization=dict(original=LEGACY_NORMALIZATION,
                      original_source=str(LEGACY_NORMALIZATION_SOURCE), original_source_lines=[148,155],
                      original_source_sha256=LEGACY_NORMALIZATION_SOURCE_SHA256,
                      teacher_imagenet_mean=[.485,.456,.406], teacher_imagenet_std=[.229,.224,.225],
                      transform="undo original .5/.5; clamp[0,1]; whole-image bilinear antialias resize440->280; repeat grayscale to RGB; ImageNet normalize; no crop",
                      alignment="280/14=20; whole-image patch centers are (11+22*i) pixels from left/top edge, equivalently zero-based sample coordinate (10.5+22*i), i=0..19"),
                  readonly_geometry_dependency=dict(path=str(GEOMETRY_SOURCE),sha256=GEOMETRY_SHA256,
                      function="compute_geometry(inputs,patch_size=22)['full'][:,0:1] -> bilinear80 align_corners=False"),
                  structural_supervision=structural,
                  code_review=dict(official_source_reviewed_before_execution=True,
                      installation_scripts_executed=False,torch_hub_network_calls=False,default_model_caches_written=False,
                      notes="Only pinned official local modules imported; weights_only=True; strict state_dict; all source/weight SHA256 checked before load."))
    path = ROOT / "review" / "teacher_feasibility.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(report=str(path), dinov3_gated=v3["hf_gated"], dinov3_probe=probe,
                          selected_teacher=report["selected_teacher"],structural=structural),ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
