"""Check dependencies and synthetic GPU operations without reading datasets."""

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from datetime import datetime, timedelta, timezone


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("verification.json"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    source = project / "classification"
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    os.environ.setdefault("MPLCONFIGDIR", str(project / "environment" / ".matplotlib"))
    report = {
        "checked_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "project": str(project),
        "scope": "dependency imports and synthetic GPU checks; no dataset, checkpoint, or training run",
        "packages": {},
        "checks": {},
        "errors": [],
    }
    packages = {
        "torch": "torch", "torchvision": "torchvision", "timm": "timm",
        "numpy": "numpy", "Pillow": "PIL", "opencv-python": "cv2",
        "scipy": "scipy", "scikit-learn": "sklearn", "scikit-image": "skimage",
        "pandas": "pandas", "matplotlib": "matplotlib", "PyYAML": "yaml",
        "einops": "einops", "tqdm": "tqdm", "pytorch-lightning": "pytorch_lightning",
        "torchmetrics": "torchmetrics", "tensorboard": "tensorboard",
        "fvcore": "fvcore", "thop": "thop", "ptflops": "ptflops", "ipdb": "ipdb",
    }
    for distribution, module in packages.items():
        try:
            importlib.import_module(module)
            report["packages"][distribution] = importlib.metadata.version(distribution)
        except Exception:
            report["errors"].append({"check": "import " + module, "traceback": traceback.format_exc()})

    if not report["errors"]:
        try:
            import cv2
            import numpy as np
            import torch
            from torchvision.ops import nms

            assert torch.cuda.is_available(), "CUDA is unavailable"
            report["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "cuda_runtime": torch.version.cuda,
                "compute_capability": list(torch.cuda.get_device_capability(0)),
                "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            }
            torch.manual_seed(26)
            tensor = torch.from_numpy(np.ones((4, 4), dtype=np.float32)).cuda()
            assert float((tensor @ tensor).sum().item()) == 64.0
            report["checks"]["numpy_cuda_matmul"] = "passed"
            boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], dtype=torch.float32, device="cuda")
            scores = torch.tensor([0.9, 0.8], device="cuda")
            assert nms(boxes, scores, 0.5).tolist() == [0]
            report["checks"]["torchvision_cuda_nms"] = "passed"
            binary = np.zeros((16, 16), dtype=np.uint8)
            binary[3:8, 4:9] = 1
            assert cv2.connectedComponentsWithStats(binary, connectivity=8)[0] == 2
            report["checks"]["opencv_connected_components"] = "passed"

            sys.path.insert(0, str(source))
            model_module = importlib.import_module("VIT.models.Deit")
            model = model_module.deit_p2_base_patch16_224(pretrained=False, num_classes=2).cuda()
            model.eval()
            sample = torch.rand((1, 1, 440, 440), device="cuda")
            with torch.inference_mode():
                logits, maps = model(sample)
            assert list(logits.shape) == [1, 2]
            assert list(maps.shape) == [1, 2, 20, 20]
            assert torch.isfinite(logits).all() and torch.isfinite(maps).all()
            report["checks"]["ppcam_random_forward"] = {
                "logits_shape": list(logits.shape), "map_shape": list(maps.shape),
                "parameters": sum(p.numel() for p in model.parameters()),
            }
            model.train()
            model.zero_grad(set_to_none=True)
            train_logits = model(sample)
            loss = torch.nn.functional.cross_entropy(train_logits, torch.tensor([1], device="cuda"))
            loss.backward()
            assert model.head.weight.grad is not None
            assert torch.isfinite(model.head.weight.grad).all()
            assert model.patch_embed.proj.weight.grad is not None
            assert model.blocks[0].attn.qkv.weight.grad is not None
            assert model.blocks[0].attn_chan.qkv.weight.grad is not None
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            torch.cuda.synchronize()
            report["checks"]["ppcam_synthetic_backward"] = "passed; no optimizer step"
            report["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
            del model, sample, logits, maps, train_logits, loss
            torch.cuda.empty_cache()

            spec = importlib.util.spec_from_file_location("backgroundcam_environment_check", source / "BackgroundCAM" / "network.py")
            network = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(network)
            assert hasattr(network, "WSOLSystem")
            report["checks"]["backgroundcam_module_import"] = "passed; no pretrained model constructed"
            sys.path.insert(0, str(source / "codex" / "experiments" / "pilot_39" / "code"))
            protocol = importlib.import_module("localization_protocol")
            predictions = [{"component_id": 1, "box": [0, 0, 10, 10]}]
            result = protocol.deterministic_match(predictions, [[0, 0, 10, 10]], iou_threshold=0.5)
            assert len(result) == 1 and result[0]["iou"] == 1.0
            report["checks"]["localization_protocol_import_and_matching"] = "passed"
            report["matching_result_type"] = type(result).__name__
        except Exception:
            report["errors"].append({"check": "GPU and project compatibility", "traceback": traceback.format_exc()})

    report["status"] = "passed" if not report["errors"] else "failed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
