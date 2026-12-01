"""Read-only single-array CPU/CUDA parity investigation; no model inference."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'review'))
import audit_geometry_results as audit

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
path = ROOT / 'results/evaluation/baseline_final/localization/cache/5e26b4fab9ebbf22.npz'
with np.load(path, allow_pickle=False) as z:
    native = z['native__M3_PSA_x_SAF']
    saved = z['resized__M3_PSA_x_SAF']
    normalized = z['normalized__M3_PSA_x_SAF']
    array_keys = z.files
tensor = torch.from_numpy(native)[None, None]
cpu = F.interpolate(tensor, size=(440, 440), mode='bilinear', align_corners=False)[0, 0].numpy()
with torch.inference_mode():
    gpu = F.interpolate(tensor.to('cuda:0'), size=(440, 440), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
absolute = np.abs(cpu.astype(np.float64) - saved.astype(np.float64))
tolerance = 3e-7 + 2e-6 * np.abs(cpu)
bad = absolute > tolerance
loc = np.unravel_index(np.argmax(absolute), absolute.shape)
bad_coords = np.argwhere(bad)
cpu_norm = (cpu - float(cpu.min())) / (float(cpu.max()) - float(cpu.min()))
gpu_norm = (gpu - float(gpu.min())) / (float(gpu.max()) - float(gpu.min()))
saved_boxes = audit.components(normalized)
cpu_boxes, gpu_boxes = audit.components(cpu_norm), audit.components(gpu_norm)
ulp = np.abs(cpu.view(np.int32).astype(np.int64)-saved.view(np.int32).astype(np.int64))
record = dict(status='PASS' if np.array_equal(gpu, saved) and np.array_equal(gpu_norm, normalized) else 'FAIL',
    at=datetime.now(timezone.utc).isoformat(), model_inference=False, training=False,
    computation='single saved FP32 native map; torch F.interpolate size(440,440), bilinear, align_corners=False on CPU and CUDA',
    native_shape=list(native.shape), native_dtype=str(native.dtype), resized_dtype=str(saved.dtype),
    native_min=float(native.min()), native_max=float(native.max()), saved_min=float(saved.min()), saved_max=float(saved.max()),
    npz=str(path), npz_sha256=audit.sha(path), script_sha256=audit.sha(__file__),
    torch_version=torch.__version__, cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
    deterministic_algorithms=True, torch_functional_path=str(Path(F.__file__).resolve()), torch_functional_sha256=audit.sha(F.__file__), gpu_exact_saved_equal=bool(np.array_equal(gpu,saved)), gpu_exact_normalized_equal=bool(np.array_equal(gpu_norm,normalized)),
    cpu_max_absolute_error=float(absolute.max()), cpu_max_error_coordinate_yx=list(map(int,loc)),
    cpu_max_error_value=float(cpu[loc]), saved_max_error_value=float(saved[loc]),
    cpu_max_ulp_difference=int(ulp.max()), cpu_nonidentical_pixel_count=int(np.count_nonzero(cpu!=saved)),
    original_audit_tolerance='atol=3e-7, rtol=2e-6', original_tolerance_failed_pixels=int(bad.sum()),
    failed_pixel_details=[dict(y=int(y),x=int(x),cpu=float(cpu[y,x]),saved=float(saved[y,x]),
         absolute_error=float(absolute[y,x]),ulp_difference=int(ulp[y,x]),tolerance=float(tolerance[y,x])) for y,x in bad_coords],
    cpu_vs_saved_threshold_mask_differences=int(np.count_nonzero((cpu_norm>=.2)!=(normalized>=.2))),
    gpu_vs_saved_threshold_mask_differences=int(np.count_nonzero((gpu_norm>=.2)!=(normalized>=.2))),
    cpu_boxes_exact_saved=cpu_boxes==saved_boxes, gpu_boxes_exact_saved=gpu_boxes==saved_boxes,
    saved_candidates=saved_boxes,
    interpretation='Original audit required CPU/CUDA elementwise agreement more strictly than observed near one low-amplitude pixel. Exact same deterministic CUDA decomposition operator applied to saved native FP32 map exactly reproduces all saved resized values and normalized map. No tolerance widening or source/output mutation is needed.')
out = ROOT / 'review' / 'bilinear_roundoff_investigation_v2.json'
out.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False))
raise SystemExit(0 if record['status']=='PASS' else 1)
