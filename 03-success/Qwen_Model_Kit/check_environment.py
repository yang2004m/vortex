import importlib
import json
import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor

root = Path(__file__).resolve().parent
report = {'python': sys.version, 'executable': sys.executable, 'sys_path': sys.path, 'packages': {}}
for name in ['torch', 'torchvision', 'transformers', 'accelerate', 'bitsandbytes', 'qwen_vl_utils', 'numpy', 'PIL']:
    mod = importlib.import_module(name)
    report['packages'][name] = {'version': getattr(mod, '__version__', 'unknown'), 'file': mod.__file__}
    assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__
report['cuda_available'] = torch.cuda.is_available()
if report['cuda_available']:
    report['gpu'] = torch.cuda.get_device_name(0)
    report['cuda_matmul'] = (torch.ones((8, 8), device='cuda') @ torch.ones((8, 8), device='cuda')).sum().item()
report['models'] = {}
for folder in (root / 'models').iterdir():
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    AutoProcessor.from_pretrained(folder, local_files_only=True)
    report['models'][folder.name] = cfg.model_type
report['status'] = 'passed'
(root / 'environment_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
