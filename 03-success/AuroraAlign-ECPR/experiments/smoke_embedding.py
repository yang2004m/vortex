import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P

p = P()
t0 = time.time()
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
proc = AutoProcessor.from_pretrained(p["qwen_embedding"], local_files_only=True,
                                     trust_remote_code=True)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    p["qwen_embedding"], torch_dtype=torch.bfloat16, device_map="auto",
    local_files_only=True, trust_remote_code=True)
model.eval()
print("EMBED_LOAD_OK", round(time.time() - t0, 1),
      round(torch.cuda.max_memory_allocated() / 1e9, 2),
      sum(x.numel() for x in model.parameters()) / 1e9)
