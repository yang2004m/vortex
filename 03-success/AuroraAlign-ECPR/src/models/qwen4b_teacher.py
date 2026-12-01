"""Frozen Qwen3-VL-4B-Instruct pairwise teacher (BF16, Transformers)."""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image

from ecpr_utils.common import P, load_config


class Qwen4BTeacher:
    _instance: Optional["Qwen4BTeacher"] = None

    def __init__(self):
        cfg = load_config("environment")["teacher"]
        p = P()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.cfg = cfg
        self.model_id = str(p["qwen_teacher"])
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=torch.bfloat16, device_map="auto",
            local_files_only=True, trust_remote_code=True)
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad = False
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, local_files_only=True, trust_remote_code=True)
        try:
            self.processor.tokenizer.padding_side = "left"
        except Exception:
            pass

    @classmethod
    def get(cls) -> "Qwen4BTeacher":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @torch.no_grad()
    def compare_batch(self, items: List[Tuple[Image.Image, Image.Image, str]],
                      max_new_tokens: Optional[int] = None) -> List[Dict]:
        """items = [(img_A, img_B, prompt), ...]."""
        msgs = []
        for a, b, prompt in items:
            content = [{"type": "image", "image": a},
                       {"type": "image", "image": b},
                       {"type": "text", "text": prompt}]
            msgs.append([{"role": "user", "content": content}])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        out = self.model.generate(
            **inputs, max_new_tokens=int(max_new_tokens or self.cfg["max_new_tokens"]),
            do_sample=False, repetition_penalty=1.0)
        gen = out[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(gen, skip_special_tokens=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        peak = float(torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for k, t in enumerate(texts):
            tokens = gen[k].tolist()
            end = next((j for j, token in enumerate(tokens) if token in eos_ids), None)
            results.append({"text": t.strip(), "seconds": secs / max(1, len(items)),
                            "batch_seconds": secs,
                            "input_tokens": int(inputs["attention_mask"][k].sum()),
                            "output_tokens": end + 1 if end is not None else len(tokens),
                            "truncated": end is None,
                            "peak_memory_gb": peak})
        return results

    def compare(self, a: Image.Image, b: Image.Image, prompt: str) -> Dict:
        return self.compare_batch([(a, b, prompt)], max_new_tokens=128)[0]
