"""Frozen Qwen3-VL-4B-Instruct wrapper (4-bit inference only)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image

from hvrg_utils.common import P, load_config


class InstructWrapper:
    _instance: Optional["InstructWrapper"] = None

    def __init__(self, use_4bit: bool = True):
        cfg = load_config("qwen_instruct")
        p = P()
        self.cfg = cfg
        self.model_id = str(p["qwen_instruct"])
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        kwargs = {"local_files_only": True, "trust_remote_code": True}
        if use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float16
            kwargs["device_map"] = "auto"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad = False
        self.processor = AutoProcessor.from_pretrained(self.model_id, local_files_only=True,
                                                       trust_remote_code=True)
        try:
            self.processor.tokenizer.padding_side = "left"
        except Exception:
            pass
        self.gen_cfg = cfg["generation"]

    @classmethod
    def get(cls, use_4bit: bool = True) -> "InstructWrapper":
        if cls._instance is None:
            cls._instance = cls(use_4bit)
        return cls._instance

    def build_inputs(self, images: List[Image.Image], prompt: str):
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")

    @torch.no_grad()
    def generate_many(self, items, max_new_tokens: int = 110):
        """Batch generation for a list of (images, prompt) pairs."""
        t0 = time.time()
        msgs = []
        for images, prompt in items:
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": prompt})
            msgs.append([{"role": "user", "content": content}])
        inputs = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True)
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens),
                                  do_sample=False,
                                  repetition_penalty=float(self.gen_cfg["repetition_penalty"]))
        gen = out[:, inputs["input_ids"].shape[1]:]
        texts = self.processor.batch_decode(gen, skip_special_tokens=True)
        secs = time.time() - t0
        return [{"text": t.strip(), "seconds": secs / max(1, len(items)),
                 "input_tokens": int(inputs["input_ids"].shape[1]),
                 "output_tokens": int(gen.shape[1]),
                 "peak_memory_gb": float(torch.cuda.max_memory_allocated() / 1e9)
                 if torch.cuda.is_available() else 0.0} for t in texts]

    @torch.no_grad()
    def generate(self, images: List[Image.Image], prompt: str,
                 max_new_tokens: Optional[int] = None) -> Dict:
        t0 = time.time()
        inputs = self.build_inputs(images, prompt)
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v)
                  for k, v in inputs.items()}
        out = self.model.generate(
            **inputs, max_new_tokens=int(max_new_tokens or self.gen_cfg["max_new_tokens"]),
            do_sample=False, repetition_penalty=float(self.gen_cfg["repetition_penalty"]))
        gen = out[:, inputs["input_ids"].shape[1]:]
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return {"text": text, "seconds": time.time() - t0,
                "input_tokens": int(inputs["input_ids"].shape[1]),
                "output_tokens": int(gen.shape[1]),
                "peak_memory_gb": float(torch.cuda.max_memory_allocated() / 1e9)
                if torch.cuda.is_available() else 0.0}
