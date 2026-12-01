"""模型接口。流程：模型按阶段加载 → 张量推理 → 结构化原始产物 → 释放显存。"""

from contextlib import contextmanager, nullcontext
from importlib import import_module
import gc
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Config, WORKSPACE
from .knowledge import normalize
from .storage import digest, model_stamp, stable_digest

RETRIEVAL_INSTRUCTION = "Represent this auroral observation or morphology evidence for retrieval."


def qwen_core():
    """使用已在本机试跑的 Qwen 权重和量化加载代码。"""
    examples = str(WORKSPACE / "Qwen_Model_Kit" / "examples")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    return import_module("qwen_core")


def peft_module():
    try:
        return import_module("peft")
    except ModuleNotFoundError as error:
        raise RuntimeError("LoRA 需要 PEFT。请用本项目 requirements-train.txt 安装。") from error


def embedding_model_id(cfg: Config, adapter: Path | None = None) -> str:
    identity = {
        "model": model_stamp(cfg.paths["embedding"]), "int8": cfg.models["embedding_8bit"],
        "image_side": cfg.models["image_side"], "instruction": RETRIEVAL_INSTRUCTION,
        "adapter": model_stamp(adapter) if adapter else None,
    }
    if cfg.models.get("embedding_bf16", False):
        identity["bf16"] = True
    return stable_digest(identity)


def image_with_limit(image: Image.Image, side: int) -> Image.Image:
    if max(image.size) <= side:
        return image
    image = image.copy()
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    return image


@contextmanager
def loaded(factory):
    """生产与测试使用同一个调度接口，任一重模型阶段结束即清理引用。"""
    model = factory()
    try:
        yield model
    finally:
        close = getattr(model, "close", None)
        if close:
            close()
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class ResidentModels:
    """在单进程的同配置推理中复用模型，退出时统一释放显存。"""

    def __init__(self):
        self.instances = {}

    def open(self, name, factory):
        if name not in self.instances:
            self.instances[name] = factory()
        return nullcontext(self.instances[name])

    def close(self):
        while self.instances:
            _, model = self.instances.popitem()
            model.close()
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Embedder:
    def __init__(self, cfg: Config, adapter: Path | None = None, projection: Path | None = None):
        self.cfg = cfg
        self.model = qwen_core().load_embedder(cfg.paths["embedding"],
                                              int8=cfg.models["embedding_8bit"],
                                              bf16=cfg.models.get("embedding_bf16", False))
        self.adapter = adapter
        if adapter:
            self.model.model = peft_module().PeftModel.from_pretrained(
                self.model.model, str(adapter), is_trainable=False).eval()
        self.projection = None
        if projection:
            with np.load(projection, allow_pickle=False) as file:
                if str(file["embedding_id"].item()) != embedding_model_id(cfg, adapter):
                    raise ValueError("投影权重的 Embedding 版本与当前配置不一致。")
                self.projection = file["delta"]

    def encode(self, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        batch_size = self.cfg.models["embedding_batch_size"]
        side = self.cfg.models["image_side"]
        base, adapted = [], []
        for start in range(0, len(rows), batch_size):
            group = []
            for row in rows[start:start + batch_size]:
                group.append({"image": image_with_limit(row["image"], side),
                              "instruction": RETRIEVAL_INSTRUCTION} if "image" in row
                             else {"text": row["text"], "instruction": RETRIEVAL_INSTRUCTION})
            if self.adapter:
                with self.model.model.disable_adapter():
                    base.append(self._vectors(group))
                adapted.append(self._vectors(group))
            else:
                batch = self._vectors(group)
                base.append(batch)
                adapted.append(batch)
        original, domain = normalize(np.concatenate(base)), normalize(np.concatenate(adapted))
        if self.projection is not None:
            domain = normalize(domain + domain @ self.projection)
        return original, domain

    def _vectors(self, rows) -> np.ndarray:
        return self.model.process(rows, normalize=True).float().cpu().numpy()

    def close(self):
        self.model = None


def render_request(processor, request, cfg: Config, answer: str | None = None):
    """训练和推理共用相同视觉顺序与缩放。输出前缀用于屏蔽 SFT 的用户 token。"""
    images = [image_with_limit(image, cfg.models["image_side"] if index < request.target_views
                              else cfg.models["reference_side"])
              for index, image in enumerate(request.images)]
    messages = [{"role": "user", "content": [
        *({"type": "image", "image": image} for image in images),
        {"type": "text", "text": request.text},
    ]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if answer is None:
        return processor(text=[prefix], images=images, padding=True, return_tensors="pt"), None
    messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = processor(text=[full], images=images, padding=True, return_tensors="pt")
    boundary = processor(text=[prefix], images=images, padding=True, return_tensors="pt")
    size = boundary.input_ids.shape[1]
    if size >= encoded.input_ids.shape[1] or not encoded.input_ids[:, :size].equal(boundary.input_ids):
        raise ValueError("助手回复与 Qwen 聊天模板的监督边界不匹配。")
    return encoded, size


class Instruct:
    def __init__(self, cfg: Config, adapter: Path | None = None):
        self.cfg = cfg
        self.model, self.processor, self.quantization = qwen_core().load_instruct(
            cfg.paths["instruct"], four_bit=cfg.models["instruct_4bit"],
            bf16=cfg.models.get("instruct_bf16", False))
        if adapter:
            self.model = peft_module().PeftModel.from_pretrained(self.model, str(adapter)).eval()

    def frame_vector(self, request) -> np.ndarray:
        """Read the final prompt position before generation or the LM head."""
        import torch

        inputs, _ = render_request(self.processor, request, self.cfg)
        inputs = inputs.to(self.model.device)
        base = self.model.get_base_model() if hasattr(self.model, "peft_config") else self.model
        with torch.inference_mode():
            hidden = base.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        return hidden[0, -1].float().cpu().numpy()

    def answer(self, request) -> dict:
        import torch
        inputs, _ = render_request(self.processor, request, self.cfg)
        inputs = inputs.to(self.model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=self.cfg.models["max_new_tokens"],
                                         do_sample=False, temperature=None, top_p=None, top_k=None)
        generated = tokens[:, inputs.input_ids.shape[1]:]
        eos = self.model.generation_config.eos_token_id
        endings = eos if isinstance(eos, (list, tuple)) else [eos]
        return {"answer": self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip(),
                "seconds": round(time.perf_counter() - started, 3),
                "tokens": generated.shape[1], "truncated": int(generated[0, -1]) not in endings}

    def close(self):
        self.model = None
        self.processor = None


class Dino:
    def __init__(self, cfg: Config):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = cfg.models["dino_device"]
        self.side = cfg.models["dino_side"]
        path = cfg.paths["dino"]
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval().to(self.device)

    def detect(self, image: Image.Image, phrase: str) -> dict:
        import torch
        started = time.perf_counter()
        inputs = self.processor(images=image, text=phrase + ".",
                                size={"shortest_edge": self.side, "longest_edge": self.side},
                                return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
        logits = output.logits[0].float().cpu()
        boxes = output.pred_boxes[0].float().cpu()
        centers, spans = boxes[:, :2], boxes[:, 2:]
        local = torch.cat((centers - spans / 2, centers + spans / 2), dim=1)
        local = local * torch.tensor([*image.size, *image.size])
        return {"boxes": local.numpy(), "scores": logits.sigmoid().amax(dim=1).numpy(),
                "logits": logits.numpy(), "cxcywh": boxes.numpy(),
                "input_ids": inputs.input_ids.cpu().numpy(),
                "seconds": round(time.perf_counter() - started, 3)}

    def close(self):
        self.model = None
        self.processor = None


def index_identity(cfg: Config, embedding_adapter: Path | None, projection: Path | None) -> str:
    return stable_digest([embedding_model_id(cfg, embedding_adapter),
                          digest(projection) if projection else None])
