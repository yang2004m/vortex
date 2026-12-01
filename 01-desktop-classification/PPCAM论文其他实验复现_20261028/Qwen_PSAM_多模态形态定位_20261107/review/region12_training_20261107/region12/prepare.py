from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .common import ROOT, sha, utc, write


def load_official_vision(assets: Path):
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    official = json.loads((assets / "assets/official_encoder.json").read_text())
    config = json.loads((assets / "assets/config.json").read_text())
    assert sha(assets / "assets/config.json") == official["config_sha256"]
    assert (
        sha(assets / "assets/preprocessor_config.json")
        == official["preprocessor_sha256"]
    )
    vision_config = Qwen3VLVisionConfig(**config["vision_config"])
    vision_config._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLVisionModel(vision_config)
    state = {}
    digest = hashlib.sha256()
    with safe_open(
        str(assets / "assets/vision.safetensors"), framework="pt", device="cpu"
    ) as handle:
        for name in sorted(handle.keys()):
            short = name[len("model.visual.") :]
            tensor = handle.get_tensor(name)
            state[short] = tensor
            digest.update(short.encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    assert digest.hexdigest() == official["loaded_vision_tensor_sha256"]
    assert len(state) == 315
    model.load_state_dict(state, strict=True, assign=True)
    del state
    return model, official


def encode_text(model_path: Path, prompt_doc: dict, device: str):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    def last_token_pool(hidden, mask):
        positions = (
            torch.arange(mask.shape[1], device=mask.device)
            .expand_as(mask)
            .masked_fill(~mask.bool(), -1)
            .max(1)
            .values
        )
        return hidden[
            torch.arange(len(hidden), device=hidden.device), positions
        ]

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        padding_side="left",
    )
    model = (
        AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        .to(torch.device(device))
        .eval()
        .requires_grad_(False)
    )
    instruction = prompt_doc["instruction"]
    prompts = prompt_doc["prompts"]
    vectors = []
    started = 0
    for start in range(0, len(prompts), 8):
        batch = prompts[start : start + 8]
        texts = [
            f"Instruct: {instruction}\nQuery: {row['text_en']}" for row in batch
        ]
        encoded = tokenizer(
            texts, padding=True, truncation=False, return_tensors="pt"
        )
        assert encoded["input_ids"].shape[1] <= 256
        encoded = {
            key: value.to(torch.device(device)) for key, value in encoded.items()
        }
        started += len(batch)
        with torch.inference_mode():
            output = model(**encoded, use_cache=False)
            values = F.normalize(
                last_token_pool(output.last_hidden_state, encoded["attention_mask"]).float(),
                dim=1,
            )
        assert torch.isfinite(values).all()
        vectors.extend(values.cpu().numpy())
    assert started == len(prompts) == 96
    raw = np.stack(vectors).astype(np.float32)
    prototypes = []
    classes = prompt_doc["categories"]
    for category in classes:
        subset = np.stack(
            [
                vector
                for row, vector in zip(prompts, raw)
                if row["category_id"] == category["id"]
            ]
        )
        prototype = subset.mean(0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-12)
        prototypes.append(prototype)
    prototypes = np.stack(prototypes).astype(np.float32)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return raw, prototypes


def region_weights(mask_paths: list[Path]) -> np.ndarray:
    combined = np.zeros((14, 14), np.float32)
    for path in mask_paths:
        mask = np.asarray(Image.open(path).convert("L")) > 0
        cells = np.zeros((14, 14), np.float32)
        for y in range(14):
            y0, y1 = int(y * 440 / 14), int((y + 1) * 440 / 14)
            for x in range(14):
                x0, x1 = int(x * 440 / 14), int((x + 1) * 440 / 14)
                cells[y, x] = mask[y0:y1, x0:x1].mean()
        combined = np.maximum(combined, cells)
    combined = combined > 0.04
    if not combined.any():
        flat = int(np.argmax(combined))
        combined.reshape(-1)[flat] = True
    return combined.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--assets-root", required=True)
    parser.add_argument("--text-model", required=True)
    parser.add_argument("--output", default=str(ROOT / "prepared"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch
    from transformers import AutoImageProcessor

    dataset = Path(args.dataset_root).resolve()
    assets = Path(args.assets_root).resolve()
    text_model = Path(args.text_model).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "receipt.json"
    assert not receipt_path.exists(), "Prepared cache already exists; preserve it."

    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["rows"]
    categories = manifest["categories"]
    assert manifest["category_count"] == 12
    assert len(rows) == 1152
    class_to_index = {category["id"]: index for index, category in enumerate(categories)}
    labels = np.asarray(
        [class_to_index[row["category_id"]] for row in rows], dtype=np.int64
    )
    splits = np.asarray([row["split"] for row in rows])
    groups = [row["group_id"] for row in rows]
    image_ids = [row["id"] for row in rows]
    weights = np.stack(
        [
            region_weights([dataset / region["curve_mask"] for region in row["regions"]])
            for row in rows
        ]
    ).astype(np.float32)
    np.save(output / "region_weights_14x14.npy", weights, allow_pickle=False)
    np.save(output / "labels.npy", labels, allow_pickle=False)
    np.save(output / "splits.npy", splits, allow_pickle=False)
    write(output / "index.json", dict(image_ids=image_ids, groups=groups, categories=categories))

    prompt_doc = json.loads(
        (dataset / "category_prompts.json").read_text(encoding="utf-8")
    )
    assert [row["id"] for row in prompt_doc["categories"]] == [
        row["id"] for row in categories
    ]
    text_raw, text_prototypes = encode_text(
        text_model, prompt_doc, args.device
    )
    np.save(output / "text_96x1024.npy", text_raw, allow_pickle=False)
    np.save(output / "text_prototypes_12x1024.npy", text_prototypes, allow_pickle=False)

    model, official = load_official_vision(assets)
    device = torch.device(args.device)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model.to(device, dtype=torch.float16).eval().requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(
        str(assets / "assets"),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    features = np.lib.format.open_memmap(
        output / "visual_1152x2560x14x14.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), 2560, 14, 14),
    )
    region_features = np.zeros((len(rows), 2560), np.float32)
    global_features = np.zeros((len(rows), 2560), np.float32)
    started = completed = 0
    began = time.time()
    try:
        for start in range(0, len(rows), args.batch):
            batch_rows = rows[start : start + args.batch]
            images = []
            for row in batch_rows:
                path = dataset / row["image"]
                assert sha(path) == row["image_sha256"]
                with Image.open(path) as image:
                    images.append(
                        image.convert("RGB").resize(
                            (448, 448), Image.Resampling.BICUBIC
                        )
                    )
            encoded = processor(
                images=images, do_resize=False, return_tensors="pt"
            )
            assert encoded["image_grid_thw"].tolist() == [
                [1, 28, 28]
            ] * len(batch_rows)
            started += len(batch_rows)
            with torch.inference_mode():
                output_tokens = model(
                    encoded["pixel_values"].to(device, dtype=torch.float16),
                    encoded["image_grid_thw"].to(device),
                )
                tokens = (
                    output_tokens[0]
                    if isinstance(output_tokens, tuple)
                    else output_tokens.pooler_output
                )
                assert tokens.shape == (len(batch_rows) * 196, 2560)
                batch_features = (
                    tokens.reshape(len(batch_rows), 14, 14, 2560)
                    .permute(0, 3, 1, 2)
                    .float()
                )
                batch_weights = torch.as_tensor(
                    weights[start : start + len(batch_rows)], device=device
                )
                weighted = (batch_features * batch_weights[:, None]).sum((2, 3))
                weighted /= batch_weights.sum((1, 2)).clamp_min(1e-8)[:, None]
                global_values = batch_features.mean((2, 3))
            assert torch.isfinite(batch_features).all()
            features[start : start + len(batch_rows)] = (
                batch_features.cpu().numpy().astype(np.float16)
            )
            region_features[start : start + len(batch_rows)] = weighted.cpu().numpy()
            global_features[start : start + len(batch_rows)] = (
                global_values.cpu().numpy()
            )
            completed += len(batch_rows)
            print(
                f"VISION {completed}/{len(rows)} | elapsed {time.time() - began:.1f}s",
                flush=True,
            )
        features.flush()
        del features
        assert started == completed == len(rows)
        np.save(output / "region_features_1152x2560.npy", region_features, allow_pickle=False)
        np.save(output / "global_features_1152x2560.npy", global_features, allow_pickle=False)
        receipt = dict(
            status="PASS",
            utc=utc(),
            dataset_manifest=sha(manifest_path),
            dataset_rows=len(rows),
            categories=len(categories),
            visual_images_started=started,
            visual_images_completed=completed,
            text_sequences_started=96,
            text_sequences_completed=96,
            optimizer_updates=0,
            detector_forwards=0,
            visual_encoder="frozen Qwen3-VL vision merger, FP16, 448x448",
            text_encoder="frozen Qwen3-Embedding-0.6B, BF16, last valid token pooled",
            visual_features_sha256=sha(output / "visual_1152x2560x14x14.npy"),
            region_features_sha256=sha(output / "region_features_1152x2560.npy"),
            text_prototypes_sha256=sha(output / "text_prototypes_12x1024.npy"),
            official_tensor_digest=official["loaded_vision_tensor_sha256"],
            torch=torch.__version__,
            transformers=__import__("transformers").__version__,
            gpu=torch.cuda.get_device_name(0),
        )
        write(receipt_path, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    except BaseException:
        import traceback

        write(
            output / "failure.json",
            dict(
                started=started,
                completed=completed,
                traceback=traceback.format_exc(),
                automatic_retry=False,
            ),
        )
        raise
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
