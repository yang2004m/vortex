"""Model-specific, single-forward extraction of M0/M1/M2/M3."""

from __future__ import print_function

import hashlib

from runtime_bootstrap import bootstrap_windows_conda_dlls

bootstrap_windows_conda_dlls()

import numpy as np
import torch
import torch.nn.functional as functional


EXPECTED_LAYERS = 8
EXPECTED_HEADS = 8
EXPECTED_TOKENS = 401
PATCH_GRID = 20
OUTPUT_SIZE = 440


def tensor_summary(tensor):
    cpu = tensor.detach().to("cpu").contiguous()
    if cpu.dtype != torch.float32:
        raise ValueError("Expected float32 attention, got {}".format(cpu.dtype))
    array = cpu.numpy()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "min": float(cpu.min().item()),
        "max": float(cpu.max().item()),
        "mean": float(cpu.mean().item()),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest().upper(),
    }


def select_saf_by_predicted_class(saf_all, pred_cls):
    if saf_all.ndim != 4:
        raise ValueError("SAF_all must be [B,C,H,W]")
    if pred_cls.ndim != 1 or pred_cls.shape[0] != saf_all.shape[0]:
        raise ValueError("pred_cls must be [B]")
    gather_index = pred_cls.view(-1, 1, 1, 1).expand(
        -1, 1, saf_all.shape[2], saf_all.shape[3]
    )
    selected = torch.gather(saf_all, dim=1, index=gather_index)
    expected = (saf_all.shape[0], 1, saf_all.shape[2], saf_all.shape[3])
    if tuple(selected.shape) != expected:
        raise RuntimeError("SAF gather produced {}, expected {}".format(selected.shape, expected))
    return selected


class RawSpatialAttentionCapture(object):
    def __init__(self, model):
        self.model = model
        self.handles = []
        self.layer_summaries = {}
        self.class_to_patch = {}

    def _hook(self, layer_index):
        def capture(_module, _inputs, output):
            if layer_index in self.layer_summaries:
                raise RuntimeError("Layer {} was captured more than once".format(layer_index))
            if not isinstance(output, tuple) or len(output) < 2:
                raise RuntimeError("Attention hook output is not the expected tuple")
            raw_attention = output[1]
            expected_shape = (
                raw_attention.shape[0],
                EXPECTED_HEADS,
                EXPECTED_TOKENS,
                EXPECTED_TOKENS,
            )
            if tuple(raw_attention.shape) != expected_shape:
                raise RuntimeError(
                    "Raw attention layer {} has shape {}, expected {}".format(
                        layer_index, tuple(raw_attention.shape), expected_shape
                    )
                )
            cpu = raw_attention.detach().to("cpu").contiguous()
            self.layer_summaries[layer_index] = dict(
                {"layer_index": layer_index, "captured": True}, **tensor_summary(cpu)
            )
            # Mean over heads, retain only class-query to patch-key attention.
            self.class_to_patch[layer_index] = cpu.mean(dim=1)[:, 0, 1:].contiguous()

        return capture

    def __enter__(self):
        if len(self.model.blocks) != EXPECTED_LAYERS:
            raise RuntimeError(
                "Expected {} blocks, got {}".format(EXPECTED_LAYERS, len(self.model.blocks))
            )
        for layer_index, block in enumerate(self.model.blocks):
            self.handles.append(block.attn.register_forward_hook(self._hook(layer_index)))
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def summaries_with_status(self):
        summaries = []
        for layer_index in range(EXPECTED_LAYERS):
            summaries.append(
                self.layer_summaries.get(
                    layer_index,
                    {"layer_index": layer_index, "captured": False},
                )
            )
        return summaries

    def aggregate(self):
        missing = [
            index for index in range(EXPECTED_LAYERS) if index not in self.class_to_patch
        ]
        if missing:
            raise RuntimeError("Missing raw attention layers: {}".format(missing))
        stacked = torch.stack(
            [self.class_to_patch[index] for index in range(EXPECTED_LAYERS)], dim=0
        )
        aggregated = stacked.sum(dim=0)
        batch = aggregated.shape[0]
        if tuple(aggregated.shape) != (batch, PATCH_GRID * PATCH_GRID):
            raise RuntimeError("Unexpected aggregated SA shape: {}".format(aggregated.shape))
        return aggregated.reshape(batch, 1, PATCH_GRID, PATCH_GRID)


def aggregate_psa(psa_layers):
    if len(psa_layers) != EXPECTED_LAYERS:
        raise RuntimeError(
            "Expected {} PSA layers, got {}".format(EXPECTED_LAYERS, len(psa_layers))
        )
    contributions = []
    summaries = []
    for layer_index, layer in enumerate(psa_layers):
        expected_shape = (layer.shape[0], 1, EXPECTED_TOKENS, EXPECTED_TOKENS)
        if tuple(layer.shape) != expected_shape:
            raise RuntimeError(
                "PSA layer {} has shape {}, expected {}".format(
                    layer_index, tuple(layer.shape), expected_shape
                )
            )
        cpu = layer.detach().to("cpu").contiguous()
        summaries.append(
            dict(
                {"layer_index": layer_index, "captured": True},
                **tensor_summary(cpu)
            )
        )
        contributions.append(cpu[:, 0, 0, 1:])
    aggregated = torch.stack(contributions, dim=0).sum(dim=0)
    batch = aggregated.shape[0]
    return aggregated.reshape(batch, 1, PATCH_GRID, PATCH_GRID), summaries


def build_four_maps_20(saf_selected, spatial_attention, psa):
    expected = (saf_selected.shape[0], 1, PATCH_GRID, PATCH_GRID)
    for name, value in (
        ("SAF", saf_selected),
        ("SA", spatial_attention),
        ("PSA", psa),
    ):
        if tuple(value.shape) != expected:
            raise RuntimeError("{} has shape {}, expected {}".format(name, value.shape, expected))
        if not torch.isfinite(value).all():
            raise RuntimeError("{} contains NaN or Inf".format(name))
    return {
        "M0_SAF_only": torch.relu(saf_selected),
        "M1_SA_x_SAF": torch.relu(spatial_attention * saf_selected),
        "M2_PSA_only": torch.relu(psa),
        "M3_PSA_x_SAF": torch.relu(psa * saf_selected),
    }


def resize_maps(maps_20):
    resized = {}
    for name, value in maps_20.items():
        result = functional.interpolate(
            value,
            size=(OUTPUT_SIZE, OUTPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        if not torch.isfinite(result).all():
            raise RuntimeError("{} became NaN or Inf during resize".format(name))
        resized[name] = result
    return resized


def extract_four_maps_single_forward(model, input_tensor):
    if model.training:
        raise RuntimeError("Model must be in eval mode")
    if tuple(input_tensor.shape[1:]) != (1, OUTPUT_SIZE, OUTPUT_SIZE):
        raise RuntimeError("Input must be [B,1,440,440]")

    capture = RawSpatialAttentionCapture(model)
    with torch.no_grad():
        with capture:
            _class_token, patch_tokens, psa_layers = model.forward_features(input_tensor)

        if patch_tokens.ndim != 3 or patch_tokens.shape[1] != PATCH_GRID * PATCH_GRID:
            raise RuntimeError("Expected 400 patch tokens, got {}".format(patch_tokens.shape))
        batch, patch_count, channels = patch_tokens.shape
        if channels != model.embed_dim:
            raise RuntimeError("Patch channel count does not match model.embed_dim")
        patch_grid = (
            patch_tokens.reshape(batch, PATCH_GRID, PATCH_GRID, channels)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        saf_all = model.head(patch_grid)
        if tuple(saf_all.shape) != (batch, model.num_classes, PATCH_GRID, PATCH_GRID):
            raise RuntimeError("Unexpected SAF_all shape: {}".format(saf_all.shape))
        logits = model.avgpool(saf_all).flatten(1)
        pred_cls = logits.argmax(dim=1)
        saf_selected = select_saf_by_predicted_class(saf_all, pred_cls)

    spatial_attention = capture.aggregate()
    psa, psa_summaries = aggregate_psa(psa_layers)
    saf_cpu = saf_selected.detach().to("cpu").contiguous()
    saf_all_cpu = saf_all.detach().to("cpu").contiguous()
    maps_20 = build_four_maps_20(saf_cpu, spatial_attention, psa)
    maps_440 = resize_maps(maps_20)

    return {
        "logits": logits.detach().to("cpu").contiguous(),
        "pred_cls": pred_cls.detach().to("cpu").contiguous(),
        "saf_all": saf_all_cpu,
        "saf_selected": saf_cpu,
        "spatial_attention": spatial_attention,
        "psa": psa,
        "maps_20": maps_20,
        "maps_440": maps_440,
        "raw_spatial_attention_summaries": capture.summaries_with_status(),
        "psa_summaries": psa_summaries,
    }


def tensor_to_numpy_2d(tensor):
    value = tensor.detach().to("cpu").contiguous().numpy()
    if value.shape[0] != 1 or value.shape[1] != 1:
        raise ValueError("Smoke run expects batch size one")
    return np.asarray(value[0, 0], dtype=np.float32)
