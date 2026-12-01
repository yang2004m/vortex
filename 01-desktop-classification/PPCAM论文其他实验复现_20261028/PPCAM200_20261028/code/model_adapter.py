"""Preserve historical PPCAM classification; restore PSA x SAF for inspection."""
import sys
import math
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from common import ROOT

sys.path.insert(0, str(ROOT / "source_snapshot"))
from legacy_models.Deit import deit_p2_base_patch16_224


def build_model():
    model = deit_p2_base_patch16_224(pretrained=False, num_classes=2)
    assert len(model.state_dict()) == 152
    assert sum(p.numel() for p in model.parameters()) == 34096642
    return model


def transforms_for_training(training):
    operations = [transforms.Resize((440, 440)), transforms.Grayscale(num_output_channels=1)]
    if training:
        operations += [transforms.RandomHorizontalFlip(p=0.5),
                       transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)]
    operations += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(operations)


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self, rows, training=False):
        self.rows = rows
        self.transform = transforms_for_training(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            x = self.transform(image.convert("RGB"))
        return x, int(row["class_label"]), row["source_id"]


def logits_only(model, x):
    result = model(x)
    return result[0] if isinstance(result, tuple) else result


@torch.no_grad()
def four_maps(model, x, class_index=1):
    """All four maps from one forward; no ground truth selects the CAM channel."""
    assert not model.training and x.shape[1:] == (1, 440, 440)
    spatial = []
    handles = []

    def capture(module, inputs, output):
        raw = output[1]
        assert raw.shape[1:] == (8, 401, 401)
        spatial.append(raw.mean(1)[:, 0, 1:])

    for block in model.blocks:
        handles.append(block.attn.register_forward_hook(capture))
    try:
        _, patches, psa_layers = model.forward_features(x)
    finally:
        for handle in handles:
            handle.remove()
    batch, count, dim = patches.shape
    assert (count, dim) == (400, 512) and len(psa_layers) == len(spatial) == 8
    saf_all = model.head(patches.reshape(batch, 20, 20, dim).permute(0, 3, 1, 2).contiguous())
    logits = model.avgpool(saf_all).flatten(1)
    saf = saf_all[:, class_index:class_index + 1]
    sa = torch.stack(spatial).sum(0).reshape(batch, 1, 20, 20)
    psa = torch.stack([a[:, 0, 0, 1:] for a in psa_layers]).sum(0).reshape(batch, 1, 20, 20)
    maps = {"M0_SAF": saf.relu(), "M1_SA_x_SAF": (sa * saf).relu(),
            "M2_PSA": psa.relu(), "M3_PPCAM": (psa * saf).relu()}
    assert all(torch.isfinite(a).all() for a in [logits, saf, sa, psa, *maps.values()])
    return logits, maps, {"saf": saf, "sa": sa, "psa": psa}


def normalize_resize_and_boxes(map20, width, height, threshold=0.2):
    """Fixed heatmap procedure, without semantic correctness scoring."""
    import cv2
    grid = np.asarray(map20, dtype=np.float32).reshape(20, 20)
    resized = cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)
    low, high = float(resized.min()), float(resized.max())
    normalized = (resized - low) / (high - low) if high > low else np.zeros_like(resized)
    mask = (normalized > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for component in range(1, n):
        left, top, w, h, area = stats[component].tolist()
        boxes.append({"xyxy": [float(left), float(top), float(left + w), float(top + h)],
                      "area_pixels": int(area)})
    return normalized, boxes
