"""Frozen Qwen3-VL-Embedding-2B access and embedding caches.

Only the frozen encoder is used; nothing here trains or modifies it.  Region
embeddings are the codex target crops (exactly the crop the Codex auditor saw,
``views/NVxxxx_target.png``), text embeddings are the 112 knowledge-base texts
plus the fixed Phase-5 probe texts.  Both are produced by one encoder instance
with one instruction, so image and text vectors are guaranteed comparable.

The module also *audits* the reuse of the older caches: for the 150 positive
regions it compares the new codex-crop embedding with the cached
``pos_crop_f1.0`` vector of the same box and reports the mean cosine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from csdm_utils.common import P, l2, load_config, logger, save_json

_REGION_EMB_NAME = "region_emb"
_TEXT_EMB_NAME = "text_emb"
_PROBE_EMB_NAME = "probe_emb"


class FrozenEncoder:
    """Lazy singleton wrapper around the audited official Qwen encoder."""

    _instance: Optional["FrozenEncoder"] = None

    def __init__(self, batch_images: int = 4, batch_texts: int = 8):
        p = P()
        cfg = load_config("paths")["encoder"]
        src = str(p["qwen_src"])
        if src not in sys.path:
            sys.path.insert(0, src)
        from load_qwen_embedding import Qwen3VLEmbeddingEncoder  # type: ignore

        self.cfg = cfg
        self.out_emb = p["out_emb"]
        self.out_emb.mkdir(parents=True, exist_ok=True)
        self.encoder = Qwen3VLEmbeddingEncoder(
            model_name_or_path=str(p["qwen_model"]),
            dtype=cfg["dtype"],
            default_instruction=cfg["instruction"],
            max_length=int(cfg["max_length"]),
            min_pixels=int(cfg["min_pixels"]),
            max_pixels=int(cfg["max_pixels"]),
            attn_implementation="sdpa",
            cache_dir=str(self.out_emb / "qwen_cache"),
            short_name=cfg["name"],
        )
        self.batch_images = batch_images
        self.batch_texts = batch_texts

    @classmethod
    def get(cls) -> "FrozenEncoder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    def encode_images(self, images: Sequence[Image.Image], kind: str = "image") -> np.ndarray:
        return self.encoder.encode_images(list(images), batch_size=self.batch_images,
                                          kind=kind, use_cache=False)

    def encode_texts(self, texts: Sequence[str], kind: str = "text") -> np.ndarray:
        return self.encoder.encode_texts(list(texts), batch_size=self.batch_texts,
                                         kind=kind, use_cache=False)

    def describe(self) -> Dict:
        import torch

        d = {
            "model": str(self.encoder.model_name_or_path),
            "dtype": self.encoder.dtype_name,
            "instruction": self.encoder.default_instruction,
            "embed_dim": 2048,
            "min_pixels": self.encoder.min_pixels,
            "max_pixels": self.encoder.max_pixels,
            "max_length": self.encoder.max_length,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        }
        if torch.cuda.is_available():
            d["gpu"] = torch.cuda.get_device_name(0)
            d["gpu_total_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3)
        return d


# ---------------------------------------------------------------------------
# region embeddings
# ---------------------------------------------------------------------------
def region_emb_paths() -> Dict[str, Path]:
    p = P()
    return {"npz": p["out_emb"] / f"{_REGION_EMB_NAME}.npz",
            "meta": p["out_emb"] / f"{_REGION_EMB_NAME}_meta.json"}


def region_embeddings_ready() -> bool:
    return region_emb_paths()["npz"].exists()


def load_region_embeddings() -> Dict[str, np.ndarray]:
    z = np.load(region_emb_paths()["npz"], allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    emb = z["emb"].astype(np.float32)
    return {i: np.asarray(v, dtype=np.float32) for i, v in zip(ids, emb)}


def build_region_embeddings(force: bool = False) -> Dict[str, object]:
    paths = region_emb_paths()
    if paths["npz"].exists() and not force:
        return json.loads(paths["meta"].read_text(encoding="utf-8"))
    p = P()
    log = logger("encode_region_embeddings", p["out_reports"])
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    imgs, ids = [], []
    for _, r in man.iterrows():
        f = p["codex_dir"] / "views" / f"{r['native_id']}_target.png"
        if not f.exists():
            raise FileNotFoundError(f)
        imgs.append(Image.open(f).convert("RGB"))
        ids.append(str(r["region_id"]))
    enc = FrozenEncoder.get()
    log.info("encoding %d codex target crops", len(imgs))
    emb = enc.encode_images(imgs, kind="csdm_region_crop")
    emb = l2(emb.astype(np.float32))
    np.savez_compressed(paths["npz"], ids=np.array(ids, dtype=object), emb=emb)

    # ---- cross-checks against the previous caches ----
    sanity = _sanity_vs_cached(ids, emb, man)
    reference = _sanity_vs_msp_regions(ids, emb)
    meta = {
        "n_regions": len(ids),
        "embed_dim": int(emb.shape[1]),
        "l2_normalized": True,
        "source": "codex_native_vision_20261113/views/NVxxxx_target.png",
        "encoder": enc.describe(),
        "sanity_vs_old_positive_cache": sanity,
        "sanity_vs_reference_msp": reference,
    }
    save_json(paths["meta"], meta)
    log.info("region embeddings: %s | old %s | msp %s", emb.shape, sanity, reference)
    return meta


def _sanity_vs_msp_regions(ids: List[str], emb: np.ndarray) -> Dict:
    """Cosine against the AuroraAlign-MSP region cache (independent re-encode check)."""
    p = P()
    f = p["msp_project"] / "data" / "cached_embeddings" / "region_emb.npz"
    if not f.exists():
        return {"available": False}
    z = np.load(f, allow_pickle=True)
    ref = {str(i): np.asarray(v, np.float32) for i, v in zip(z["ids"], z["emb"])}
    sims = [float(l2(emb[k]) @ l2(ref[i])) for k, i in enumerate(ids) if i in ref]
    sims = np.asarray(sims)
    return {"available": True, "n": int(len(sims)),
            "mean_cosine": round(float(sims.mean()), 6),
            "min_cosine": round(float(sims.min()), 6),
            "max_cosine": round(float(sims.max()), 6)}


def _sanity_vs_cached(ids: List[str], emb: np.ndarray, man: pd.DataFrame) -> Dict:
    """Cosine between the new codex-crop embeddings and the old cached f=1.0 crops."""
    p = P()
    try:
        base = p["embeddings"] / "target_crops"
        idx = pd.read_csv(base / "pos_crop_f1.0_index.csv")
        arr = np.load(base / "pos_crop_f1.0.npy").astype(np.float32)
    except Exception as exc:  # pragma: no cover
        return {"available": False, "error": str(exc)}
    by_img = {r["image_id"]: arr[k] for k, (_, r) in enumerate(idx.iterrows())}
    pos = man[man["source_region_origin"] == "provided_box"]
    row = {r: i for i, r in enumerate(ids)}
    sims = []
    for _, r in pos.iterrows():
        old = by_img.get(r["image_id"])
        if old is None:
            continue
        sims.append(float(l2(emb[row[r["region_id"]]]) @ l2(old)))
    sims = np.asarray(sims)
    return {"available": True, "n": int(len(sims)),
            "mean_cosine": round(float(sims.mean()), 4),
            "min_cosine": round(float(sims.min()), 4),
            "max_cosine": round(float(sims.max()), 4)}


# ---------------------------------------------------------------------------
# text embeddings
# ---------------------------------------------------------------------------
def text_emb_paths() -> Dict[str, Path]:
    p = P()
    return {"npy": p["out_emb"] / f"{_TEXT_EMB_NAME}.npy",
            "index": p["out_emb"] / f"{_TEXT_EMB_NAME}_index.csv",
            "meta": p["out_emb"] / f"{_TEXT_EMB_NAME}_meta.json",
            "probe_npy": p["out_emb"] / f"{_PROBE_EMB_NAME}.npy",
            "probe_index": p["out_emb"] / f"{_PROBE_EMB_NAME}_index.csv",
            "probe_meta": p["out_emb"] / f"{_PROBE_EMB_NAME}_meta.json"}


def build_text_embeddings(force: bool = False) -> Dict[str, object]:
    paths = text_emb_paths()
    if paths["npy"].exists() and paths["index"].exists() and not force:
        return json.loads(paths["meta"].read_text(encoding="utf-8"))
    p = P()
    log = logger("encode_text_embeddings", p["out_reports"])
    man = pd.read_csv(p["out_manifests"] / "text_manifest.csv")
    texts = man["description"].astype(str).tolist()
    enc = FrozenEncoder.get()
    log.info("encoding %d knowledge-base texts", len(texts))
    emb = l2(enc.encode_texts(texts, kind="csdm_text").astype(np.float32))
    np.save(paths["npy"], emb)
    man[["text_id", "text_bank", "description", "polarity", "morphology_type"]].to_csv(
        paths["index"], index=False, encoding="utf-8-sig")
    reference = _sanity_texts_vs_msp(man["text_id"].astype(str).tolist(), emb)
    meta = {"n_texts": len(texts), "embed_dim": int(emb.shape[1]),
            "l2_normalized": True, "encoder": enc.describe(),
            "sanity_vs_reference_msp": reference}
    save_json(paths["meta"], meta)
    log.info("text embeddings: %s | msp %s", emb.shape, reference)
    return meta


def _sanity_texts_vs_msp(ids: List[str], emb: np.ndarray) -> Dict:
    p = P()
    f = p["msp_project"] / "data" / "cached_embeddings" / "text_emb.npy"
    g = p["msp_project"] / "data" / "cached_embeddings" / "text_emb_index.csv"
    if not f.exists() or not g.exists():
        return {"available": False}
    idx = pd.read_csv(g)
    ref = {str(r["text_id"]): np.load(f)[k] for k, (_, r) in enumerate(idx.iterrows())}
    sims = [float(l2(emb[k]) @ l2(ref[i])) for k, i in enumerate(ids) if i in ref]
    sims = np.asarray(sims)
    return {"available": True, "n": int(len(sims)),
            "mean_cosine": round(float(sims.mean()), 6),
            "min_cosine": round(float(sims.min()), 6),
            "max_cosine": round(float(sims.max()), 6)}


def load_text_embeddings() -> Dict[str, np.ndarray]:
    paths = text_emb_paths()
    idx = pd.read_csv(paths["index"])
    emb = np.load(paths["npy"]).astype(np.float32)
    return {str(r["text_id"]): emb[k] for k, (_, r) in enumerate(idx.iterrows())}


def build_probe_embeddings(probes: Optional[Sequence[str]] = None,
                           paraphrases: Optional[Dict[str, List[str]]] = None,
                           force: bool = False) -> pd.DataFrame:
    """Encode the fixed Phase-5 probe sentences and equivalence paraphrases."""
    paths = text_emb_paths()
    if paths["probe_npy"].exists() and paths["probe_index"].exists() and not force:
        return pd.read_csv(paths["probe_index"])
    p = P()
    log = logger("encode_probe_texts", p["out_reports"])
    if probes is None:
        probes = load_config("evaluation")["text_conditioned"]["probes"]
    rows = [{"probe_id": f"Q{k + 1:02d}", "group": f"Q{k + 1:02d}", "role": "probe",
             "text": t} for k, t in enumerate(probes)]
    if paraphrases:
        for gid, variants in paraphrases.items():
            for j, t in enumerate(variants):
                rows.append({"probe_id": f"{gid}_p{j + 1}", "group": gid,
                             "role": "paraphrase", "text": t})
    enc = FrozenEncoder.get()
    emb = l2(enc.encode_texts([r["text"] for r in rows], kind="csdm_probe").astype(np.float32))
    np.save(paths["probe_npy"], emb)
    df = pd.DataFrame(rows)
    df.to_csv(paths["probe_index"], index=False, encoding="utf-8-sig")
    save_json(paths["probe_meta"], {"n": len(rows), "encoder": enc.describe()})
    log.info("probe embeddings: %s", emb.shape)
    return df


def load_probe_embeddings() -> pd.DataFrame:
    paths = text_emb_paths()
    idx = pd.read_csv(paths["probe_index"])
    emb = np.load(paths["probe_npy"]).astype(np.float32)
    idx["emb"] = [emb[k] for k in range(len(idx))]
    return idx


