"""Encode the frozen Qwen3-VL-Embedding-2B vectors needed by every later phase.

    data/cached_embeddings/region_emb.npz     354 codex target crops
    data/cached_embeddings/text_emb.npy       112 knowledge-base texts
    data/cached_embeddings/probe_emb.npy      6 fixed probes + 12 paraphrases

The encoder is frozen and identical for images and texts (same instruction,
same pixel budget).  Nothing is randomly generated or faked: if CUDA / the
model is unavailable the script fails instead of writing placeholder vectors.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.embeddings import (build_probe_embeddings, build_region_embeddings,  # noqa: E402
                             build_text_embeddings)
from msp_utils.common import ensure_dirs, logger, save_json  # noqa: E402

PARAPHRASES = {
    "Q01": ["A tightly wound spiral confined to a small local area.",
            "A localized spiral form with a clearly wound arm around a center."],
    "Q02": ["A small, compact curl of the auroral emission.",
            "A tight curled bend in the auroral ribbon."],
    "Q03": ["A hook-shaped bend where the auroral band returns on itself.",
            "A returning hook-like fold in the luminous band."],
    "Q04": ["A smooth, gently curved auroral arc.",
            "An even, smoothly bending arc of auroral light."],
    "Q05": ["Two auroral arcs crossing each other.",
            "Intersecting auroral bands that cross at a visible angle."],
    "Q06": ["Bright, diffuse auroral glow without a sharp boundary.",
            "A bright and unstructured diffuse auroral patch."],
}


def main() -> None:
    p = ensure_dirs()
    log = logger("encode_embeddings", p["out_reports"])
    info = {}
    info["regions"] = build_region_embeddings(force=False)
    info["texts"] = build_text_embeddings(force=False)
    probe = build_probe_embeddings(paraphrases=PARAPHRASES, force=False)
    info["probes"] = {"n": int(len(probe)), "n_probe": int((probe["role"] == "probe").sum()),
                      "n_paraphrase": int((probe["role"] == "paraphrase").sum())}
    save_json(p["out_cache"] / "encode_summary.json", info)
    log.info("encode summary: %s", {k: (v if not isinstance(v, dict) else
                                        {kk: vv for kk, vv in v.items() if kk != "encoder"})
                                    for k, v in info.items()})
    print("ENCODE_OK")


if __name__ == "__main__":
    main()
