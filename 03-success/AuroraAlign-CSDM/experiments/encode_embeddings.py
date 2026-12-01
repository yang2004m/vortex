"""Re-encode the frozen Qwen vectors used by every CSDM phase.

    data/embeddings/region_emb.npz   354 codex target crops
    data/embeddings/text_emb.npy     112 knowledge-base texts
    data/embeddings/probe_emb.npy    6 fixed probes + paraphrases

One encoder instance, one instruction, one pixel budget.  The script also
cross-checks the new vectors against the AuroraAlign-MSP cache (cosine should be
~1.0); a mismatch means the encoder/pre-processing differs and the vectors must
not be mixed.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.embeddings import (build_probe_embeddings, build_region_embeddings,  # noqa: E402
                             build_text_embeddings)
from csdm_utils.common import ensure_dirs, logger, save_json  # noqa: E402

PARAPHRASES = {
    "Q01": ["A tightly wound spiral confined to a small local area.",
            "A localized spiral form with a clearly wound arm around a center."],
    "Q02": ["A small, compact curl of the auroral emission.",
            "A tight curled bend in the auroral ribbon."],
    "Q03": ["A hook-shaped bend where the auroral band returns on itself.",
            "A returning hook-like fold in the luminous band."],
    "Q04": ["A folded segment of the auroral band that loops back on itself.",
            "A fold-shaped returning loop in the auroral ribbon."],
    "Q05": ["A smooth, gently curved auroral arc.",
            "An even, smoothly bending arc of auroral light."],
    "Q06": ["Bright, diffuse auroral glow without a sharp boundary.",
            "A bright and unstructured diffuse auroral patch."],
}


def main() -> None:
    p = ensure_dirs()
    log = logger("encode_embeddings", p["out_reports"])
    info = {"regions": build_region_embeddings(force=False),
            "texts": build_text_embeddings(force=False)}
    probe = build_probe_embeddings(paraphrases=PARAPHRASES, force=False)
    info["probes"] = {"n": int(len(probe)),
                      "n_probe": int((probe["role"] == "probe").sum()),
                      "n_paraphrase": int((probe["role"] == "paraphrase").sum())}
    save_json(p["out_emb"] / "encode_summary.json", info)
    log.info("region vs reference: %s", info["regions"].get("sanity_vs_reference_msp"))
    log.info("text vs reference: %s", info["texts"].get("sanity_vs_reference_msp"))
    print("ENCODE_OK")


if __name__ == "__main__":
    main()
