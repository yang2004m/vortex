import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

out = Path(__file__).resolve().parent
base = out.parent.parent
root = base.parent

def record(p):
    b = p.read_bytes()
    return {"path": str(p), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}

refs = [
    {"title": "Show and Tell: Visually Explainable Deep Neural Nets via Spatially-Aware Concept Bottleneck Models", "venue": "CVPR2025", "url": "https://openaccess.thecvf.com/content/CVPR2025/html/Benou_Show_and_Tell_Visually_Explainable_Deep_Neural_Nets_via_Spatially-Aware_CVPR_2025_paper.html", "scope": "Publisher record and primary PDF extracted introduction retrieved this turn."},
    {"title": "Learning from Synthetic Data via Provenance-Based Input Gradient Guidance", "url": "https://arxiv.org/html/2604.02946", "scope": "Author HTML abstract and method including provenance extraction and input gradient guidance; no code replication."},
    {"title": "Towards Robust Classification Model by Counterfactual and Invariant Data Generation", "venue": "CVPR2021", "url": "https://openaccess.thecvf.com/content/CVPR2021/papers/Chang_Towards_Robust_Classification_Model_by_Counterfactual_and_Invariant_Data_Generation_CVPR_2021_paper.pdf", "scope": "Primary PDF indexed abstract and introduction retrieved this turn."},
    {"title": "Relational Concept Bottleneck Models", "venue": "NeurIPS2024", "url": "https://proceedings.neurips.cc/paper_files/paper/2024/hash/8deff86036ee6a73cda883dc7d2d6b07-Abstract-Conference.html", "scope": "Official proceedings abstract retrieved this turn."},
    {"title": "Evaluating Weakly Supervised Object Localization Methods Right", "venue": "CVPR2020", "url": "https://openaccess.thecvf.com/content_CVPR_2020/papers/Choe_Evaluating_Weakly_Supervised_Object_Localization_Methods_Right_CVPR_2020_paper.pdf", "scope": "Primary PDF indexed extraction about ill-posedness; direct open returned403; no full-paper inspection claimed."}
]
sources = {
    "date_asia_shanghai": "2026-10-21",
    "status": "TARGETED_PRIMARY_LITERATURE_COMPARISON_NOT_NOVELTY_CERTIFICATION",
    "papers": refs,
    "previous_assessment": record(base / "review" / "research_directions_20261020" / "sources.json"),
    "local_numeric_evidence": [
        record(root / "完整形态配对学习_20261020" / "review" / "version_miss_digest_20261020" / "version_summary.csv"),
        record(base / "review" / "screen_interpretation.json")
    ]
}
expected = "e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c"
assert record(base / "results" / "binding.json")["sha256"] == expected
proposal = out / "论文选题建议.md"
assert "结构编辑" in proposal.read_text(encoding="utf-8")
sp = out / "sources.json"
assert not sp.exists(), "Refuse to overwrite sources"
sp.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
receipt = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "date_asia_shanghai": "2026-10-21",
    "status": "FOCUSED_RESEARCH_PROPOSAL_RECORDED_NOT_IMPLEMENTED",
    "files": [record(proposal), record(sp), record(Path(__file__))],
    "original_training_binding_sha256": expected,
    "optimizer_updates": 0,
    "model_forwards": 0,
    "new_training_launched": False,
    "labels_or_prior_results_edited": False,
    "novelty_established": False,
    "efficacy_established": False
}
rp = out / "receipt.json"
assert not rp.exists(), "Refuse to overwrite receipt"
rp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"status": receipt["status"], "proposal_chars": len(proposal.read_text(encoding="utf-8")), "primary_sources_rechecked": len(refs), "training_binding_unchanged": True, "new_training": False}))

