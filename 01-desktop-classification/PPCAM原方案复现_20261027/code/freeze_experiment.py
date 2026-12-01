"""Freeze this user-approved run after successful CPU/GPU preparation."""
import ast
from pathlib import Path
from PIL import Image
import torch
from common import ROOT, now, sha, read_json, read_csv, write_csv, write_json


def main():
    if (ROOT / "review/freeze.json").exists():
        raise RuntimeError("Already frozen; never silently replace a binding")
    assert read_json(ROOT / "review/cpu_check.json")["status"] == "PASS"
    assert read_json(ROOT / "review/gpu_preflight.json")["status"] == "PASS"
    for code in (ROOT / "code").glob("*.py"):
        ast.parse(code.read_text(encoding="utf-8"), filename=code.name)
    train = read_csv(ROOT / "data/train_5475.csv")
    val = read_csv(ROOT / "data/validation_edited603.csv")
    assert len(train) == 5475 and len(val) == 603
    assert len({r["source_id"] for r in val}) == 603
    assert {r["source_id"] for r in val} <= {r["source_id"] for r in train}
    for r in val:
        assert sha(r["image_path"]) == r["image_sha256"]
        with Image.open(r["image_path"]) as image:
            image.verify()
    loc_root = ROOT.parent / "classification/data/Aurora/loc_test"
    loc = [{"source_id": "L%03d" % i, "image_path": str(p), "image_sha256": sha(p),
            "class_label": 1, "role": "historical_localization_manual_review_not_blind"}
           for i, p in enumerate(sorted(loc_root.glob("*.jpg")), 1)]
    assert len(loc) == 39
    write_csv(ROOT / "data/localization_inputs.csv", loc)
    config = {"version": 1, "frozen_at": now(), "method": "PPCAM_p2_440_patch22_embed512_depth8_heads8",
              "objective": "User-requested overfitting experiment on the available aurora corpus",
              "train_images": 5475, "validation_images": 603,
              "validation_display_name": "验证集",
              "validation_origin": "Seed26 random603 from training5475; contrast1.05 then brightness0.90, original parents retained",
              "independent_validation": False, "new_independent_observations": 0,
              "original_paper_split_recovered": False,
              "seed": 26, "epochs": 100, "batch_size": 8, "drop_last": True,
              "batches_per_epoch": 684, "maximum_training_batch_attempts": 68400,
              "optimizer": "AdamW", "learning_rate": 0.0001, "weight_decay": 0.05,
              "scheduler": "CosineAnnealingLR_Tmax100_eta_min0_step_after_validation",
              "class_weight": "5475/(2*train_class_count)", "train_counts": {"0": 2382, "1": 3093},
              "train_transforms": "Resize440_bilinear,Grayscale1,HFlip0.5,ColorJitter(.2,.2,.2,.05),ToTensor,Normalize(.5,.5)",
              "validation_transforms": "Resize440_bilinear,Grayscale1,ToTensor,Normalize(.5,.5)",
              "fresh_initialization": True, "pretrained": False,
              "historical_checkpoint_usage": "CPU compatibility only; never used to initialize formal training",
              "amp": "float16 autocast, dynamic GradScaler default initial scale65536 and growth interval2000",
              "maximum_AMP_skips": 256, "skip_policy": "Record and consume batch once, like original script; no replay",
              "best_selection": "Maximum603-image validation classification accuracy, earlier tie wins",
              "checkpoints": ["initial", "last_each_epoch", "best", "final"],
              "full_checkpoint": "Model,optimizer,scheduler,scaler,Python/NumPy/Torch/CUDA RNG,counters,protocolSHA",
              "eval": {"classification_every_epoch": 603, "unaugmented_training_final": 5475,
                       "historical_localization_final_and_best_each": 39,
                       "PPCAM": "ReLU(PSA*class1_SAF),PSA=sum8layers(mean8heads)[CLS,patch]",
                       "heatmap_threshold": 0.2, "components": "8-connectivity,min_area1",
                       "maps": ["SAF", "SA*SAF", "PSA", "PSA*SAF"],
                       "automatic_localization_F1": False, "localization_correctness": "manual_only"},
              "wall_hours": 24, "minimum_free_GiB": 20, "new_results_budget_GiB": 4,
              "automatic_resume": False,
              "preflight_accounting": {"actual_updates_discarded": 3, "AMP_skips_total": 2,
                                       "first_failed_attempt_updates": 0, "formal_updates_before_launch": 0},
              "software": {"torch": torch.__version__},
              "scientific_scope": "Class-label fitting and image-edit response; this run alone does not establish module superiority or unseen-source generalization"}
    assert {str(k): sum(r["class_label"] == str(k) for r in train) for k in (0, 1)} == config["train_counts"]
    write_json(ROOT / "protocol.json", config)
    files = list((ROOT / "code").glob("*.py")) + list((ROOT / "source_snapshot").rglob("*"))
    files += [ROOT / "data" / name for name in ["original_5475_manifest.csv", "train_5475.csv", "validation_edited603.csv", "localization_inputs.csv"]]
    files += list((ROOT / "data/validation_edited").glob("*.png"))
    files += [ROOT / "protocol.json", ROOT / "使用说明.md", ROOT / "review/source_inventory.json",
              ROOT / "review/random603_preparation.json", ROOT / "review/cpu_check.json", ROOT / "review/gpu_preflight.json"]
    items = [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p), "bytes": p.stat().st_size}
             for p in sorted(set(files)) if p.is_file() and "__pycache__" not in str(p)]
    write_json(ROOT / "review/freeze.json", {"time": now(), "files": items,
               "external_originals_manifest_sha256": sha(ROOT / "data/original_5475_manifest.csv"),
               "protocol_sha256": sha(ROOT / "protocol.json")})
    print("FROZEN files=%d protocol_sha256=%s binding_sha256=%s" %
          (len(items), sha(ROOT / "protocol.json"), sha(ROOT / "review/freeze.json")), flush=True)


if __name__ == "__main__":
    main()
