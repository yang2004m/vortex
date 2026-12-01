"""User-approved overfitting experiment:5475 train images and603 edited validation images."""
from collections import Counter
from pathlib import Path
import json
import random
import numpy as np
from PIL import Image, ImageEnhance
from common import ROOT, sha, read_csv, read_json, write_csv, write_json, now


def main():
    receipt = ROOT / "review/random603_preparation.json"
    if receipt.exists():
        raise RuntimeError("Prepared data already exists; do not silently prepare again")
    rows = sorted(read_csv(ROOT / "data/original_5475_manifest.csv"), key=lambda r: r["source_id"])
    selected = random.Random(26).sample(rows, 603)
    assert len(rows) == 5475 and len({r["source_id"] for r in selected}) == 603
    folder = ROOT / "data/validation_edited"
    folder.mkdir(exist_ok=False)
    train = []
    for r in rows:
        assert sha(r["source_path"]) == r["sha256"]
        train.append({**r, "image_path": r["source_path"], "image_sha256": r["sha256"],
                      "role": "training_full5475"})
    val, previews = [], []
    for rank, r in enumerate(selected, 1):
        target = folder / (r["source_id"] + ".png")
        with Image.open(r["source_path"]) as opened:
            original = opened.convert("RGB")
            edited = ImageEnhance.Brightness(ImageEnhance.Contrast(original).enhance(1.05)).enhance(0.9)
            assert edited.size == original.size
            assert not np.array_equal(np.asarray(edited), np.asarray(original)), r["source_id"]
            edited.save(target, format="PNG")
            if rank <= 6:
                previews.append((r["source_id"], original.copy(), edited.copy()))
        val.append({**r, "random_selection_rank": rank, "image_path": str(target),
                    "image_sha256": sha(target), "role": "overfit_experiment_validation",
                    "transform": "PIL_contrast1.05_then_brightness0.90_RGB_PNG",
                    "parent_retained_in_train": True, "semantic_label_status": "inherited_not_new_expert_confirmation"})
    write_csv(ROOT / "data/train_5475.csv", train)
    write_csv(ROOT / "data/validation_edited603.csv", val)
    # Actual unmodified-vs-edited pairs for technical visual checking, not a semantic verdict.
    from PIL import ImageDraw
    sheet = Image.new("RGB", (660, 6 * 242), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (source_id, before, after) in enumerate(previews):
        for j, picture in enumerate((before, after)):
            picture.thumbnail((320, 215))
            sheet.paste(picture, (j * 330, i * 242 + 22))
        draw.text((4, i * 242 + 3), source_id + " original | contrast1.05 brightness0.90", fill="black")
    sheet.save(ROOT / "review/edited_validation_preview.png")
    inventory = read_json(ROOT / "review/source_inventory.json")
    for source in inventory["source_manifest"]:
        assert sha(source["source"]) == source["sha256"]
        assert sha(ROOT / source["snapshot"]) == source["sha256"]
    selected_frames = {r["original_frame"] for r in selected}
    result = {"status": "PASS_DATA_PREPARATION_NOT_TRAINING", "time": now(),
              "user_choice": "Intentional overfitting experiment; retain5475 training images and call edited603 validation",
              "experiment_goal": "Study fitting and prediction stability under fixed image edits",
              "validation_display_name": "验证集",
              "seed": 26, "selection": "random.Random(26).sample(source_id sorted manifest,603)",
              "train_images": len(train), "validation_edited_images": len(val),
              "validation_original_frame_groups": len(selected_frames),
              "validation_classes": dict(Counter(r["class_label"] for r in val)),
              "parent_images_retained_in_train": 603,
              "additional_same_frame_training_variants": sum(r["original_frame"] in selected_frames for r in rows) - 603,
              "new_independent_observations": 0, "original_images_changed": 0,
              "original_source_files_changed": 0, "new_training_updates": 0,
              "transform": {"contrast": 1.05, "brightness": 0.9, "order": "contrast_then_brightness",
                            "geometry_changed": False, "format": "lossless_PNG"},
              "train_manifest_sha256": sha(ROOT / "data/train_5475.csv"),
              "validation_manifest_sha256": sha(ROOT / "data/validation_edited603.csv"),
              "old_date_grouped_proposal_is_unused": True,
              "independent_validation": False, "paper_original_split_recovered": False}
    write_json(receipt, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
