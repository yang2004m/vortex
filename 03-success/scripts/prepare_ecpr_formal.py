"""Reconstruct checkpoint provenance from original CDG artifacts, without editing them."""
import hashlib
import json
import pathlib
import tarfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
old = ROOT / "AuroraAlign-CDG"
new = ROOT / "AuroraAlign-ECPR"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


f = pd.read_csv(new / "data/splits/fixed_splits.csv")
inner = pd.read_csv(new / "data/splits/inner_folds.csv")
pd.testing.assert_frame_equal(f, pd.read_csv(old / "data/splits/fixed_outer_cv.csv"))
pd.testing.assert_frame_equal(inner, pd.read_csv(old / "data/splits/inner_folds.csv"))
log = old / "reports/phase0b_baselines.log"
evidence = [old / "src/training/baselines.py", old / "experiments/phase0b_baselines.py",
            old / "src/data/bundle.py", log, old / "data/splits/fixed_outer_cv.csv",
            old / "data/splits/inner_folds.csv"]
out = new / "checkpoints/D8"
out.mkdir(parents=True, exist_ok=True)
files = []
for fold in range(5):
    weight = old / f"checkpoints/baseline/E3/fold{fold}_seed0.pt"
    metadata = weight.with_suffix(".json")
    meta = json.loads(metadata.read_text())
    assert meta["method"] == "E3" and meta["fold"] == fold and meta["seed"] == 0
    assert f"E3 f{fold} s0" in log.read_text(encoding="utf-8")
    events = set(inner[(inner.outer_fold == fold) & (inner.inner_role == "train")].date_group.astype(str))
    train = f[(f.outer_fold != fold) & f.date_group.astype(str).isin(events)]
    record = {"checkpoint_sha256": sha(weight), "train_image_ids": sorted(train.image_id),
              "fold": fold, "seed": 0,
              "evidence_type": "reconstructed_from_original_code_split_metadata_and_training_log",
              "not_an_original_training_time_manifest": True,
              "checkpoint_metadata": meta,
              "evidence_sha256": {str(p.relative_to(ROOT)): sha(p) for p in evidence + [metadata]}}
    target = out / f"fold{fold}_seed0.provenance.json"
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    files.append((target, str(target.relative_to(new))))
    print(f"fold{fold}: {len(train)} training images; checkpoint={sha(weight)}")
with tarfile.open(ROOT / "tmp/ecpr_formal_setup.tar", "w") as archive:
    for p, arc in files:
        archive.add(p, arcname=arc)
    archive.add(new / "configs/protocol_v2.yaml", arcname="configs/protocol_v2.yaml")
    for p in evidence:
        archive.add(p, arcname="provenance_evidence/" + str(p.relative_to(old)))
