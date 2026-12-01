"""Build two independent 120-epoch follow-up projects without touching the originals.

Reuses the frozen manifests and the immutable embedding caches (via directory
junctions, read-only usage). Only one non-principle line changes in train.py:
the epoch count is read from AE_EPOCHS instead of being hardcoded to 40.
Model, losses, optimizer, data order, budget and selection logic are untouched.
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path

W = Path(r"D:/success")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def patch_train(src: Path, dst: Path):
    text = src.read_text(encoding="utf-8")

    # (1) need os for the env override
    old_imp = "import json,random,time,copy"
    new_imp = "import json,random,time,copy,os"
    assert text.count(old_imp) == 1, "import line not unique"

    # (2) declare the budget override right after the thread setting
    anchor = "torch.set_num_threads(2)"
    assert text.count(anchor) == 1, "thread anchor not unique"
    injection = (
        anchor
        + "\n# --- follow-up run budget (local, non-principle change) ---\n"
        + "# Training logic, model, losses, optimizer, batch order and checkpoint\n"
        + "# selection are identical to the original; only the epoch cap is set here.\n"
        + "EPOCHS=int(os.environ.get('AE_EPOCHS','40'))\n"
    )

    # (3) the only behavioural edit: epoch cap
    old_loop = "for epoch in range(1,41):"
    new_loop = "for epoch in range(1,EPOCHS+1):"
    assert text.count(old_loop) == 1, "epoch loop not unique"

    text = text.replace(old_imp, new_imp).replace(anchor, injection).replace(old_loop, new_loop)
    dst.write_text(text, encoding="utf-8")
    return [(old_imp, new_imp), (anchor, "anchor + EPOCHS env"), (old_loop, new_loop)]

def build(orig_name, new_name):
    orig = W / orig_name
    new = W / new_name
    if new.exists():
        raise SystemExit(f"{new} already exists; refusing to overwrite")
    new.mkdir()

    # code: run.py copied verbatim, train.py patched minimally
    run_src, run_dst = orig / "run.py", new / "run.py"
    run_dst.write_bytes(run_src.read_bytes())
    diff = patch_train(orig / "train.py", new / "train.py")

    # frozen manifest, byte-identical
    (new / "data").mkdir()
    (new / "data" / "manifest.json").write_bytes((orig / "data" / "manifest.json").read_bytes())
    manifest = json.loads((new / "data" / "manifest.json").read_text(encoding="utf-8"))
    # lightweight metadata used only for auditing, not by training
    for extra in ["image_manifest.csv", "region_manifest.csv"]:
        p = orig / "data" / extra
        if p.exists():
            (new / "data" / extra).write_bytes(p.read_bytes())

    # Reuse the immutable embeddings WITHOUT touching the original project.
    # Training only reads one npz per image (the encoder's content/ scratch dir is
    # never opened by train.py), so copying just those files is sufficient and
    # keeps this project fully self-contained. Junctions/hardlinks are unavailable
    # on this volume, so a plain copy is the portable choice.
    cache = new / "cache"
    cache.mkdir()
    npz_src = sorted((orig / "cache").glob("*.npz"))
    assert npz_src, "no per-image embeddings found"
    for p in npz_src:
        (cache / p.name).write_bytes(p.read_bytes())
    ids = [x["id"].replace("/", "__") + ".npz" for x in manifest["train"] + manifest["val"] + manifest["test"]]
    missing = [i for i in ids if not (cache / i).exists()]
    assert not missing, f"missing embeddings for {len(missing)} records"

    # provenance receipt
    receipt = {
        "purpose": "120-epoch follow-up; independent sibling of the original run",
        "source_project": str(orig),
        "cache": "per-image npz copied once from the source project (read only); "
                 "encoder content/ scratch dir not needed by training",
        "cache_npz_files": len(npz_src),
        "epochs": 120,
        "updates_per_epoch": -(-sum(len(x["regions"]) for x in manifest["train"]) // 8),
        "planned_updates": 120 * -(-sum(len(x["regions"]) for x in manifest["train"]) // 8),
        "train_images": len(manifest["train"]),
        "train_regions": sum(len(x["regions"]) for x in manifest["train"]),
        "val_test_identical_to_source": True,
        "orig_train_py_sha256": sha(orig / "train.py"),
        "new_train_py_sha256": sha(new / "train.py"),
        "orig_run_py_sha256": sha(orig / "run.py"),
        "new_run_py_sha256": sha(new / "run.py"),
        "orig_manifest_sha256": sha(orig / "data" / "manifest.json"),
        "new_manifest_sha256": sha(new / "data" / "manifest.json"),
        "patch": [{"from": a, "to": b} for a, b in diff],
        "note": "No change to model, losses, optimizer, batch order, NMS, metrics or split.",
    }
    (new / "PROVENANCE.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {new_name}: {receipt['train_images']} imgs / {receipt['train_regions']} regions, "
          f"{receipt['updates_per_epoch']} upd/epoch, planned {receipt['planned_updates']} updates")

if __name__ == "__main__":
    build("AuroraEvidence-100", "AuroraEvidence-L120-100")
    build("AuroraEvidence-300", "AuroraEvidence-L120-300")
