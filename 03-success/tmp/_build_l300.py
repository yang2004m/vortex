"""Build independent 300-epoch projects (siblings of the originals).

Two additive, non-principle knobs are introduced in the copied train.py:
  AE_EPOCHS    epoch cap            (default 40, i.e. original behaviour)
  AE_VARIANTS  comma list to run    (default: all)
Model, losses, optimizer, batch order, NMS, metrics and splits are untouched.
"""
import hashlib, json
from pathlib import Path

W = Path(r"D:/success")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_train(src: Path, dst: Path):
    t = src.read_text(encoding="utf-8")

    old_imp = "import json,random,time,copy"
    assert t.count(old_imp) == 1
    new_imp = "import json,random,time,copy,os"

    anchor = "torch.set_num_threads(2)"
    assert t.count(anchor) == 1
    injection = (
        anchor
        + "\n# --- local run knobs (added for the long-budget follow-up) ---\n"
        + "# Neither touches the model, the losses, the optimizer, the batch order,\n"
        + "# the NMS budget, the metrics or the split; both only select what to run.\n"
        + "EPOCHS=int(os.environ.get('AE_EPOCHS','40'))\n"
        + "ONLY=os.environ.get('AE_VARIANTS','').strip()\n"
    )

    old_loop = "for epoch in range(1,41):"
    assert t.count(old_loop) == 1
    new_loop = "for epoch in range(1,EPOCHS+1):"

    # filter the variant list right after it is defined
    marker = "    variants=["
    i = t.index(marker)
    j = t.index("]", i) + 1
    old_var = t[i:j]
    new_var = (
        old_var
        + "\n    if ONLY:variants=[v for v in variants if v in ONLY.split(',')]"
    )
    assert t.count(old_var) == 1

    t = (t.replace(old_imp, new_imp).replace(anchor, injection)
          .replace(old_loop, new_loop).replace(old_var, new_var))
    dst.write_text(t, encoding="utf-8")
    return [(old_imp, new_imp), (anchor, "anchor + EPOCHS/ONLY knobs"),
            (old_loop, new_loop), (old_var.splitlines()[-1].strip(), "… + ONLY filter")]


def build(orig_name, new_name, epochs):
    orig, new = W / orig_name, W / new_name
    if new.exists():
        raise SystemExit(f"{new} exists; refusing to overwrite")
    new.mkdir()

    (new / "run.py").write_bytes((orig / "run.py").read_bytes())
    diff = patch_train(orig / "train.py", new / "train.py")
    (new / "data").mkdir()
    (new / "data" / "manifest.json").write_bytes((orig / "data" / "manifest.json").read_bytes())
    manifest = json.loads((new / "data" / "manifest.json").read_text(encoding="utf-8"))
    for extra in ["image_manifest.csv", "region_manifest.csv"]:
        p = orig / "data" / extra
        if p.exists():
            (new / "data" / extra).write_bytes(p.read_bytes())

    # training only reads one npz per image; copy those and stay self-contained
    (new / "cache").mkdir()
    npz = sorted((orig / "cache").glob("*.npz"))
    for p in npz:
        (new / "cache" / p.name).write_bytes(p.read_bytes())
    ids = [x["id"].replace("/", "__") + ".npz" for x in manifest["train"] + manifest["val"] + manifest["test"]]
    assert all((new / "cache" / i).exists() for i in ids), "missing embeddings"

    per_epoch = -(-sum(len(x["regions"]) for x in manifest["train"]) // 8)
    receipt = {
        "purpose": f"{epochs}-epoch run; independent sibling, originals untouched",
        "source_project": str(orig),
        "cache": "per-image npz copied once (read only from source)",
        "cache_npz_files": len(npz),
        "epochs": epochs,
        "updates_per_epoch": per_epoch,
        "planned_updates": epochs * per_epoch,
        "val_evals_planned": 1 + epochs // 5,
        "train_images": len(manifest["train"]),
        "train_regions": sum(len(x["regions"]) for x in manifest["train"]),
        "orig_train_py_sha256": sha(orig / "train.py"),
        "new_train_py_sha256": sha(new / "train.py"),
        "run_py_identical": sha(orig / "run.py") == sha(new / "run.py"),
        "manifest_identical": sha(orig / "data/manifest.json") == sha(new / "data" / "manifest.json"),
        "patch": [{"from": a, "to": b} for a, b in diff],
        "note": "No change to model, losses, optimizer, batch order, NMS, metrics or split.",
    }
    (new / "PROVENANCE.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {new_name}: {receipt['train_images']} imgs / {receipt['train_regions']} regions, "
          f"{per_epoch} upd/ep, {epochs} ep -> {receipt['planned_updates']} updates, "
          f"{receipt['val_evals_planned']} val evals")


if __name__ == "__main__":
    build("AuroraEvidence-100", "AuroraEvidence-L300-100", 300)
    build("AuroraEvidence-300", "AuroraEvidence-L300-300", 300)
