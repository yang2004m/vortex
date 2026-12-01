"""Audit migrated image hashes and deployed model files."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import P, fmt, md_table  # noqa: E402


def sha(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    p = P()
    m = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    rows = []
    for _, r in m.iterrows():
        f = Path(r.original_image)
        h = sha(f) if f.exists() else ""
        rows.append({"image_id": r.image_id, "exists": int(f.exists()),
                     "sha_manifest": r.image_sha256, "sha_migrated": h,
                     "match": int(h == r.image_sha256)})
    A = pd.DataFrame(rows)
    A.to_csv(ROOT / "results/phase0/hash_audit.csv", index=False, encoding="utf-8-sig")
    models = []
    for name, path in [("Qwen3-VL-4B-Instruct", p["qwen_teacher"]),
                       ("Qwen3-VL-Embedding-2B", p["qwen_embedding"])]:
        files = list(Path(path).glob("*.safetensors"))
        models.append({"model": name, "path": str(path), "safetensors": len(files),
                       "size_gb": round(sum(f.stat().st_size for f in files) / 1e9, 2)})
    L = [
        "# 数据迁移与模型审计", "",
        md_table([["图像存在", int(A.exists.sum())], ["sha256 一致", int(A.match.sum())],
                  ["sha256 不一致", int((1 - A.match).sum())]], ["项目", "数量"]), "",
        md_table([[r["model"], r["safetensors"], r["size_gb"], r["path"]] for r in models],
                 ["模型", "权重文件数", "GB", "路径"]), "",
        "## 说明", "",
        "- 图像按 basename 映射到服务器路径，sha256 与源清单逐张比对；",
        "- 五折划分直接从审计清单复制，未重新随机划分；",
        "- 两个 Qwen 模型均从 ModelScope 下载到服务器，权重只读；",
        "- Embedding-2B 只使用既有缓存，没有用不同 instruction 重新编码。",
    ]
    (p["out_reports"] / "model_environment_audit.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "data_migration_audit.md").write_text("\n".join(L), encoding="utf-8")
    print("HASH_OK", int(A.match.sum()), len(A))


if __name__ == "__main__":
    main()
