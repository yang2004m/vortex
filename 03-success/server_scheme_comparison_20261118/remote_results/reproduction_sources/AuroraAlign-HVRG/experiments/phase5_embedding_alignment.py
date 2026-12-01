"""Phase 5 — caption–knowledge-base embedding alignment."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402

OUT = P()["out_results"] / "phase5"


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase5_alignment", p["out_reports"])
    data = load_bundle(with_candidates=False)
    science = np.load(p["out_caption_emb"] / "science_emb.npz", allow_pickle=False)
    if list(science["ids"]) != list(data.tman.text_id.astype(str)): raise ValueError("Scientific text order mismatch")
    T = science["emb"]
    pos, neg = data.pos_cols, data.neg_cols
    rows, per_img = [], []
    # global
    g = load_npz(p["out_caption_emb"] / "global_emb.npz")
    eg = g["emb"]; gids = g["ids"].astype(str)
    for i, iid in enumerate(gids):
        sp = float((eg[i] @ T[pos].T).mean()); sn = float((eg[i] @ T[neg].T).mean())
        rows.append({"condition": "G", "id": iid, "pos": sp, "neg": sn, "margin": sp - sn})
    # patch
    for cond in ["L", "C", "H", "H9"]:
        f = p["out_caption_emb"] / f"patch_{cond}_emb.npz"
        if not f.exists():
            continue
        z = load_npz(f)
        e = z["emb"]; keys = z["keys"].astype(str); iids = z["image_id"].astype(str)
        for i in range(len(e)):
            sp = float((e[i] @ T[pos].T).mean()); sn = float((e[i] @ T[neg].T).mean())
            rows.append({"condition": cond, "id": keys[i], "image_id": iids[i],
                         "pos": sp, "neg": sn, "margin": sp - sn})
    R = pd.DataFrame(rows)
    save_csv(OUT / "alignment_rows.csv", R)
    S = (R.groupby("condition")[["pos", "neg", "margin"]].agg(["mean", "std"]).round(4))
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.reset_index()
    save_csv(OUT / "alignment_summary.csv", S)

    # N7: image embedding vs text banks (no caption)
    Z = data.region_z
    n7 = (Z @ T[pos].T).mean(1) - (Z @ T[neg].T).mean(1)
    save_csv(OUT / "n7_image_text_margin.csv",
             pd.DataFrame({"region_id": data.man.region_id, "margin": n7}))

    summary = {"conditions": S.to_dict("records"),
               "n7_margin_mean": round(float(n7.mean()), 4)}
    save_json(OUT / "summary.json", summary)

    L = [
        "# 生成描述与科学文本的语义对齐", "",
        "同一 Embedding-2B、同一指令与像素预算；相似度为与 112 条文本中 36 条正类/53 条负类的平均余弦。", "",
        "## 1. 各条件的对齐", "",
        md_table([[r["condition"], fmt(r["pos_mean"]), fmt(r["neg_mean"]), fmt(r["margin_mean"])]
                  for _, r in S.iterrows()],
                 ["条件", "正类相似度", "负类相似度", "Margin"]), "",
        f"- 不使用生成描述、直接用图像向量对文本的 Margin（N7）= {fmt(summary['n7_margin_mean'])}；",
        "- 描述文本的 Margin 与图像向量的 Margin 不能直接比较大小，"
        "因为它们处在不同的输入模态与长度；只能比较条件之间的相对变化。", "",
        "## 2. 结论（不能过度解释）", "",
        "- 高余弦相似度不等于描述真实，也不等于能改善定位；",
        "- L/C/H 的差异只说明“增加视觉上下文/全局描述”改变了文本表示，"
        "是否有用必须由 Phase 6/7 的排序实验判断。", "",
        "## 3. 产物", "",
        "`results/phase5/alignment_rows.csv`、`alignment_summary.csv`、`n7_image_text_margin.csv`。",
    ]
    (p["out_reports"] / "embedding_alignment_analysis.md").write_text("\n".join(L), encoding="utf-8")
    log.info("alignment: %s", summary)
    print("PHASE5_OK")


if __name__ == "__main__":
    main()
