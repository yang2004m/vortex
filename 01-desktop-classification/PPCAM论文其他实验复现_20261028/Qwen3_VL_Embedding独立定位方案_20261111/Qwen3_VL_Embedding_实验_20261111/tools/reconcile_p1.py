# -*- coding: utf-8 -*-
"""步骤1 核算：把 0.183 / 0.261 / 0.440 / 0.457 统一到同一张定义表。

只用已保存的嵌入与相似度矩阵，不调用模型。

四个候选定义：
  A  12 路原始           ：12 个候选组，全部 104 个区域
  B  11 路原始（全样本）  ：去掉 dark_aurora_curl 候选，样本仍是 104（该类必错）
  C  11 路原始（11 类样本）：去掉候选，同时把该类 8 个区域排除，N=96
  D  12 路 + 组偏移校正   ：偏移在**同一批样本**上估计（in-sample，乐观）
  E  11 路 + 组偏移校正（in-sample，11 类样本）
  F  11 路 + 组偏移校正（留一几何组估计，近似样本外）
  G  12 路 + 组偏移校正（留一几何组估计，近似样本外）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.semantic_eval import macro_f1_report  # noqa: E402

P1 = ROOT / "runs" / "p1_stageA"
MAGNET = "dark_aurora_curl"
VARIANTS = ("normal", "tight", "context")


def load():
    res = json.loads((P1 / "result.json").read_text(encoding="utf-8"))
    npz = np.load(P1 / "embeddings.npz", allow_pickle=False)
    return res, npz


def offsets_insample(sim: np.ndarray) -> np.ndarray:
    return sim - sim.mean(axis=0, keepdims=True)


def offsets_logo(sim: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """留一几何组估计每组偏移，再套回该组样本（近似样本外）。"""
    out = sim.copy()
    uniq = sorted(set(groups))
    for g in uniq:
        est = groups != g
        off = sim[est].mean(axis=0)
        out[groups == g] -= off
    return out


def evaluate(y_true, y_pred, n_labels, labels_present):
    rep = macro_f1_report(y_true, y_pred, n_labels)
    # 只在实际有样本的类上平均（去掉"被移除类"造成的 F1=0 伪影）
    valid = [v["f1"] for c, v in rep.per_class.items() if c in labels_present]
    return {
        "n": len(y_true),
        "n_classes": len(labels_present),
        "accuracy": rep.accuracy,
        "macro_f1": float(np.mean(valid)) if valid else 0.0,
    }


def main() -> int:
    res, npz = load()
    gids: list[str] = res["group_ids"]
    magnet_idx = gids.index(MAGNET)
    keep11 = [i for i in range(len(gids)) if i != magnet_idx]

    table = {}
    for variant in VARIANTS:
        # 必须用 npz 里的 float32 全精度矩阵；JSON 中的 sim_matrix 是 4 位小数舍入版
        sim = np.asarray(npz[f"sim_{variant}"], dtype=float)
        meta = [json.loads(s) for s in npz[f"meta_{variant}"].tolist()]
        yt = np.asarray(res["variants"][variant]["y_true"])
        groups = np.asarray([m["group"] for m in meta])

        rows = {}

        # A 12 路原始
        pred = np.argmax(sim, axis=1)
        rows["A_12way_raw"] = evaluate(yt, pred, len(gids), set(range(len(gids))))

        # B 11 路原始，全样本
        sub = sim[:, keep11]
        pred = np.array([keep11[i] for i in np.argmax(sub, axis=1)])
        rows["B_11way_raw_all"] = evaluate(yt, pred, len(gids), set(range(len(gids))))

        # C 11 路原始，11 类样本
        m11 = yt != magnet_idx
        yt11 = yt[m11]
        pred = np.array([keep11[i] for i in np.argmax(sub[m11], axis=1)])
        # 重映射到 0..11 的压缩索引
        remap = {old: new for new, old in enumerate(keep11)}
        rows["C_11way_raw_11classes"] = evaluate(
            np.array([remap[int(t)] for t in yt11]),
            np.array([remap[int(p)] for p in pred]),
            len(keep11), set(range(len(keep11))),
        )

        # D 12 路 in-sample 偏移
        adj = offsets_insample(sim)
        pred = np.argmax(adj, axis=1)
        rows["D_12way_insample"] = evaluate(yt, pred, len(gids), set(range(len(gids))))

        # E 11 路 in-sample 偏移，11 类样本
        adj11 = offsets_insample(sub)
        pred = np.array([keep11[i] for i in np.argmax(adj11[m11], axis=1)])
        rows["E_11way_insample"] = evaluate(
            np.array([remap[int(t)] for t in yt11]),
            np.array([remap[int(p)] for p in pred]),
            len(keep11), set(range(len(keep11))),
        )

        # F 11 路 留一几何组偏移
        adjf = offsets_logo(sub, groups)
        pred = np.array([keep11[i] for i in np.argmax(adjf[m11], axis=1)])
        rows["F_11way_logo"] = evaluate(
            np.array([remap[int(t)] for t in yt11]),
            np.array([remap[int(p)] for p in pred]),
            len(keep11), set(range(len(keep11))),
        )

        # G 12 路 留一几何组偏移
        adjg = offsets_logo(sim, groups)
        pred = np.argmax(adjg, axis=1)
        rows["G_12way_logo"] = evaluate(yt, pred, len(gids), set(range(len(gids))))

        table[variant] = rows

    # 汇总打印
    keys = list(table["normal"].keys())
    print("%-24s %s" % ("definition", " ".join("%-18s" % v for v in VARIANTS)))
    for k in keys:
        cells = []
        for v in VARIANTS:
            r = table[v][k]
            cells.append("%.3f/%.3f (N=%d)" % (r["accuracy"], r["macro_f1"], r["n"]))
        print("%-24s %s" % (k, " ".join("%-18s" % c for c in cells)))

    (P1 / "reconciliation.json").write_text(
        json.dumps({"definitions": table, "magnet_group": MAGNET,
                    "note": "macro-F1 只在有真实样本的类上平均"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
