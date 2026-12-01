"""Export per-image error recovery for the frozen re-ranking."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv  # noqa: E402

OUT = P()["out_results"] / "phase6"


def main():
    p = ensure_dirs()
    log = logger("error_recovery", p["out_reports"])
    d = pd.read_csv(OUT / "reranking_per_image.csv")
    rows = []
    for setting in ["A", "B"]:
        h0 = d[(d.setting == setting) & (d.method == "H0") & (d.is_positive == 1)]
        for method in ["H2", "H3", "H4", "H7", "H8", "H9"]:
            m = d[(d.setting == setting) & (d.method == method) & (d.is_positive == 1)]
            if len(m) == 0:
                continue
            a = h0.set_index(["fold", "image_id"])["best_iou"]
            b = m.set_index(["fold", "image_id"])["best_iou"]
            both = pd.concat([a.rename("h0"), b.rename("hm")], axis=1).dropna()
            for idx, r in both.iterrows():
                rows.append({"setting": setting, "method": method, "fold": idx[0],
                             "image_id": idx[1], "h0_best_iou": round(float(r.h0), 4),
                             "method_best_iou": round(float(r.hm), 4),
                             "delta": round(float(r.hm - r.h0), 4),
                             "h0_hit": int(r.h0 >= 0.5), "method_hit": int(r.hm >= 0.5),
                             "recovered": int(r.h0 < 0.5 <= r.hm),
                             "degraded": int(r.hm < 0.5 <= r.h0)})
    R = pd.DataFrame(rows)
    save_csv(OUT / "error_recovery_per_image.csv", R)
    rec = R.groupby(["setting", "method"])[["recovered", "degraded"]].sum().reset_index()
    save_csv(OUT / "error_recovery_summary.csv", rec)
    L = [
        "# 重排序错误修复分析", "",
        "逐图比较 H0（D8）与各描述条件的 Best IoU；`recovered` = H0 未命中但方法命中，"
        "`degraded` = H0 命中但方法未命中。", "",
        md_table([[r.setting, r.method, int(r.recovered), int(r.degraded)]
                  for _, r in rec.iterrows()], ["Setting", "方法", "修复", "退化"]), "",
        "## 说明", "",
        "- Setting A 只在已描述的 Top-5 池内重排，负类无描述（FPR 不适用）；",
        "- Setting B 在全部候选上重排，未描述候选保留 D8；",
        "- 由于内层选参 λ=0，H5–H11 的选定结果与 H0 相同；固定 λ=0.5 诊断见 "
        "`reports/frozen_reranking_results.md`。", "",
        "## 产物", "",
        "`results/phase6/error_recovery_per_image.csv`、`error_recovery_summary.csv`。",
    ]
    (p["out_reports"] / "reranking_error_recovery.md").write_text("\n".join(L), encoding="utf-8")
    log.info("recovery rows: %d", len(R))
    print("RECOVERY_OK")


if __name__ == "__main__":
    main()
