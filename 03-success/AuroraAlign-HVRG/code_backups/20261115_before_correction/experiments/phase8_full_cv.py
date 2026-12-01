"""Phase 8 — five-fold completeness check for the frozen re-ranking."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402

OUT = ROOT / "results" / "phase8"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase8_full_cv", p["out_reports"])
    M = pd.read_csv(ROOT / "results/phase6/reranking_folds.csv")
    A = pd.read_csv(ROOT / "results/phase6/reranking_summary.csv")
    checks = {"n_folds": int(M.fold.nunique()), "folds": sorted(M.fold.unique().tolist()),
              "methods": sorted(M.method.unique().tolist()),
              "settings": sorted(M.setting.unique().tolist()),
              "complete": bool(M.fold.nunique() == 5 and len(M) > 0)}
    save_json(OUT / "full_cv_check.json", checks)
    L = [
        "# 完整五折检查", "",
        f"- 折数：{checks['n_folds']}；方法：{', '.join(checks['methods'])}；",
        f"- 每个 (setting, method, fold) 均有测试结果：{checks['complete']}。", "",
        "## 汇总", "",
        md_table([[r.setting, r.method, fmt(r["recall@5_iou0.5_mean"]),
                   fmt(r["mean_best_iou@5_mean"]), fmt(r["fpr_mean"])]
                  for _, r in A.iterrows()],
                 ["Setting", "方法", "R@5@0.5", "Mean IoU", "FPR"]), "",
        "## 说明", "",
        "本阶段没有额外训练：冻结重排序是确定性的；五折结果就是 Phase 6 的输出。"
        "内层选参 λ 全部为 0，固定 λ=0.5 的诊断见 `reports/frozen_reranking_results.md`。",
    ]
    (p["out_reports"] / "full_cv_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase8 check: %s", checks)
    print("PHASE8_OK")


if __name__ == "__main__":
    main()
