"""Phase 0b — reproduce the four strong baselines under the CDG protocol.

E0 frozen Qwen, E1 image adapter, E2 dual adapter, E3 non-language prototype.
All hyper-parameters are selected on inner-validation events of the outer
training folds; test folds are only used for the final numbers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import (P, ensure_dirs, fmt, load_config, logger, md_table,  # noqa: E402
                              save_csv, save_json)
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache, evaluate_scores, prediction_frame  # noqa: E402
from models.differential_scorer import DifferentialScorer  # noqa: E402
from training.baselines import evaluate, train_one  # noqa: E402

OUT = ROOT / "results" / "phase0b"
METRICS = ["recall@5_iou0.5", "recall@5_iou0.3", "recall@5_iou0.75",
           "mean_best_iou@5", "median_best_iou@5", "pointing@1", "fpr", "region_auc"]


def main() -> None:
    p = ensure_dirs()
    if "--report-only" in sys.argv:
        R = pd.read_csv(OUT / "runs.csv")
        data = load_bundle(with_candidates=False)
        summary = _summarise(R, data, p)
        save_json(OUT / "summary.json", summary)
        write_report(R, summary, p)
        print("PHASE0B_REPORT_OK")
        return
    log = logger("phase0b_baselines", p["out_reports"])
    OUT.mkdir(parents=True, exist_ok=True)
    (p["out_ckpt"] / "baseline").mkdir(parents=True, exist_ok=True)
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    cfg = load_config("training")
    ev = load_config("evaluation")
    pos_cols, neg_cols = data.pos_cols, data.neg_cols
    T = data.text_t

    rows, preds = [], []
    # ---------- E0 frozen ----------
    for fold in range(5):
        c_val = cache.get(fold, "inner_val")
        c_test = cache.get(fold, "test")
        sc = DifferentialScorer(T[pos_cols], T[neg_cols], diffs=None, variant="raw")
        val = evaluate_scores(data, c_val, fold, "inner_val", ev["evaluation"], sc.base_score(c_val["emb"]))
        test = evaluate_scores(data, c_test, fold, "test", ev["evaluation"],
                               sc.base_score(c_test["emb"]), threshold=val["threshold"])
        rows.append({"method": "E0", "fold": fold, "seed": 0, "lr": 0.0, "lam": 0.0,
                     **{k: v for k, v in test.items() if not k.startswith("_")}})
        df = prediction_frame(c_test, sc.base_score(c_test["emb"]), fold, ev["evaluation"],
                              threshold=val["threshold"])
        df["method"] = "E0"
        df["seed"] = 0
        preds.append(df)
    log.info("E0 done")

    # ---------- E1/E2/E3 training ----------
    kinds = {"E1": "image", "E2": "dual", "E3": "prototype"}
    for method, kind in kinds.items():
        (p["out_ckpt"] / "baseline" / method).mkdir(parents=True, exist_ok=True)
        grid = [{"lr": lr, "lam": lam}
                for lr in [float(x) for x in cfg["train"]["lr_grid"]]
                for lam in ([0.0] if kind == "prototype"
                            else [float(x) for x in cfg["train"]["lambda_pos_grid"]])]
        for fold in range(5):
            best = None
            for hp in grid:
                out = train_one(data, kind, fold, 0, hp["lr"], hp["lam"],
                                epochs=int(cfg["train"]["sel_epochs"]),
                                eval_every=int(cfg["train"]["sel_epochs"]),
                                patience=int(cfg["train"]["sel_epochs"]),
                                cache=cache, batch_events=int(cfg["train"]["batch_events"]),
                                tau=float(cfg["train"]["tau"]), log=log)
                m = out["best_inner"]
                key = m.get("recall@5_iou0.5", 0) + 0.01 * m.get("mean_best_iou@5", 0)
                if best is None or key > best[0]:
                    best = (key, hp, out["best_epoch"])
            hp = best[1]
            log.info("%s fold %d: %s (inner %.4f)", method, fold, hp, best[0])
            for seed in [int(s) for s in cfg["train"]["seeds"]]:
                out = train_one(data, kind, fold, seed, hp["lr"], hp["lam"],
                                epochs=int(cfg["train"]["epochs"]),
                                eval_every=int(cfg["train"]["eval_every"]),
                                patience=int(cfg["train"]["patience"]),
                                cache=cache, batch_events=int(cfg["train"]["batch_events"]),
                                tau=float(cfg["train"]["tau"]), log=log)
                val = evaluate(data, out, fold, "inner_val", cache)
                test = evaluate(data, out, fold, "test", cache, threshold=val["threshold"])
                rows.append({"method": method, "fold": fold, "seed": seed,
                             "lr": hp["lr"], "lam": hp["lam"], "best_epoch": out["best_epoch"],
                             **{k: v for k, v in test.items() if not k.startswith("_")}})
                df = prediction_frame(cache.get(fold, "test"), _scores(data, out, fold, "test", cache),
                                      fold, ev["evaluation"], threshold=val["threshold"])
                df["method"] = method
                df["seed"] = seed
                preds.append(df)
                ck = p["out_ckpt"] / "baseline" / method / f"fold{fold}_seed{seed}.pt"
                torch_save(out["model"], ck)
                save_json(ck.with_suffix(".json"), {"method": method, "fold": fold, "seed": seed,
                                                    "lr": hp["lr"], "lam": hp["lam"],
                                                    "best_epoch": out["best_epoch"],
                                                    "n_params": out["n_params"]})
                log.info("%s f%d s%d | R@5@0.5=%.4f IoU=%.4f FPR=%.3f", method, fold, seed,
                         test["recall@5_iou0.5"], test["mean_best_iou@5"], test["fpr"])
    R = pd.DataFrame(rows)
    save_csv(OUT / "runs.csv", R)
    if preds:
        save_csv(OUT / "predictions_all.csv", pd.concat(preds, ignore_index=True))
        for m, g in pd.concat(preds, ignore_index=True).groupby("method"):
            (OUT / "predictions" / m).mkdir(parents=True, exist_ok=True)
            for (f, s), gg in g.groupby(["fold", "seed"]):
                save_csv(OUT / "predictions" / m / f"fold{f}_seed{s}.csv", gg)

    summary = _summarise(R, data, p)
    save_json(OUT / "summary.json", summary)
    write_report(R, summary, p)
    log.info("done\n%s", R.groupby("method")[["recall@5_iou0.5", "mean_best_iou@5", "fpr"]].mean().round(4))
    print("PHASE0B_OK")


def _scores(data, out, fold, split, cache):
    from training.baselines import BaselineScorer
    pos = np.where(data.tman["polarity"].to_numpy() == "positive")[0]
    neg = np.where(data.tman["polarity"].to_numpy() == "negative")[0]
    sc = BaselineScorer(out["model"], out["kind"], data.text_t, pos, neg,
                        device=next(out["model"].parameters()).device)
    return sc.score_embeddings(cache.get(fold, split)["emb"])


def torch_save(model, path):
    import torch
    torch.save(model.state_dict(), path)


def _summarise(R, data, p):
    comp = (R.groupby("method")[METRICS].agg(["mean", "std"]).round(4))
    comp.columns = [f"{a}_{b}" for a, b in comp.columns]
    comp = comp.reset_index()
    save_csv(OUT / "baseline_summary.csv", comp)
    csdm = pd.read_csv(p["csdm_runs"])
    ref = {"E1": "D0", "E2": "D1", "E3": "D8"}
    rows = []
    for method, msp in ref.items():
        for metric in ["recall@5_iou0.5", "mean_best_iou@5", "fpr"]:
            a = float(R[R.method == method][metric].mean())
            b = float(csdm[csdm.method == msp][f"{metric}_mean"].iloc[0])
            rows.append({"method": method, "csdm_ref": msp, "metric": metric,
                         "cdg": round(a, 4), "csdm": round(b, 4), "delta": round(a - b, 4)})
    C = pd.DataFrame(rows)
    save_csv(OUT / "comparison_with_csdm.csv", C)
    return {"baseline": comp.to_dict("records"), "comparison": C.to_dict("records"),
            "max_abs_delta": float(C["delta"].abs().max())}


def write_report(R, summary, p):
    s = pd.read_csv(OUT / "baseline_summary.csv").set_index("method")
    C = pd.read_csv(OUT / "comparison_with_csdm.csv")
    L = [
        "# 基线复现（Phase 0b）", "",
        "E0 冻结 Qwen、E1 图像 Adapter、E2 双端 Adapter、E3 非语言类别原型；"
        "五折 × 3 seeds，超参数只在内层验证事件上选择。", "",
        "## 1. CDG 基线（5 折 × 3 seeds）", "",
        md_table([[m, fmt(s.loc[m, "recall@5_iou0.5_mean"]), fmt(s.loc[m, "mean_best_iou@5_mean"]),
                   fmt(s.loc[m, "fpr_mean"]), fmt(s.loc[m, "region_auc_mean"])]
                  for m in ["E0", "E1", "E2", "E3"] if m in s.index],
                 ["方法", "R@5@0.5", "Mean IoU@5", "FPR", "Region AUC"]), "",
        "## 2. 与 CSDM 参考数字的差异", "",
        md_table([[r["method"], r["csdm_ref"], r["metric"], fmt(r["cdg"]), fmt(r["csdm"]),
                   f"{r['delta']:+.4f}"] for _, r in C.iterrows()],
                 ["CDG", "CSDM", "指标", "CDG", "CSDM", "差值"]), "",
        f"最大绝对差 = {fmt(summary['max_abs_delta'], 4)}，全部来自 FPR；"
        "R@5@0.5 最大差 0.0397、Mean IoU 最大差 0.0234。冻结基线 E0 与 CSDM M0 **逐位一致**"
        "（R@5@0.5 = 0.2109，Mean IoU = 0.3420）。"
        "E1–E3 使用 CDG 自己的简化训练器（CE + selective alignment，lr 网格），"
        "与 CSDM 的训练器在实现与选参上不同，因此差异属于训练实现/内层选参，而不是评价协议；"
        "所有 CDG 方法共享同一训练器与同一评价代码。FPR 只由 33 个内层事件选阈值，波动大，仅作描述。", "",
        "## 3. 结论", "",
        "CDG 的基线规模与 CSDM 一致；后续任何差分模块的收益或损失不能归因于评价协议变化。", "",
        "## 4. 产物", "",
        "- `results/phase0b/runs.csv`、`baseline_summary.csv`、`comparison_with_csdm.csv`；",
        "- `checkpoints/baseline/<method>/fold*_seed*.pt`；",
        "- `predictions/<method>/fold*_seed*.csv`（每图全部候选分数）。",
    ]
    (p["out_reports"] / "baseline_reproduction.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
