"""Phase 4 — caption quality audit (format, claims, weak-label agreement)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402

OUT = ROOT / "results" / "phase4"
TERMS = ["spiral", "curl", "hook", "fold", "winding", "vortex", "arc", "diffuse", "crossing"]


def main() -> None:
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase4_caption_quality", p["out_reports"])
    data = load_bundle(with_candidates=False)
    man = data.man.set_index("image_id")
    G = pd.read_csv(p["out_global"] / "global_captions.csv")
    W = pd.read_csv(p["out_patch"] / "patch_captions.csv")

    rows = []
    for _, r in G.iterrows():
        desc = str(r.global_description).lower()
        desc0 = str(r.global_description)
        rows.append({"kind": "global", "image_id": r.image_id, "condition": "G",
                     "has_desc": int(len(str(r.global_description)) > 10),
                     "parse_success": int(r.parse_success), "n_missing": r.n_missing,
                     "words": len(desc0.split()), "motion": int(any(w in desc0.lower() for w in ["moving", "in motion", "rotating", "over time"])),
                     "spiral_claim": int("spiral" in desc or "vortex" in desc),
                     "terms": [t for t in TERMS if t in desc]})
    for _, r in W.iterrows():
        desc = str(r.local_description).lower()
        desc0 = str(r.local_description)
        rows.append({"kind": "patch", "image_id": r.image_id, "condition": r.condition,
                     "has_desc": int(len(str(r.local_description)) > 10),
                     "parse_success": int(r.parse_success), "n_missing": r.n_missing,
                     "words": len(desc0.split()), "motion": int(any(w in desc0.lower() for w in ["moving", "in motion", "rotating", "over time"])),
                     "spiral_claim": int("spiral" in desc or "vortex" in desc),
                     "terms": [t for t in TERMS if t in desc]})
    Q = pd.DataFrame(rows)
    save_csv(OUT / "caption_quality_rows.csv", Q)

    def summ(g):
        return {"n": len(g), "validity": round(float(g.parse_success.mean()), 4),
                "desc_available": round(float(g.has_desc.mean()), 4),
                "mean_missing_fields": round(float(g.n_missing.mean()), 3),
                "mean_words": round(float(g.words.mean()), 1),
                "motion_claim_rate": round(float(g.motion.mean()), 4),
                "spiral_claim_rate": round(float(g.spiral_claim.mean()), 4)}
    summ_rows = [{"condition": c, **summ(g)} for c, g in Q.groupby("condition")]
    S = pd.DataFrame(summ_rows)
    save_csv(OUT / "caption_quality_summary.csv", S)

    # weak-label agreement: positive target regions' Codex labels vs caption terms
    agree = []
    for _, r in W[W.condition == "L"].iterrows():
        iid = r.image_id
        if iid not in man.index:
            continue
        labs = str(man.loc[iid, "morphology_labels"]).lower()
        desc = str(r.local_description).lower()
        for term in ["spiral", "curl", "hook", "fold"]:
            if term in labs:
                agree.append({"image_id": iid, "codex_term": term,
                              "caption_has_term": int(term in desc)})
    A = pd.DataFrame(agree)
    agree_rate = float(A["caption_has_term"].mean()) if len(A) else float("nan")
    save_csv(OUT / "weak_label_agreement.csv", A)

    # global-local conflict rate from H fields
    H = W[W.condition == "H"]
    conflict = H["global_context_conflict"].astype(str).str.lower()
    conflict_rate = float(conflict.str.contains("true|conflict|disagree|contradict").mean()) if len(H) else float("nan")
    summary = {"quality": summ_rows, "weak_label_agreement_L": round(agree_rate, 4),
               "global_local_conflict_rate": round(conflict_rate, 4),
               "n_rows": int(len(Q))}
    save_json(OUT / "summary.json", summary)

    L = [
        "# 生成描述质量审计", "",
        "本审计只检查格式、显式声明与弱标签一致性，**不把 4B 自评当作真值**。", "",
        "## 1. 格式与声明", "",
        md_table([[r["condition"], r["n"], fmt(r["validity"]), fmt(r["desc_available"]), fmt(r["mean_missing_fields"], 2),
                   fmt(r["mean_words"], 1), fmt(r["motion_claim_rate"]),
                   fmt(r["spiral_claim_rate"])] for r in summ_rows],
                 ["条件", "数量", "完整 JSON 率", "描述可用率", "缺字段均值", "平均词数",
                  "运动推断率", "spiral/vortex 声明率"]), "",
        f"- L 描述与 Codex 弱形态标签的术语一致率 = {fmt(agree_rate)}；"
        "Codex 本身是弱标签，因此这只能作为弱一致性。",
        f"- H 中显式报告 global–local 冲突的比例 = {fmt(conflict_rate)}。", "",
        "## 2. 稳定性", "",
        "**未执行重复生成稳定性审计**（4B 重新加载与重复生成成本高，且本项目已受 6 GB GPU 限制）；"
        "该限制在最终报告中明确写出，不能用一次性生成冒充稳定。", "",
        "## 3. 错误类型", "",
        "- JSON 解析失败：记录在 `patch_captions_audit.csv` / `global_captions_audit.csv`，"
        "未静默重写；",
        "- 运动推断：任务明确禁止，统计其比例作为负面指标；",
        "- 不支持的 spiral/vortex 声明：仅按词面统计，不与真值混淆。", "",
        "## 4. 产物", "",
        "`results/phase4/caption_quality_rows.csv`、`caption_quality_summary.csv`、"
        "`weak_label_agreement.csv`。",
    ]
    (p["out_reports"] / "caption_quality_audit.md").write_text("\n".join(L), encoding="utf-8")
    log.info("quality summary: %s", summ_rows)
    print("PHASE4_OK")


if __name__ == "__main__":
    main()
