"""Versioned prepare -> paired probe -> analysis -> gated held-out evaluation."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from ecpr_utils.common import P, ROOT
from data.bundle import load_bundle
from data.candidates import topk_boxes
from evaluation.metrics import iou, cluster_bootstrap, select_threshold_f1
from ecpr_v2.core import (Cache, aggregate, build_graph, digest, file_hash,
                          model_identity, normalized_wins, preference,
                          parse_generation, rank_scores, split_images)

MODES = ("visual", "generic", "knowledge", "random_text")
TEMPLATE = '''The first crop is A; the second crop is B, from the same auroral image.
Compare visible local hook, curl, fold, or arc return evidence. A complete spiral is not required.
Do not infer motion, event labels, brightness preference, or image-position preference.
Additional comparison criteria (not facts about either crop):
{criteria}
Choose A or B only for a supported difference; tie for equal evidence; uncertain for insufficient evidence.
Return one JSON object with string fields winner, evidence_type, evidence, visibility.
winner must be A, B, tie, or uncertain. Keep evidence below 20 words. No other text.
The visibility field is mandatory even for tie or uncertain.
Required JSON structure; replace every placeholder:
{{"winner":"<A or B or tie or uncertain>","evidence_type":"<short type>","evidence":"<visible difference>","visibility":"<clear or limited or poor>"}}'''


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prepare(args, cfg, out):
    data = load_bundle(with_candidates=True)
    if data.man.image_id.duplicated().any() or data.man.image_sha256.duplicated().any():
        raise ValueError("Duplicate source images must be resolved before preparing experiments")
    a = data.man.set_index("image_id")[["outer_fold", "date_group"]].sort_index().astype(str)
    b = data.folds_df.set_index("image_id")[["outer_fold", "date_group"]].sort_index().astype(str)
    if not a.equals(b):
        raise ValueError("Data manifest and fixed split assignments disagree")
    splits = split_images(data.folds_df, data.inner, args.fold)
    if args.split == "test":
        gate_path = out.parent / "val" / "analysis.json"
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        dev_manifest = json.loads((gate_path.parent / "manifest.json").read_text())
        if dev_manifest["config"] != cfg or gate["manifest_id"] != dev_manifest["id"]:
            raise RuntimeError("Validation protocol changed or gate belongs to a different run")
        if not gate["gates"]["teacher"] or not gate["gates"]["graph"]:
            raise RuntimeError("Development teacher/graph gates failed; test inference forbidden")
    ids = splits[args.split]
    if args.limit:
        rng = np.random.default_rng(cfg["seed"])
        shuffled = list(rng.permutation(ids))
        # Development smoke should exercise both annotated and negative paths.
        # Labels affect only smoke sampling, never proposal selection or prompts.
        chosen = []
        if args.split == "val" and args.limit >= 2:
            for positive in (True, False):
                chosen += next(([i] for i in shuffled if (i in data.gt) == positive), [])
        chosen += [i for i in shuffled if i not in chosen]
        ids = sorted(chosen[:args.limit])
    from models.d8 import D8Scorer
    scorer = D8Scorer(args.fold)
    ckpt = P()["d8_checkpoints"] / f"fold{args.fold}_seed0.pt"
    if args.split == "test" and dev_manifest["checkpoint_sha256"] != file_hash(ckpt):
        raise ValueError("D8 checkpoint changed after validation")
    # A training manifest is required for confirmatory use; missing provenance
    # leaves the run explicitly exploratory rather than silently asserting safety.
    provenance_path = ckpt.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    verified = False
    if provenance:
        if provenance.get("checkpoint_sha256") != file_hash(ckpt):
            raise ValueError("Checkpoint provenance hash mismatch")
        trained = set(provenance["train_image_ids"])
        if not trained or not trained <= set(splits["train"]):
            raise ValueError("Checkpoint trained on validation/test/unknown images")
        verified = True
    manifest = {"config": cfg, "fold": args.fold, "split": args.split,
                "images": ids, "smoke": bool(args.limit),
                "checkpoint_sha256": file_hash(ckpt), "provenance_verified": verified,
                "image_hashes": {iid: file_hash(data.man.set_index("image_id").loc[iid, "original_image"]) for iid in ids},
                "source_manifests": {str(p.name): file_hash(p) for p in
                                     sorted(P()["out_manifests"].glob("*.csv"))},
                "splits": splits, "protocol_source": file_hash(Path(__file__)),
                "core_source": file_hash(Path(__file__).with_name("core.py"))}
    candidate_rows, edge_rows = [], []
    for iid in ids:
        rows = data.candidates.rows(iid)
        s = scorer.score(data.candidates.emb[rows])
        idx = np.argsort(-s, kind="stable")[:cfg["top_n"]]
        if len(idx) != cfg["top_n"]:
            raise ValueError(f"Insufficient candidates: {iid}")
        g = data.candidates.idx.iloc[rows[idx]]
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        for k, (_, row) in enumerate(g.iterrows()):
            candidate_rows.append({"image_id": iid, "node": k, "patch_id": str(row.patch_id),
                                   "box": boxes[k].tolist(), "d8_score": float(s[idx[k]])})
        edges = build_graph(boxes, s[idx], cfg["strategy"], cfg["edge_budget"],
                            cfg["seed"] + int(digest(iid)[:8], 16))
        edge_rows.extend({"image_id": iid, "edge": k, "i": i, "j": j}
                         for k, (i, j) in enumerate(edges))
    manifest["candidates_hash"] = digest(candidate_rows)
    manifest["edges_hash"] = digest(edge_rows)
    manifest["id"] = digest(manifest)
    if (out / "manifest.json").exists():
        if json.loads((out / "manifest.json").read_text())["id"] != manifest["id"]:
            raise ValueError("Run already exists with different inputs; choose a new --run-id")
    write(out / "manifest.json", manifest)
    write(out / "candidates.json", candidate_rows)
    write(out / "edges.json", edge_rows)
    print(f"PREPARED {len(ids)} images; provenance_verified={verified}; smoke={bool(args.limit)}")


def jobs(out, data, cfg, model_id):
    candidates = json.loads((out / "candidates.json").read_text())
    edges = json.loads((out / "edges.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    lookup = {(r["image_id"], r["node"]): r for r in candidates}
    texts = data.tman.set_index("text_id")
    # Metadata indexes original texts; comparison templates stay identical.
    positive = data.tman[data.tman.polarity == "positive"].text_id.astype(str).tolist()
    all_ids = data.tman.text_id.astype(str).tolist()
    man = data.man.set_index("image_id")
    image_hashes = {}
    for e in edges:
        iid = e["image_id"]
        if iid not in image_hashes:
            image_hashes[iid] = file_hash(man.loc[iid, "original_image"])
        rng = np.random.default_rng(int(digest(iid)[:8], 16))
        correct = list(rng.choice(positive, min(3, len(positive)), replace=False))
        random = list(rng.choice(all_ids, min(3, len(all_ids)), replace=False))
        for mode in MODES:
            tids = correct if mode == "knowledge" else random if mode == "random_text" else []
            content = "\n".join(f"[{t}] {texts.loc[t, 'description']}" for t in tids)
            if mode == "generic":
                content = "Compare local curvature, arc continuity, localized return and crossing versus winding."
            prompt = TEMPLATE.format(criteria=content or "None.")
            for order in ("AB", "BA"):
                a, b = [lookup[(iid, e[k])] for k in (("i", "j") if order == "AB" else ("j", "i"))]
                yield {**e, "order": order, "mode": mode, "prompt": prompt,
                       "text_ids": tids, "box_a": a["box"], "box_b": b["box"],
                       "pid_a": a["patch_id"], "pid_b": b["patch_id"],
                       "image_sha256": image_hashes[iid], "model_identity": model_id,
                       "generation": {"max_new_tokens": cfg["max_new_tokens"], "do_sample": False,
                                      "batch_size": cfg["batch_size"],
                                      "transformers": importlib.metadata.version("transformers"),
                                      "torch": importlib.metadata.version("torch")},
                       "run_manifest": manifest["id"]}


def probe(args, cfg, out):
    data = load_bundle(False)
    man = data.man.set_index("image_id")
    model_id = model_identity(P()["qwen_teacher"])
    cache = Cache(out / "teacher.jsonl")
    requests = list(jobs(out, data, cfg, model_id))
    pending = [j for j in requests if cache.get(j) is None]
    write(out / "requested_keys.json", [digest(j) for j in requests])
    print(f"REQUESTED {len(requests)}; PENDING {len(pending)}", flush=True)
    if not pending:
        return  # GPU model is not loaded on a complete cache hit.
    from models.qwen4b_teacher import Qwen4BTeacher
    teacher = Qwen4BTeacher.get()
    for start in range(0, len(pending), cfg["batch_size"]):
        batch = pending[start:start + cfg["batch_size"]]
        items = []
        for j in batch:
            with Image.open(man.loc[j["image_id"], "original_image"]) as image:
                image = image.convert("RGB")
                items.append((image.crop(tuple(map(int, j["box_a"]))),
                              image.crop(tuple(map(int, j["box_b"]))), j["prompt"]))
        for j, result in zip(batch, teacher.compare_batch(items, cfg["max_new_tokens"])):
            parsed, ok, error = parse_generation(result)
            cache.add(j, {**result, "parsed": parsed, "parse_success": ok,
                          "parse_error": error, "truncated": result.get("truncated", True)})
        print(f"PROBE {min(start + len(batch), len(pending))}/{len(pending)}", flush=True)


def analyze(args, cfg, out):
    data = load_bundle(False)
    manifest = json.loads((out / "manifest.json").read_text())
    cfg = manifest["config"]
    candidates = pd.DataFrame(json.loads((out / "candidates.json").read_text()))
    expected = json.loads((out / "requested_keys.json").read_text())
    cache = Cache(out / "teacher.jsonl")
    if any(k not in cache.rows for k in expected):
        raise ValueError("Missing teacher requests: rerun probe to resume")
    rows = [cache.rows[k] for k in expected]
    parse_rate = sum(preference(r) is not None for r in rows) / max(len(rows), 1)
    images = data.man.set_index("image_id")
    dates = dict(zip(data.folds_df.image_id, data.folds_df.date_group.astype(str)))
    paired, reliability, predictions = [], [], []
    lookup = {(r["image_id"], r["node"]): r for r in candidates.to_dict("records")}
    grouped = {}
    for r in rows:
        grouped.setdefault((r["image_id"], r["mode"], r["edge"]), {})[r["order"]] = r
    for (iid, mode, edge), orders in grouped.items():
        ab, ba = orders["AB"], orders["BA"]
        y, weight = aggregate(ab, ba)
        a, b = lookup[(iid, ab["i"])], lookup[(iid, ab["j"])]
        gt = data.gt.get(iid)
        delta = (max(iou(a["box"], g) for g in gt) - max(iou(b["box"], g) for g in gt)) if gt else 0.
        target = 1. if delta > cfg["delta_iou"] else 0. if delta < -cfg["delta_iou"] else .5
        d8 = float(a["d8_score"] > b["d8_score"])
        reliability.append({"image_id": iid, "mode": mode, "edge": edge,
                            "consistent": preference(ab) == preference(ba),
                            "decisive": weight > 0 and y != .5, "target_decisive": target != .5,
                            "y": y, "target": target, "d8": d8,
                            "i": ab["i"], "j": ab["j"], "weight": weight})
    R = pd.DataFrame(reliability)
    for (iid, mode), g in R.groupby(["image_id", "mode"]):
        pool = candidates[candidates.image_id == iid].sort_values("node")
        boxes = np.asarray(pool.box.tolist())
        raw = pool.d8_score.to_numpy()
        z = (raw - raw.mean()) / max(raw.std(), 1e-9)
        edges = list(zip(g.i, g.j))
        variants = {"D8": z, "win_rate": normalized_wins(len(pool), edges, g.y, g.weight),
                    "BT_pure": rank_scores(len(pool), edges, g.y, g.weight, np.zeros(len(pool)), 0.)}
        for mu in cfg["bt_mu_grid"]:
            variants[f"BT_prior_{mu}"] = rank_scores(len(pool), edges, g.y, g.weight, z, mu)
        for method, scores in variants.items():
            keep = np.argsort(-scores, kind="stable")[:5]
            selected, sc = topk_boxes(boxes, scores, 5, cfg["nms_iou"])
            gt = data.gt.get(iid)
            best = max((iou(b, t) for b in selected for t in gt), default=0.) if gt else None
            predictions.append({"image_id": iid, "mode": mode, "method": method,
                                "positive": bool(gt), "best_iou_nms5": best,
                                "hit_nms1": int(any(iou(selected[0], t) >= .5 for t in gt)) if gt and selected else (0 if gt else None),
                                "hit_nms5": int(best >= .5) if gt else None,
                                "hit_raw5": int(any(iou(boxes[k], t) >= .5 for k in keep for t in gt)) if gt else None,
                                "image_score": float(max(scores)), "boxes": [list(b) for b in selected],
                                "scores": list(map(float, sc))})
    E = pd.DataFrame(predictions)
    summaries = []
    for (mode, method), g in E.groupby(["mode", "method"]):
        pos = g[g.positive].set_index("image_id")
        base = E[(E["mode"] == mode) & (E.method == "D8") & E.positive].set_index("image_id")
        diff = pos.hit_nms5 - base.hit_nms5
        ci = cluster_bootstrap(diff.to_numpy(float), np.array([dates[i] for i in diff.index]),
                               cfg["bootstrap_samples"], cfg["seed"]) if len(diff) else None
        summaries.append({"mode": mode, "method": method, "n_positive": len(pos),
                          "recall_nms5": float(pos.hit_nms5.mean()) if len(pos) else None,
                          "recall_nms1": float(pos.hit_nms1.mean()) if len(pos) else None,
                          "mean_best_iou_nms5": float(pos.best_iou_nms5.mean()) if len(pos) else None,
                          "paired_hit_delta": ci})
    # Gates use a predeclared generic visual mode, not the best prompt on validation.
    G = R[(R["mode"] == "generic") & R.target_decisive]
    D = G[G.decisive]
    accuracy = float((D.y == D.target).mean()) if len(D) else 0.
    baseline = float((D.d8 == D.target).mean()) if len(D) else 0.
    consistency = float(R[R["mode"] == "generic"].consistent.mean())
    coverage = len(D) / max(len(G), 1)
    teacher_gate = (accuracy > baseline + cfg["min_pair_gain"] and
                    parse_rate >= cfg["min_parse_rate"] and
                    consistency >= cfg["min_order_consistency"] and
                    coverage >= cfg["min_decisive_coverage"])
    # Pick regularization only on validation; held-out test must use the locked method.
    if args.split == "val":
        options = [s for s in summaries if s["mode"] == "generic" and s["method"].startswith("BT_prior")]
        selected = max(options, key=lambda s: s["recall_nms5"] or 0.)
    else:
        dev = json.loads((out.parent / "val" / "analysis.json").read_text())
        selected = next(s for s in summaries if s["mode"] == "generic" and s["method"] == dev["selected_method"])
    graph_gate = bool(selected["paired_hit_delta"] and selected["paired_hit_delta"]["ci_low"] > cfg["min_localization_gain"])
    enough = E[E.positive].image_id.nunique() >= cfg["min_probe_positive_images"]
    usable = enough and not manifest["smoke"] and manifest["provenance_verified"]
    # Scores from pure BT are not cross-image calibrated. Fit thresholds on VAL only.
    thresholds = {}
    if args.split == "val":
        for (mode, method), g in E.groupby(["mode", "method"]):
            if g.positive.any() and (~g.positive).any():
                thresholds[f"{mode}/{method}"] = select_threshold_f1(g[g.positive].image_score, g[~g.positive].image_score)
    else:
        thresholds = dev["thresholds"]
    for s in summaries:
        g = E[(E["mode"] == s["mode"]) & (E.method == s["method"]) & ~E.positive]
        threshold = thresholds.get(f"{s['mode']}/{s['method']}")
        s["fpr"] = float((g.image_score >= threshold).mean()) if len(g) and threshold is not None else None
    write(out / "predictions.json", predictions)
    R.to_csv(out / "pair_metrics.csv", index=False)
    write(out / "analysis.json", {"manifest_id": manifest["id"], "summaries": summaries,
          "selected_method": selected["method"], "thresholds": thresholds,
          "teacher_accuracy": accuracy if len(D) else None,
          "d8_accuracy_same_decisive_pairs": baseline if len(D) else None,
          "n_target_decisive_pairs": len(G), "n_decisive_pairs": len(D),
          "parse_rate": parse_rate, "n_requests": len(rows),
          "order_consistency": consistency, "decisive_coverage": coverage,
          "gates": {"teacher": bool(teacher_gate and usable), "graph": bool(graph_gate and usable)},
          "exploratory_only": not usable,
          "knowledge_claim": "Not established: random text is a content-sensitivity control, not verified wrong knowledge."})
    print(f"ANALYZED teacher={teacher_gate and usable} graph={graph_gate and usable}; exploratory={not usable}")


def summarize_run(run_dir, cfg):
    """Require all five held-out folds; preserve fold-wise and pooled estimates."""
    fold_rows, per_image = [], []
    for fold in range(5):
        out = run_dir / f"fold{fold}" / "test"
        manifest = json.loads((out / "manifest.json").read_text())
        result = json.loads((out / "analysis.json").read_text())
        if manifest["smoke"] or not manifest["provenance_verified"] or manifest["config"] != cfg:
            raise ValueError("Five-fold summary requires verified, complete test folds with one protocol")
        selected = result["selected_method"]
        for row in result["summaries"]:
            if row["mode"] == "generic" and row["method"] in {"D8", selected}:
                fold_rows.append({"fold": fold, "role": "D8" if row["method"] == "D8" else "selected", **row})
        for row in json.loads((out / "predictions.json").read_text()):
            if row["mode"] == "generic" and row["method"] in {"D8", selected}:
                per_image.append({"fold": fold, "role": "D8" if row["method"] == "D8" else "selected", **row})
    E = pd.DataFrame(per_image)
    if E.duplicated(["role", "image_id"]).any():
        raise ValueError("An image appears in multiple test folds")
    pooled = []
    for role, g in E.groupby("role"):
        pos = g[g.positive]
        pooled.append({"role": role, "n_positive": len(pos),
                       "recall_nms5": float(pos.hit_nms5.mean()),
                       "recall_nms1": float(pos.hit_nms1.mean()),
                       "mean_best_iou_nms5": float(pos.best_iou_nms5.mean())})
    dates = load_bundle(False).folds_df.set_index("image_id").date_group.astype(str).to_dict()
    table = E[E.positive].pivot(index="image_id", columns="role", values="hit_nms5")
    diff = table.selected - table.D8
    ci = cluster_bootstrap(diff.to_numpy(float), np.array([dates[i] for i in diff.index]),
                           cfg["bootstrap_samples"], cfg["seed"])
    F = pd.DataFrame(fold_rows)
    macro = F.groupby("role")[["recall_nms5", "recall_nms1", "mean_best_iou_nms5", "fpr"]].mean()
    write(run_dir / "fivefold.json", {"folds": fold_rows, "pooled": pooled,
          "macro": macro.reset_index().to_dict("records"), "paired_recall_delta": ci})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "probe", "analyze", "all", "summarize"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--limit", type=int, default=0, help="Smoke only; automatically disables gate promotion")
    args = ap.parse_args()
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        ap.error("run-id must contain letters/digits/hyphens/underscores")
    cfg = yaml.safe_load((ROOT / "configs/protocol_v2.yaml").read_text())
    if args.stage == "summarize":
        summarize_run(ROOT / "runs_v2" / args.run_id, cfg)
        return
    out = ROOT / "runs_v2" / args.run_id / f"fold{args.fold}" / args.split
    stages = (prepare, probe, analyze) if args.stage == "all" else (globals()[args.stage],)
    for stage in stages:
        if stage != prepare:
            saved = json.loads((out / "manifest.json").read_text())
            if saved["config"] != cfg:
                raise ValueError("Configuration changed after preparation; use a new run-id")
            if saved["protocol_source"] != file_hash(Path(__file__)) or saved["core_source"] != file_hash(Path(__file__).with_name("core.py")):
                raise ValueError("Source changed after preparation; use a new run-id")
        stage(args, cfg, out)


if __name__ == "__main__":
    main()
