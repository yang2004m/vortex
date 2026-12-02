"""Test a bounded Qwen correction to a DINO-first detection score."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from fusion_experiment import read_jsonl, write_json, write_jsonl


BUDGETS = (.01, .03, .05)
CAP = 1.5


@dataclass(frozen=True)
class Scales:
    centers: tuple
    scales: tuple

    def apply(self, data):
        return (data - self.centers) / self.scales


def features(rows):
    values = []
    for row in rows:
        scores = [item["score"] for item in row["candidates"][:2]]
        first, second = (scores + [0.0, 0.0])[:2]
        values.append((first, first - second, row["logit"]))
    return np.asarray(values, dtype=float)


def ranking_scores(z, qwen_weight, margin_weight):
    base = z[:, 0] + margin_weight * np.clip(z[:, 1], -CAP, CAP)
    correction = qwen_weight * np.clip(z[:, 2], -CAP, CAP)
    return base, base + correction


def calibrate(rows, values, budget):
    allowed = int(sum(not row["label"] for row in rows) * budget)
    distinct = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        if row["candidate"]:
            distinct[float(value)].append(row)
    best = (0, 0)
    threshold = float(np.nextafter(max(values), np.inf))
    hits = false = 0
    for score in sorted(distinct, reverse=True):
        hits += sum(row["label"] and row["iou"] >= .50 for row in distinct[score])
        false += sum(not row["label"] for row in distinct[score])
        if false > allowed:
            break
        if (hits, -false) > best:
            best, threshold = (hits, -false), score
    return threshold, best


def pick_weights(rows, standardized, variants):
    def merit(weights):
        _, score = ranking_scores(standardized, *weights)
        results = [calibrate(rows, score, budget)[1] for budget in BUDGETS]
        return sum(hits for hits, _ in results), sum(negative for _, negative in results), -sum(weights)

    return max(variants, key=merit)


def output_rows(rows, base, score, threshold, qwen_weight, instruct_only):
    span = CAP * qwen_weight
    for row, independent, full in zip(rows, base, score, strict=True):
        eligible = row["candidate"] is not None
        accepted = bool(eligible and full >= threshold)
        need_qwen = instruct_only or bool(eligible and qwen_weight and
                                         independent - span < threshold <= independent + span)
        if not need_qwen and not instruct_only:
            assert accepted == bool(eligible and independent - span >= threshold)
        yield {"id": row["id"], "label": row["label"], "date": row["date"],
               "passed": accepted, "used_qwen": need_qwen, "hit": bool(accepted and row["iou"] >= .50),
               "called_dino": not instruct_only or bool(full >= threshold),
               "boxes": [row["candidate"]["box"]] if accepted else []}


def summarize(rows):
    return {"positives": sum(row["label"] for row in rows), "negatives": sum(not row["label"] for row in rows),
            "true_boxes": sum(row["hit"] and row["label"] for row in rows),
            "negative_boxes": sum(row["passed"] and not row["label"] for row in rows),
            "qwen_uses": sum(row["used_qwen"] for row in rows),
            "dino_calls": sum(row["called_dino"] for row in rows)}


def contrasted(baseline, proposed):
    by_date = defaultdict(lambda: [0, 0, 0, 0])
    for old, new in zip(baseline, proposed, strict=True):
        if old["id"] != new["id"]:
            raise ValueError("Paired frames differ")
        block = by_date[new["date"]]
        if new["label"]:
            block[0] += int(new["hit"]) - int(old["hit"])
            block[1] += 1
        else:
            block[2] += int(new["passed"]) - int(old["passed"])
            block[3] += 1
    dates = np.asarray(list(by_date.values()))
    selection = np.random.default_rng(42).integers(len(dates), size=(5000, len(dates)))
    totals = dates[selection].sum(axis=1)
    return {name: np.percentile(100 * totals[totals[:, denominator] > 0, numerator] /
                                totals[totals[:, denominator] > 0, denominator], [2.5, 97.5]).tolist()
            for name, numerator, denominator in (("hit_difference_95pct_pp", 0, 1), ("false_difference_95pct_pp", 2, 3))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    val, test = (read_jsonl(args.source / f"{split}-top5.jsonl") for split in ("val", "test"))
    dates = [row["date"] for row in val]
    fit_idx, cal_idx = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=42).split(val, groups=dates))
    fit, calibration = ([val[i] for i in idx] for idx in (fit_idx, cal_idx))
    groups = {"fit": fit, "calibration": calibration, "test": test}
    partitions = {name: sorted({row["date"] for row in rows}) for name, rows in groups.items()}
    dates_fit, dates_cal, dates_test = map(set, partitions.values())
    if dates_fit & dates_cal or dates_fit & dates_test or dates_cal & dates_test:
        raise ValueError("Decision stages share observation dates")
    x = features(fit)
    transform = Scales(tuple(x.mean(axis=0)), tuple(x.std(axis=0).clip(1e-8)))
    z = {name: transform.apply(features(rows)) for name, rows in groups.items()}
    weights = {"dino_only": (0., 0.), "dino_with_margin": pick_weights(fit, z["fit"], [(0., .15), (0., .30)]),
               "dino_first_bounded_qwen": pick_weights(
                   fit, z["fit"], [(w, m) for w in (.15, .30, .50) for m in (0., .15, .30)])}
    pairs = {name: {mode: ranking_scores(values, *weight) for mode, weight in weights.items()}
             | {"instruct_gate": (values[:, 2], values[:, 2])} for name, values in z.items()}
    results, thresholds = {}, {}
    args.output.mkdir(parents=True, exist_ok=True)
    for budget in BUDGETS:
        key = str(budget)
        thresholds[key] = {name: calibrate(calibration, score, budget)[0]
                           for name, (_, score) in pairs["calibration"].items()}
        predictions = {}
        results[key] = {}
        for split in ("calibration", "test"):
            predictions[split] = {}
            for name, (base, score) in pairs[split].items():
                predictions[split][name] = list(output_rows(groups[split], base, score, thresholds[key][name],
                                                           weights.get(name, (0., 0.))[0], name == "instruct_gate"))
                write_jsonl(args.output / f"{split}-{key}-{name}.jsonl", predictions[split][name])
            results[key][split] = {name: summarize(rows) for name, rows in predictions[split].items()}
        results[key]["paired_test_vs_dino_only"] = {
            name: contrasted(predictions["test"]["dino_only"], predictions["test"][name])
            for name in ("dino_with_margin", "dino_first_bounded_qwen")}
    write_json(args.output / "gate_design.json", {"normalization_fit": asdict(transform), "dates": partitions,
                                                 "qwen_clip": CAP, "weights_qwen_then_margin": weights,
                                                 "thresholds": thresholds, "results": results})


if __name__ == "__main__":
    main()
