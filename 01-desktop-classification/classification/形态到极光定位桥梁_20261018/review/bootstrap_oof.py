"""CPU-only descriptive date-group bootstrap; never imports a model or trains.

--check-fixture runs only in-memory toy arithmetic and writes nothing.
--run requires complete, signed CV inputs before writing review-only outputs.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REVIEW = Path(__file__).resolve().parent
ROOT = REVIEW.parent
RUN = ROOT / "results/legacy39_cv"
SEEDS = (26, 42, 2026)
ARMS = ("box_pretrained", "geometry_pretrained")
COUNT_KEYS = ("tp", "fp", "fn", "gt_count")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reject_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=reject_constant)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bound_file(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha(path)}


def verify_bound(row, expected_path=None):
    require(isinstance(row, dict), "Missing source file signature")
    path = Path(row["path"]).resolve()
    if expected_path is not None:
        require(path == Path(expected_path).resolve(), "Signed source path differs from expected input")
    require(path.is_file() and path.stat().st_size == row["bytes"] and file_sha(path) == row["sha256"],
            "Changed signed source: " + str(path))
    return path


def f1(counts):
    tp, fp, fn, _ = counts
    denominator = 2 * tp + fp + fn
    require(denominator > 0, "F1 requires a nonempty positive evaluation pool")
    return 2 * tp / denominator


def percentile(values, q):
    require(bool(values) and 0 <= q <= 1, "Invalid percentile input")
    ordered = sorted(values)
    location = (len(ordered) - 1) * q
    low = math.floor(location)
    high = math.ceil(location)
    return ordered[low] + (ordered[high] - ordered[low]) * (location - low)


def group_pools(rows, seeds=SEEDS, arms=ARMS):
    groups = sorted({r["group_id"] for r in rows})
    pools = {(seed, arm): {group: [0, 0, 0, 0] for group in groups}
             for seed in seeds for arm in arms}
    for row in rows:
        counts = pools[(row["seed"], row["arm"])][row["group_id"]]
        for i, key in enumerate(COUNT_KEYS):
            counts[i] += row[key]
    return groups, pools


def weighted_statistic(groups, pools, weights, seeds=SEEDS, arms=ARMS):
    require(len(weights) == len(groups) and all(type(w) is int and w >= 0 for w in weights),
            "Group weights must be nonnegative integers aligned with groups")
    per_seed_arm = {}
    for seed in seeds:
        for arm in arms:
            total = [sum(weights[g] * pools[(seed, arm)][group][i]
                         for g, group in enumerate(groups)) for i in range(4)]
            per_seed_arm[(seed, arm)] = {**dict(zip(COUNT_KEYS, total)), "f1": f1(total)}
    means = {arm: math.fsum(per_seed_arm[(seed, arm)]["f1"] for seed in seeds) / len(seeds)
             for arm in arms}
    difference = math.fsum(per_seed_arm[(seed, arms[1])]["f1"] - per_seed_arm[(seed, arms[0])]["f1"]
                           for seed in seeds) / len(seeds)
    require(math.isclose(difference, means[arms[1]] - means[arms[0]], abs_tol=1e-14),
            "Paired difference arithmetic mismatch")
    return {"per_seed_arm": per_seed_arm, "arm_mean_f1": means, "paired_difference": difference}


def bootstrap(rows, replicates=2000, random_seed=2026, seeds=SEEDS, arms=ARMS):
    groups, pools = group_pools(rows, seeds, arms)
    rng = random.Random(random_seed)
    point = weighted_statistic(groups, pools, [1] * len(groups), seeds, arms)
    samples = []
    for replicate in range(replicates):
        drawn = [rng.randrange(len(groups)) for _ in groups]
        multiplicities = Counter(drawn)
        weights = [multiplicities[i] for i in range(len(groups))]
        samples.append({"replicate": replicate, "drawn_groups": [groups[i] for i in drawn],
                        "weights": weights, **weighted_statistic(groups, pools, weights, seeds, arms)})
    intervals = {arm: [percentile([r["arm_mean_f1"][arm] for r in samples], q) for q in (.025, .975)]
                 for arm in arms}
    intervals["geometry_minus_box_mean_f1"] = [percentile([r["paired_difference"] for r in samples], q)
                                              for q in (.025, .975)]
    return groups, point, intervals, samples


def integer(value, field):
    require(isinstance(value, str) and re.fullmatch(r"0|[1-9]\d*", value) is not None,
            "Invalid nonnegative integer field: " + field)
    return int(value)


def validate_rows(raw_rows, originals, summary):
    require(len(originals) == 39 and len({r["id"] for r in originals}) == 39,
            "Legacy manifest must contain39 unique image IDs")
    require(sum(len(r["boxes"]) for r in originals) == 45, "Legacy manifest must contain45 boxes")
    require(len({r["group_id"] for r in originals}) == 28, "Expected28 date proxy groups")
    original = {r["id"]: r for r in originals}
    group_fold = {}
    for record in originals:
        match = re.search(r"N(\d{8})G\d{6}", Path(record["path"]).name, re.I)
        require(match is not None and record["date"] == match.group(1)
                and record["group_id"] == "DATE_" + record["date"], "Manifest date/group mismatch")
        require(type(record["fold"]) is int and record["fold"] in (0, 1, 2), "Invalid manifest fold")
        require(group_fold.setdefault(record["group_id"], record["fold"]) == record["fold"],
                "A date group crosses held-out folds")
    require(len(raw_rows) == 234, "Expected234 OOF image records")
    rows, identities = [], set()
    for raw in raw_rows:
        row = dict(raw)
        for key in ("seed", "fold", *COUNT_KEYS):
            row[key] = integer(row[key], key)
        require(row["seed"] in SEEDS and row["arm"] in ARMS and row["id"] in original,
                "Unexpected seed/arm/image ID")
        key = (row["seed"], row["arm"], row["id"])
        require(key not in identities, "Duplicate seed-arm-image OOF record")
        identities.add(key)
        record = original[row["id"]]
        require(all(row[field] == record[field] for field in ("date", "group_id", "fold")),
                "OOF date/group/fold identity mismatch")
        require(row["image_sha256"] == record["sha256"], "OOF image signature mismatch")
        boxes = json.loads(row["native_boxes"], parse_constant=reject_constant)
        predictions = json.loads(row["native_predictions"], parse_constant=reject_constant)
        require(boxes == record["boxes"] and row["gt_count"] == len(boxes), "Original box identity mismatch")
        require(isinstance(predictions, list) and row["tp"] + row["fp"] == len(predictions),
                "Prediction count mismatch")
        require(row["tp"] + row["fn"] == row["gt_count"], "TP+FN differs from GT count")
        require(row["annotation_source"] == record["annotation_source"], "Annotation provenance mismatch")
        rows.append(row)
    expected = {(seed, arm, image_id) for seed in SEEDS for arm in ARMS for image_id in original}
    require(identities == expected, "OOF arms/seeds must contain exactly the same39 images")
    metrics = summary["seed_metrics"]
    require(len(metrics) == 6 and len({(r["seed"], r["arm"]) for r in metrics}) == 6,
            "Summary must have one metric row per seed-arm")
    for seed in SEEDS:
        for arm in ARMS:
            selected = [r for r in rows if r["seed"] == seed and r["arm"] == arm]
            counts = [sum(r[key] for r in selected) for key in COUNT_KEYS]
            require(len(selected) == 39 and counts[3] == 45, "Every seed-arm requires39 images/45 boxes")
            metric = next((r for r in metrics if r["seed"] == seed and r["arm"] == arm), None)
            require(metric is not None and metric["images"] == 39
                    and all(type(metric[k]) is int and metric[k] == counts[i] for i, k in enumerate(COUNT_KEYS)),
                    "CSV pooled counts differ from completed summary")
            require(type(metric["f1"]) in (int, float) and math.isfinite(metric["f1"])
                    and math.isclose(metric["f1"], f1(counts), rel_tol=1e-12, abs_tol=1e-12),
                    "CSV pooled F1 differs from completed summary")
    return rows


def load_inputs():
    status = read_json(RUN / "status.json")
    require(status.get("state") == "complete"
            and status.get("completed_optimizer_updates") == 10800
            and status.get("planned_optimizer_updates") == 10800,
            "CV is not complete; bootstrap must wait")
    verify_bound(status["summary"], RUN / "summary.json")
    summary = read_json(RUN / "summary.json")
    binding = read_json(RUN / "binding.json")
    require(summary.get("status") == "complete" and summary.get("seeds") == list(SEEDS)
            and summary.get("oof_images_per_seed_arm") == 39 and summary.get("boxes_per_seed_arm") == 45,
            "Unexpected completed CV summary contract")
    require(summary["binding_sha256"] == status["binding_sha256"] == file_sha(RUN / "binding.json")
            and binding["payload_sha256"] == digest(binding["payload"]), "CV source binding mismatch")
    manifest_path = ROOT / "data/legacy39.json"
    signed = [r for r in binding["payload"]["files"] if Path(r["path"]).resolve() == manifest_path.resolve()]
    require(len(signed) == 1, "Legacy manifest is not uniquely bound to the completed CV")
    verify_bound(signed[0], manifest_path)
    artifacts = summary["artifacts"]
    for row in artifacts:
        verify_bound(row)
    csv_path = RUN / "oof_source.csv"
    require(sum(Path(r["path"]).resolve() == csv_path.resolve() for r in artifacts) == 1,
            "OOF CSV must be uniquely signed by completed summary")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    rows = validate_rows(raw_rows, read_json(manifest_path)["records"], summary)
    paths = [RUN / name for name in ("status.json", "summary.json", "binding.json", "oof_source.csv")]
    paths += [manifest_path, Path(__file__).resolve(), REVIEW / "bootstrap_protocol.json"]
    return rows, {"files": [bound_file(p) for p in paths], "cv_artifacts": artifacts,
                  "cv_binding_sha256": summary["binding_sha256"]}


def validate_protocol(protocol):
    expected = {"schema_version": 1, "replicates": 2000, "bootstrap_seed": 2026,
                "fine_tuning_seeds": list(SEEDS), "arms": list(ARMS), "images_per_seed_arm": 39,
                "boxes_per_seed_arm": 45, "date_proxy_groups": 28, "input_records": 234,
                "requires_complete_cv": True}
    require(all(protocol.get(key) == value and type(protocol.get(key)) is type(value)
                for key, value in expected.items()), "Bootstrap protocol changed from fixed plan")


def csv_payload(groups, samples):
    fields = ["replicate", "drawn_groups_json", "group_weights_json"]
    fields += [f"seed{seed}_{arm}_{key}" for seed in SEEDS for arm in ARMS for key in (*COUNT_KEYS, "f1")]
    fields += ["box_mean_f1", "geometry_mean_f1", "geometry_minus_box_mean_f1"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for sample in samples:
        row = {"replicate": sample["replicate"], "drawn_groups_json": json.dumps(sample["drawn_groups"]),
               "group_weights_json": json.dumps(dict(zip(groups, sample["weights"])), sort_keys=True)}
        row.update({f"seed{seed}_{arm}_{key}": value for (seed, arm), metrics in sample["per_seed_arm"].items()
                    for key, value in metrics.items()})
        row.update(box_mean_f1=sample["arm_mean_f1"][ARMS[0]], geometry_mean_f1=sample["arm_mean_f1"][ARMS[1]],
                   geometry_minus_box_mean_f1=sample["paired_difference"])
        writer.writerow(row)
    return stream.getvalue().encode("utf-8-sig")


def write_once(path, content):
    require(path.resolve().parent == REVIEW.resolve(), "Bootstrap writes must remain directly inside review")
    if path.exists():
        require(path.read_bytes() == content, "Refusing to overwrite a different bootstrap output")
        return
    temporary = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with temporary.open("xb") as stream:
        stream.write(content); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def formal_run():
    protocol = read_json(REVIEW / "bootstrap_protocol.json")
    validate_protocol(protocol)
    rows, inputs = load_inputs()  # Must pass before any output is created.
    output = REVIEW / "bootstrap_result.json"
    if output.exists():
        previous = read_json(output)
        require(previous.get("status") == "complete" and previous.get("inputs") == inputs,
                "Existing bootstrap results have different inputs")
        verify_bound(previous["replicate_source"], REVIEW / "bootstrap_source.csv")
        return previous
    groups, point, intervals, samples = bootstrap(rows)
    require(len(groups) == 28 and len(samples) == 2000, "Bootstrap shape mismatch")
    source_path = REVIEW / "bootstrap_source.csv"
    write_once(source_path, csv_payload(groups, samples))
    result = {"schema_version": 1, "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol": protocol, "inputs": inputs, "replicates": 2000, "bootstrap_seed": 2026,
              "date_proxy_groups": groups, "point_arm_mean_f1": point["arm_mean_f1"],
              "point_geometry_minus_box_mean_f1": point["paired_difference"],
              "point_seed_metrics": [{"seed": seed, "arm": arm, **metrics}
                                     for (seed, arm), metrics in point["per_seed_arm"].items()],
              "descriptive_percentile95_interval": intervals,
              "replicate_source": bound_file(source_path), "python_version": sys.version,
              "rng": "Python random.Random(2026).randrange; shared date draws across six seed-arm cells",
              "conditioned_on": protocol["conditioned_on"], "scope": protocol["scope"],
              "inference_limit": "No models were refitted. No p-value, null test, significance claim, or external-population coverage claim.",
              "model_imported": False, "gpu_used": False, "training_performed": False}
    write_once(output, (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return result


def check_fixture():
    rows = []
    # Date A has two images and date B one. Both arms and all three seeds match.
    toy = [("A", 1, 0, 0), ("A", 0, 1, 1), ("B", 0, 9, 1)]
    for seed in SEEDS:
        for arm in ARMS:
            for group, tp, fp, fn in toy:
                rows.append({"seed": seed, "arm": arm, "group_id": group,
                             "tp": tp, "fp": fp, "fn": fn, "gt_count": tp + fn})
    groups, pools = group_pools(rows)
    weighted = weighted_statistic(groups, pools, [2, 1])
    require(weighted["per_seed_arm"][(26, ARMS[0])]["tp"] == 2
            and weighted["per_seed_arm"][(26, ARMS[0])]["fp"] == 11
            and weighted["per_seed_arm"][(26, ARMS[0])]["fn"] == 3,
            "Repeated date must repeat all its images with the same weight")
    require(math.isclose(weighted["arm_mean_f1"][ARMS[0]], 2 / 9), "Weighted pooled F1 mismatch")
    _, point, intervals, samples = bootstrap(rows)
    require(math.isclose(point["arm_mean_f1"][ARMS[0]], 1 / 7), "Point F1 must pool counts")
    require(not math.isclose(point["arm_mean_f1"][ARMS[0]], (0.5 + 0) / 2), "Never replace pooled F1 with fold/group mean")
    require(all(r["paired_difference"] == 0 for r in samples)
            and intervals["geometry_minus_box_mean_f1"] == [0, 0], "Identical arms require exactly zero paired differences")
    require(all(sum(s["weights"]) == 2 and Counter(s["drawn_groups"]) == Counter(
        {g: w for g, w in zip(groups, s["weights"]) if w}) for s in samples), "Group multiplicities inconsistent")
    changed = copy.deepcopy(rows)
    for row in changed:
        if row["arm"] == ARMS[1] and row["seed"] == 42:
            row["fp"] += 3
    _, changed_point, _, _ = bootstrap(changed, replicates=4)
    expected = sum(changed_point["per_seed_arm"][(seed, ARMS[1])]["f1"]
                   - changed_point["per_seed_arm"][(seed, ARMS[0])]["f1"] for seed in SEEDS) / 3
    require(math.isclose(changed_point["paired_difference"], expected), "Three fixed seed F1 values must be averaged after pooling")
    require(percentile([0, 10], .025) == .25 and percentile([0, 10], .975) == 9.75,
            "Percentile interpolation mismatch")
    _, _, _, repeated = bootstrap(rows)
    require([r["weights"] for r in samples] == [r["weights"] for r in repeated], "Fixed RNG must reproduce group draws")
    return {"status": "PASS", "mode": "in_memory_toy_fixture_only", "replicates": 2000,
            "checks": ["repeated-date same image weights", "shared date draws for all arms/seeds", "identical-arm difference zero",
                       "pooled counts before F1", "three-seed mean after per-seed F1", "linear percentile", "deterministic seed2026"],
            "files_written": False, "model_imported": False, "gpu_used": False, "training_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-fixture", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    result = check_fixture() if args.check_fixture else formal_run()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "BLOCKED", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
