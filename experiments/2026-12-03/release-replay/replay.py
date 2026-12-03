"""Audit release on identical preselected boxes and cached routing. Requires NumPy."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def capture(key):
    return re.search(r"N\d{8}G\d{6}", key)[0]


def read_part(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        box = r["candidate"]
        assert box == r[r["source"]] and box["iou"] == r["iou"]
        assert (r["source"] != "dynamic" or r["called_dynamic"])
        assert r["boxes"] in ([], [box["box"]])
        assert r["output_iou"] == (box["iou"] if r["boxes"] else 0)
    return rows


def values(rows):
    return np.array([[r["candidate"]["local_logit"], r["candidate"]["score"], r["whole_logit"]]
                     for r in rows])


def masks(rows):
    pos = np.array([bool(r["label"]) for r in rows])
    iou = np.array([r["iou"] for r in rows])
    return pos, iou


def threshold(rows, scores):
    # Same tie policy as select_threshold: most hits within budget, then fewest errors.
    pos, iou = masks(rows)
    budget = int((~pos).sum() * .05)
    options = [(0, 0, float(np.nextafter(scores.max(), np.inf)))]
    for cut in np.unique(scores)[::-1]:
        release = scores >= cut
        errors = int((release & ~pos).sum())
        if errors > budget:
            break
        options.append((int((release & pos & (iou >= .5)).sum()), -errors, float(cut)))
    return max(options)


def counts(rows, release):
    pos, iou = masks(rows)
    good = pos & (iou >= .5)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[capture(r["id"])].append(i)
    eligible = [idx for idx in groups.values() if len(idx) >= 2 and good[idx].all()]
    return dict(frames=len(rows), positive=int(pos.sum()), negative=int((~pos).sum()),
                selected_good=int(good.sum()), hits=int((release & good).sum()),
                hits75=int((release & pos & (iou >= .75)).sum()), fp=int((release & ~pos).sum()),
                wrong_on_positive=int((release & pos & ~good).sum()), rejected_good=int((~release & good).sum()),
                good_multiversion_groups=len(eligible),
                mixed_release=sum(bool(release[idx].any() and not release[idx].all()) for idx in eligible))


def paired(rows, arm, ref):
    pos, iou = masks(rows)
    dates = np.asarray([r["date"] for r in rows])
    change = arm.astype(int) - ref.astype(int)
    good = pos & (iou >= .5)
    day = np.asarray([[sum(pos[ix]), sum(~pos[ix]), sum(change[ix] * good[ix]), sum(change[ix] * ~pos[ix])]
                      for d in sorted(set(dates)) for ix in [dates == d]])
    rng = np.random.default_rng(42)
    replicates = day[rng.integers(len(day), size=(10000, len(day)))].sum(axis=1)
    def interval(col):
        valid = replicates[:, col] > 0
        return (100*np.quantile(replicates[valid, col+2]/replicates[valid, col], [.025,.975])).tolist()
    return dict(gained=int(((change==1)&good).sum()), lost=int(((change==-1)&good).sum()),
                new_fp=int(((change==1)&~pos).sum()), removed_fp=int(((change==-1)&~pos).sum()),
                hit_delta_pp_ci=interval(0), fp_delta_pp_ci=interval(1))


ARMS = {
    "dino": [(0,1,0)], "local": [(1,0,0)],
    "local_dino": [(v/10,1-v/10,0) for v in range(11)],
    "local_dino_whole": [(a/10, (10-a-c)/10, c/10)
                         for c in range(0,5) for a in range(11-c)],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "out", "private"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.private.mkdir(exist_ok=True, parents=True)
    files = {s:args.cache/f"{s}-0.05-hybrid.jsonl" for s in ("val","test")}
    val, test = (read_part(files[s]) for s in ("val","test"))
    legacy = json.loads((args.cache/"summary.json").read_text())
    conf = legacy["budgets"]["0.05"]
    report = {"input_sha256": {s:hashlib.sha256(f.read_bytes()).hexdigest() for s,f in files.items()},
              "frozen_policy": conf["weights"], "folds": {}}
    for part, rows in [("val",val),("test",test)]:
        z = (values(rows)-legacy["normalization"]["mean"])/legacy["normalization"]["std"]
        raw = z @ conf["weights"] - conf["dynamic_penalty"]*np.array([r["source"]=="dynamic" for r in rows])
        assert np.allclose(raw, [r["logit"] for r in rows], atol=1e-8,rtol=0)
        original = np.array([bool(r["boxes"]) for r in rows])
        saved = np.array([r["logit"] for r in rows])
        # The original used separate matrix products for fixed and dynamic boxes.
        # Threshold ties must use the archived float, independent of BLAS rounding.
        assert np.array_equal(original, saved>=conf["hybrid_threshold"])
        report[part+"_historical"] = counts(rows, original)
        print(part, "reproduced", report[part+"_historical"])
    dates = sorted({r["date"] for r in val})
    assert len(dates)==32 and not set(dates) & {r["date"] for r in test}
    random.Random(42).shuffle(dates)
    details = []
    legacy_z = (values(test)-legacy["normalization"]["mean"])/legacy["normalization"]["std"]
    saved_test = np.array([r["logit"] for r in test])
    old_cut = conf["hybrid_threshold"]
    original = saved_test >= old_cut
    good = masks(test)[0] & (masks(test)[1] >= .5)
    report["neutralize_whole_at_original_cut"] = {}
    neutral_score = saved_test - legacy_z[:,2]*conf["weights"][2]
    neutral = neutral_score >= old_cut
    report["neutralize_whole_at_original_cut"] = {
        "test":counts(test,neutral), "vs_historical":paired(test,neutral,original)}
    by_time = defaultdict(list)
    for i,row in enumerate(test):
        by_time[capture(row["id"])].append(i)
    contributions = defaultdict(list)
    for indices in by_time.values():
        if not good[indices].all():
            continue
        accepted = [i for i in indices if original[i]]
        rejected = [i for i in indices if not original[i]]
        if accepted and rejected:
            # One vote per time. Differences can include geometry or selected-source changes.
            dif = (legacy_z[accepted].mean(0)-legacy_z[rejected].mean(0))*conf["weights"]
            contributions["mean_deltas"].append(dif.tolist())
            contributions["largest"].append(int(dif.argmax()))
    deltas = contributions["mean_deltas"]
    report["discordant_good_groups"] = dict(n=len(deltas),mean_gap_components=np.mean(deltas,axis=0).tolist(),
                                            largest_component_counts=np.bincount(contributions["largest"],minlength=3).tolist())
    for fold in (0,1):
        fit_dates = set(dates[fold::2])
        fit = [r for r in val if r["date"] in fit_dates]
        cal = [r for r in val if r["date"] not in fit_dates]
        center, scale = values(fit).mean(0), values(fit).std(0).clip(1e-8)
        zfit, zcal, ztest = [(values(rows)-center)/scale for rows in (fit,cal,test)]
        arms = {}
        released = {}
        scores = {}
        for arm, grid in ARMS.items():
            # Grid order breaks equal fit hits/errors. No calibration/test data select weights.
            weights = max(grid, key=lambda w:threshold(fit,zfit@w)[:2])
            cal_scores, scores[arm] = zcal@weights, ztest@weights
            cut = threshold(cal, cal_scores)[2]
            released[arm] = scores[arm]>=cut
            arms[arm] = dict(weights=weights, threshold=cut, cal=counts(cal,cal_scores>=cut),
                             test=counts(test,released[arm]))
        # Locked coefficients isolate only the whole-image term. Use legacy normalization;
        # both arms inherit historical validation exposure and share re-calibration dates.
        for arm, use_whole in (("locked_no_whole",False),("locked_all",True)):
            w = np.array(conf["weights"])
            if not use_whole:
                w[2] = 0.
            def frozen_scores(rows):
                score = np.asarray([r["logit"] for r in rows])
                if use_whole:
                    return score
                return score - (values(rows)[:,2]-legacy["normalization"]["mean"][2])/legacy["normalization"]["std"][2]*conf["weights"][2]
            cal_scores, scores[arm] = frozen_scores(cal), frozen_scores(test)
            cut = threshold(cal, cal_scores)[2]
            released[arm] = scores[arm]>=cut
            arms[arm] = dict(weights=w.tolist(), threshold=cut,cal=counts(cal,cal_scores>=cut),
                             test=counts(test,released[arm]))
        original = np.asarray([bool(r["boxes"]) for r in test])
        for arm, release in released.items():
            arms[arm]["vs_historical"] = paired(test,release,original)
            arms[arm]["vs_local_dino"] = paired(test,release,released["local_dino"])
            arms[arm]["vs_locked_no_whole"] = paired(test,release,released["locked_no_whole"])
            print("fold",fold,arm, "weights", arms[arm]["weights"], "test",arms[arm]["test"])
        for i, r in enumerate(test):
            details.append(dict(fold=fold,id=r["id"],capture=capture(r["id"]),date=r["date"],label=r["label"],
                                box=r["candidate"]["box"],iou=r["iou"],source=r["source"],called=r["called_dynamic"],
                                components=values([r])[0].tolist(),historical=bool(original[i]),
                                neutral_at_original_cut=bool(neutral[i]),
                                scores={a:float(v[i]) for a,v in scores.items()},
                                release={a:bool(v[i]) for a,v in released.items()}))
        report["folds"][str(fold)] = dict(fit_dates=sorted(fit_dates),cal_dates=sorted(set(dates)-fit_dates),
                                          center=center.tolist(),scale=scale.tolist(),arms=arms)
    # Count all rescues/losses including wrong-location and negative transitions in the per-frame ledger.
    with (args.private/"decisions.jsonl").open("w",encoding="utf8") as f:
        for row in details:
            f.write(json.dumps(row)+"\n")
    write(args.out/"summary.json",report)


if __name__ == "__main__":
    main()
