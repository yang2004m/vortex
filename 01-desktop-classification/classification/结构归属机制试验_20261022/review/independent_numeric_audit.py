"""Independent CPU checks. No optimizer, training, author-code edits or GPU use.

Data validation uses only cached observed endpoints/tangents to infer ownership;
private main IDs are used solely for a second provenance/annotation check.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def observed_route(x, valid):
    """Independent geometric routing, no source identity, targets or edge array."""
    slots = np.flatnonzero(valid)
    f = np.asarray(x[slots], dtype=np.float64)
    p = f[:, :16].reshape(-1, 8, 2)
    anchors = np.flatnonzero(f[:, 23] > .5)
    assert len(anchors) == 1
    visited = np.zeros(len(slots), dtype=bool)
    current = int(anchors[0])
    tie_count = 0
    for _ in range(len(slots) + 1):
        assert not visited[current], "cycle/revisit"
        visited[current] = True
        candidates = np.flatnonzero(~visited)
        if not len(candidates):
            break
        squared = np.sum((p[candidates, 0] - p[current, -1]) ** 2, axis=-1)
        closest = float(squared.min())
        if closest > (2e-6) ** 2:
            break
        distances = np.sqrt(squared)
        near = candidates[distances <= np.sqrt(closest) + 1e-8]
        if len(near) > 1:
            tie_count += 1
            alignment = f[near, 16:18] @ f[current, 18:20]
            best = np.argsort(alignment)
            assert alignment[best[-1]] - alignment[best[-2]] > 1e-6
            current = int(near[best[-1]])
        else:
            current = int(near[0])
    else:
        raise AssertionError("route overflow")
    selected = np.zeros(len(valid), dtype=bool)
    selected[slots[visited]] = True
    return selected, tie_count


def permutation(signature):
    return [tuple(int(c) for c in s) for s in signature.split("-")]


def compose(ps, start):
    path = [int(start)]
    for p in ps:
        assert sorted(p) == [0, 1, 2]
        path.append(p[path[-1]])
    return path


def audit_data():
    started = time.time()
    protocol = read(ROOT / "protocol.json")
    manifest = read(ROOT / "data/manifest.json")
    records = read(ROOT / "data/family_records.json")
    for rel, expected in manifest["files"].items():
        assert sha(ROOT / rel) == expected, f"manifest mismatch: {rel}"
    all_topologies = {}
    for split, rr in records.items():
        for r in rr:
            for key in ("signature_a", "signature_b"):
                k = (r["sections"], r[key])
                assert k not in all_topologies, (split, all_topologies.get(k), k)
                all_topologies[k] = split
            aa = permutation(r["signature_a"])
            bb = permutation(r["signature_b"])
            assert len(aa) == len(bb) == r["sections"] - 1
            assert [j for j, (a, b) in enumerate(zip(aa, bb)) if a != b] == [r["edit_stage"], r["edit_stage"] + 1]
            for source in range(3):
                assert compose(aa, source)[-1] == compose(bb, source)[-1]
            assert int(compose(aa, r["anchor"])[-1] == r["marked"]) == r["cls"]
            assert int(compose(bb, r["anchor"])[-1] == r["marked"]) == r["cls"]
    arrays = {}
    summary = {}
    total_views = 0
    for split in manifest["splits"]:
        with np.load(ROOT / "data" / (split + ".npz"), allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        arrays[split] = d
        rr = records["test"] if split in ("test_split", "test_appearance") else records[split]
        assert set(d) == {"x", "valid", "target", "weight", "main_id", "cls"}
        assert d["x"].shape == (len(rr), 2, protocol["data"]["max_nodes"], 25)
        assert d["x"].dtype == np.float32 and d["valid"].dtype == bool
        assert all(np.isfinite(d[k]).all() for k in d if k != "valid")
        assert np.all(d["x"][~d["valid"]] == 0)
        assert np.all(d["target"][~d["valid"]] == 0)
        assert np.all(d["weight"][~d["valid"]] == 0)
        assert np.all(d["main_id"][~d["valid"]] == -1)
        assert np.all(d["weight"][d["valid"]] > 0)
        assert set(np.unique(d["target"])) <= {0., 1.}
        routes = classes = ties = 0
        changed_ids = []
        for i, record in enumerate(rr):
            for view in range(2):
                x, valid = d["x"][i, view], d["valid"][i, view]
                assert (x[valid, 23] > .5).sum() == (x[valid, 24] > .5).sum() == 1
                path, tie = observed_route(x, valid)
                assert np.array_equal(path, d["target"][i, view] > .5), (split, i, view)
                marked = np.flatnonzero(x[:, 24] > .5)
                assert int(path[marked[0]]) == int(d["cls"][i, view]) == record["cls"]
                true_lanes = compose(permutation(record["signature_a" if view == 0 else "signature_b"]), record["anchor"])
                ids = d["main_id"][i, view]
                for private_id in range(record["sections"] * 3):
                    slots = np.flatnonzero(valid & (ids == private_id))
                    assert len(slots) == (2 if split == "test_split" else 1)
                    assert np.all(d["target"][i, view, slots] == int(private_id % 3 == true_lanes[private_id // 3]))
                routes += 1; classes += 1; ties += tie
            differences = []
            for private_id in range(record["sections"] * 3):
                sel = [np.flatnonzero(d["valid"][i, v] & (d["main_id"][i, v] == private_id)) for v in range(2)]
                xx = [d["x"][i, v, sel[v]] for v in range(2)]
                xx = [a[np.argsort(a[:, 0])] for a in xx]
                assert np.array_equal(xx[0], xx[1]), "main observation differs between pair"
                if d["target"][i, 0, sel[0][0]] != d["target"][i, 1, sel[1][0]]:
                    differences.append(private_id)
            assert len(differences) == 2
            assert all(k // 3 == record["edit_stage"] + 1 for k in differences)
            changed_ids.append(len(differences))
        total_views += routes
        summary[split] = dict(families=len(rr), views=routes, independently_routed_correct=routes,
                              independently_classified_correct=classes, exact_crossing_ties_resolved=ties,
                              changed_main_physical_atoms_per_family=sorted(set(changed_ids)))
    base, appearance = arrays["test"], arrays["test_appearance"]
    for k in ("valid", "target", "weight", "main_id", "cls"):
        assert np.array_equal(base[k], appearance[k])
    use = base["valid"]
    assert np.array_equal(base["x"][..., :21], appearance["x"][..., :21])
    assert np.array_equal(base["x"][..., 23:], appearance["x"][..., 23:])
    assert np.allclose(appearance["x"][..., 21][use], base["x"][..., 21][use] * 1.8, atol=1e-8)
    assert np.allclose(appearance["x"][..., 22][use], base["x"][..., 22][use] * .22, atol=1e-8)
    split = arrays["test_split"]
    assert np.array_equal(split["cls"], base["cls"])
    assert np.all(split["valid"].sum(-1) == 2 * base["valid"].sum(-1))
    max_length_difference = float(np.max(abs(base["weight"].sum(-1) - split["weight"].sum(-1))))
    assert max_length_difference < 2e-6
    return dict(status="PASS", scope="Independent CPU data/protocol audit; not a training or visual audit",
                protocol_sha256=sha(ROOT / "protocol.json"), manifest_sha256=sha(ROOT / "data/manifest.json"),
                author_data_sha256=sha(ROOT / "code/data.py"), audit_script_sha256=sha(__file__),
                total_views=total_views, topologies_checked=len(all_topologies), splits=summary,
                max_split_total_arclength_difference=max_length_difference,
                author_endpoint_trace_called=False, optimizers_or_training_updates=0,
                limitations=["Ideal polylines, exact endpoints, direction and anchor/terminal markers are privileged inputs.",
                             "Image-label supervision does not identify complete ownership on its own.",
                             "Pair difference targets add relational supervision but no information absent from complete masks plus correspondence.",
                             "No natural auroral semantics, images, independent real events or new-algorithm claim."],
                elapsed_seconds=time.time() - started)


if __name__ == "__main__":
    result = audit_data()
    dest = ROOT / "review/independent_data_audit.json"
    assert not dest.exists(), "Do not overwrite an existing independent audit."
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
