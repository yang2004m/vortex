import csv
import hashlib
import itertools
import json
import math
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dag_operator import count_paths, evaluate, split_graph, validate_graph
from frontier import Frontier
from reference_bdd import infer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
START = time.perf_counter()
TOL = 1e-10
COUNTS = {'random_graphs': 0, 'boolean_worlds': 0, 'partial_world_extensions': 0,
          'refinement_world_cases': 0, 'refinement_history_pairs': 0,
          'matched_history_pairs': 0, 'bound_scalars': 0}
MAX_ERROR = 0.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budget():
    if time.perf_counter() - START > 180:
        raise RuntimeError('Cooperative CPU budget exceeded')


def close(a, b):
    global MAX_ERROR
    if a is None or b is None:
        if a is not None or b is not None:
            raise AssertionError(('null mismatch', a, b))
        return
    error = abs(a - b)
    MAX_ERROR = max(MAX_ERROR, error)
    if not math.isfinite(a) or not math.isfinite(b) or error > TOL:
        raise AssertionError(('numeric mismatch', a, b))


def set_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def explicit_proofs(graph, cap=4096):
    """Independent DFS reference; never used by the candidate's oracle."""
    outgoing = [[] for _ in range(graph['n_nodes'])]
    for edge in graph['edges']:
        outgoing[edge['u']].append(edge)
    accepts = set(map(tuple, graph['accepts']))
    result = []

    def visit(node, state, mask):
        if (node, state) in accepts:
            result.append(mask)
            if len(result) > cap:
                raise RuntimeError('Explicit path cap exceeded')
        for edge in outgoing[node]:
            for destination in set_bits(edge['rel'][state]):
                visit(edge['v'], destination, mask | (1 << edge['fact']))
    for node, state in set(map(tuple, graph['starts'])):
        visit(node, state, 0)
    return result


def proof_value(proofs, assignment, optimistic):
    enabled = sum(1 << e for e, value in enumerate(assignment) if value == 1 or (value == -1 and optimistic))
    active = [proof for proof in proofs if proof & enabled == proof]
    support = 0
    for proof in active:
        support |= proof
    return (int(bool(active)),) + tuple(int(bool(support & (1 << e))) for e in range(len(assignment)))


class Oracle:
    def __init__(self, graph, proofs=None):
        self.graph = graph
        self.proofs = proofs
        self.cache = {}
        self.calls = 0

    def __call__(self, assignment, optimistic):
        key = (assignment, optimistic)
        if key not in self.cache:
            self.calls += 1
            if self.proofs is None:
                y, support = evaluate(self.graph, assignment, optimistic)
                self.cache[key] = (y,) + support
            else:
                self.cache[key] = proof_value(self.proofs, assignment, optimistic)
        return self.cache[key]


def exact_by_worlds(graph, proofs):
    m = len(graph['probs'])
    terms = [[] for _ in range(m + 1)]
    for bits in itertools.product([0, 1], repeat=m):
        expected = proof_value(proofs, bits, False)
        actual_y, actual_m = evaluate(graph, bits)
        if (actual_y,) + actual_m != expected:
            raise AssertionError('Implicit versus enumerated Boolean path mismatch')
        COUNTS['boolean_worlds'] += 1
        weight = math.prod(p if x else 1 - p for p, x in zip(graph['probs'], bits))
        for j, value in enumerate(expected):
            terms[j].append(weight * value)
    truth = [math.fsum(values) for values in terms]
    reference = infer(proofs, graph['probs'])
    for a, b in zip(truth, [reference['class']] + reference['support']):
        close(a, b)
    return truth


def verify_bounds(bounds, truth, lengths):
    for lo, hi, value in zip(bounds['lower'], bounds['upper'], truth):
        if not lo - TOL <= value <= hi + TOL:
            raise AssertionError(('Invalid deterministic interval', lo, hi, value))
        COUNTS['bound_scalars'] += 1
    total = math.fsum(lengths)
    error = math.fsum(length * abs((lo + hi) / 2 - value)
                      for length, lo, hi, value in zip(lengths, bounds['lower'][1:], bounds['upper'][1:], truth[1:])) / total
    if error > bounds['midpoint_l1_bound'] + TOL:
        raise AssertionError('L1 certificate failed')
    if truth[0] == 0:
        if any(interval != [None, None] for interval in bounds['conditional']):
            raise AssertionError('Zero-class conditional must be null')
    else:
        for interval, value in zip(bounds['conditional'], truth[1:]):
            if not interval[0] - TOL <= value / truth[0] <= interval[1] + TOL:
                raise AssertionError('Conditional bound failed')
    return error


def random_graph(rng):
    n = rng.randint(4, 7)
    states = rng.randint(1, 3)
    pairs = {(u, u + 1) for u in range(n - 1)}
    others = [(u, v) for u in range(n) for v in range(u + 1, n) if (u, v) not in pairs]
    rng.shuffle(others)
    pairs.update(others[:rng.randint(0, min(10 - len(pairs), len(others)))])
    edges = []
    for fact, (u, v) in enumerate(sorted(pairs)):
        # Deterministic transitions here; a separate fixture checks NFA overlap.
        rows = [1 << rng.randrange(states) if rng.random() > .15 else 0 for _ in range(states)]
        edges.append({'u': u, 'v': v, 'fact': fact, 'rel': rows})
    m = len(edges)
    return {'n_nodes': n, 'n_states': states, 'edges': edges,
            'probs': [rng.choice([0., .2, .5, .8, 1.]) for _ in range(m)],
            'lengths': [float(rng.randint(1, 20)) for _ in range(m)],
            'starts': [[0, 0]], 'accepts': [[n - 1, rng.randrange(states)]]}


def parallel_layers(layers):
    edges = []
    for layer in range(layers):
        for branch in range(2):
            edges.append({'u': layer, 'v': layer + 1, 'fact': 2 * layer + branch, 'rel': [1]})
    return {'n_nodes': layers + 1, 'n_states': 1, 'edges': edges,
            'probs': [.5] * (2 * layers), 'lengths': [1.] * (2 * layers),
            'starts': [[0, 0]], 'accepts': [[layers, 0]]}


def run_frontier(graph, proofs, truth, policy, steps=12):
    oracle = Oracle(graph, proofs)
    runner = Frontier(graph, oracle, policy)
    snapshots = []
    last_lower = None
    last_upper = None
    for step in range(steps + 1):
        bounds = runner.bounds()
        error = verify_bounds(bounds, truth, graph['lengths'])
        if last_lower is not None:
            if any(a + TOL < b for a, b in zip(bounds['lower'], last_lower)):
                raise AssertionError('Lower bounds decreased')
            if any(a - TOL > b for a, b in zip(bounds['upper'], last_upper)):
                raise AssertionError('Upper bounds increased')
        last_lower, last_upper = bounds['lower'], bounds['upper']
        if step in [0, 1, 4, 12] or step == steps:
            snapshots.append({'splits': step, 'bounds': bounds, 'actual_midpoint_l1_error': error})
        if step == steps or not runner.step():
            break
    return {'history': runner.history, 'snapshots': snapshots, 'oracle_calls': oracle.calls,
            'final': runner.bounds(), 'actual_splits': len(runner.history)}


def main():
    if OUT.exists():
        raise RuntimeError('Results already exist; no overwrite')
    binding_path = ROOT / 'binding.json'
    binding = json.loads(binding_path.read_text(encoding='utf-8'))
    for name, entry in binding['files'].items():
        path = ROOT / name
        if sha(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
            raise RuntimeError('Frozen source changed: ' + name)
    OUT.mkdir()
    (OUT / 'status.json').write_text(json.dumps({'status': 'running_cpu_only', 'binding': sha(binding_path)}, indent=2), encoding='utf-8')
    rng = random.Random(2026102102)
    rows = []
    for index in range(24):
        budget()
        graph = random_graph(rng)
        validate_graph(graph)
        proofs = explicit_proofs(graph)
        if count_paths(graph) != len(proofs):
            raise AssertionError('Path count mismatch')
        truth = exact_by_worlds(graph, proofs)
        for _ in range(10):
            partial = tuple(rng.choice([-1, 0, 1]) for _ in graph['probs'])
            lower_y, lower_m = evaluate(graph, partial, False)
            upper_y, upper_m = evaluate(graph, partial, True)
            lower, upper = (lower_y,) + lower_m, (upper_y,) + upper_m
            unknown = [e for e, value in enumerate(partial) if value == -1]
            for extension in itertools.product([0, 1], repeat=len(unknown)):
                full = list(partial)
                for e, value in zip(unknown, extension):
                    full[e] = value
                actual = proof_value(proofs, full, False)
                if any(not lo <= value <= hi for lo, value, hi in zip(lower, actual, upper)):
                    raise AssertionError('Partial-world monotonic envelope failed')
                COUNTS['partial_world_extensions'] += 1
        runs = {}
        for policy in ['arclength', 'uniform', 'class']:
            implicit = run_frontier(graph, None, truth, policy)
            runs[policy] = implicit
            if policy == 'arclength':
                matched = run_frontier(graph, proofs, truth, policy)
                if implicit['history'] != matched['history'] or implicit['final'] != matched['final']:
                    raise AssertionError('Matched all-output Shannon equivalence failed')
                COUNTS['matched_history_pairs'] += 1
        for parts in [2, 5]:
            refined = split_graph(graph, parts)
            if count_paths(refined) != count_paths(graph):
                raise AssertionError('Refinement changed accepted derivation count')
            for _ in range(5):
                partial = tuple(rng.choice([-1, 0, 1]) for _ in graph['probs'])
                for optimistic in [False, True]:
                    if evaluate(graph, partial, optimistic) != evaluate(refined, partial, optimistic):
                        raise AssertionError('Refinement Boolean mismatch')
                    COUNTS['refinement_world_cases'] += 1
            refined_run = run_frontier(refined, None, truth, 'arclength')
            if refined_run['history'] != runs['arclength']['history'] or refined_run['final'] != runs['arclength']['final']:
                raise AssertionError('Representation-dependent frontier decision')
            COUNTS['refinement_history_pairs'] += 1
        rows.append({'case': index, 'graph': graph, 'accepted_derivations': len(proofs), 'exact': truth, 'runs': runs})
        COUNTS['random_graphs'] += 1

    # Nondeterministic derivations must not multiply evidence probability.
    nfa = {'n_nodes': 3, 'n_states': 2, 'edges': [
        {'u': 0, 'v': 1, 'fact': 0, 'rel': [3, 0]},
        {'u': 1, 'v': 2, 'fact': 1, 'rel': [1, 1]}],
        'probs': [.8, .7], 'lengths': [1., 1.], 'starts': [[0, 0]], 'accepts': [[2, 0]]}
    nfa_proofs = explicit_proofs(nfa)
    nfa_truth = exact_by_worlds(nfa, nfa_proofs)
    close(nfa_truth[0], .56)
    assert count_paths(nfa) == 2

    cycle = {'n_nodes': 2, 'n_states': 1, 'edges': [
        {'u': 0, 'v': 1, 'fact': 0, 'rel': [1]},
        {'u': 1, 'v': 0, 'fact': 1, 'rel': [1]}],
        'probs': [.5, .5], 'lengths': [1., 1.], 'starts': [[0, 0]], 'accepts': [[1, 0]]}
    rejected = False
    try:
        validate_graph(cycle)
    except ValueError:
        rejected = True
    assert rejected

    # Absorption family: class is certain while branch membership is uncertain.
    short = 8
    skew = {'n_nodes': short + 3, 'n_states': 1,
            'edges': [{'u': 0, 'v': 1, 'fact': 0, 'rel': [1]}] + [
                {'u': 1, 'v': i + 2, 'fact': i + 1, 'rel': [1]} for i in range(short + 1)],
            'probs': [1.] + [.2] * (short + 1), 'lengths': [1.] + [1.] * short + [128.],
            'starts': [[0, 0]], 'accepts': [[node, 0] for node in range(1, short + 3)]}
    skew_proofs = explicit_proofs(skew)
    skew_truth = exact_by_worlds(skew, skew_proofs)
    skew_runs = {policy: run_frontier(skew, None, skew_truth, policy, 1) for policy in ['arclength', 'uniform', 'class']}
    skew_record = {'graph': skew, 'exact': skew_truth, 'runs': skew_runs,
                   'analytic_support_available_without_search': True,
                   'warning': 'Constructed scheduling counterexample, not proof of superiority over analytic or optimized WMC'}

    scaling = []
    for layers in [4, 8, 12, 20, 32]:
        budget()
        graph = parallel_layers(layers)
        tick = time.perf_counter()
        derivations = count_paths(graph)
        y, support = evaluate(graph, [1] * (2 * layers))
        seconds = time.perf_counter() - tick
        assert derivations == 2 ** layers and y == 1 and all(support)
        truth = [.75 ** layers] + [.5 * .75 ** (layers - 1)] * (2 * layers)
        run = run_frontier(graph, None, truth, 'arclength', 12)
        explicit_seconds = None
        if derivations <= 4096:
            tick = time.perf_counter()
            listed = explicit_proofs(graph)
            explicit_seconds = time.perf_counter() - tick
            assert len(listed) == derivations
            matched = run_frontier(graph, listed, truth, 'arclength', 12)
            assert matched['history'] == run['history'] and matched['final'] == run['final']
            COUNTS['matched_history_pairs'] += 1
        scaling.append({'layers': layers, 'physical_edges': 2 * layers, 'accepted_derivations': derivations,
                        'boolean_count_and_support_seconds': seconds, 'explicit_path_listing_seconds': explicit_seconds,
                        'frontier_oracle_calls': run['oracle_calls'], 'final_spatial_width': run['final']['spatial_width'],
                        'exact_class_analytic': truth[0], 'analytic_series_parallel_solution_available': True})

    (OUT / 'random_graphs_and_checks.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (OUT / 'skew_length_fixture.json').write_text(json.dumps(skew_record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (OUT / 'boundary_fixtures.json').write_text(json.dumps({'nfa': nfa, 'nfa_derivations': len(nfa_proofs),
         'nfa_exact_probabilities': nfa_truth, 'physical_cycle_rejected': rejected}, indent=2) + '\n', encoding='utf-8')
    with (OUT / 'scaling.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scaling[0]))
        writer.writeheader()
        writer.writerows(scaling)
    summary = {'status': 'candidate_correctness_pass_nearest_neighbor_increment_not_established',
               'binding_sha256': sha(binding_path), 'counts': COUNTS,
               'max_scalar_error': MAX_ERROR, 'elapsed_seconds': time.perf_counter() - START,
               'matched_all_output_shannon_identical': True,
               'representation_increment_over_old_explicit_path_enumerator': True,
               'originality_established': False, 'new_method_training_go': False,
               'gpu_updates': 0, 'training_updates': 0, 'new_images': 0, 'real_f1': None,
               'completed_utc': datetime.now(timezone.utc).isoformat()}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    (OUT / 'status.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    budget()
    if sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file()) > 20 * 1024 * 1024:
        raise RuntimeError('Output budget exceeded; artifacts preserved')
    print(json.dumps(summary))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if OUT.exists():
            path = OUT / ('error_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json')
            path.write_text(json.dumps({'status': 'failed', 'traceback': traceback.format_exc()}, indent=2), encoding='utf-8')
        raise
