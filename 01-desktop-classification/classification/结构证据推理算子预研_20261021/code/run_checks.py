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

from evidence_core import enumerate_worlds, infer, normalize, probability_of_proof, retained_bounds, resolve_fragments

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results'
START = time.perf_counter()
TOL = 1e-11
COUNTS = {'exhaustive_cases': 0, 'random_cases': 0, 'world_assignments_enumerated': 0,
          'scalar_comparisons': 0, 'bound_intervals_checked': 0, 'duplicate_variants': 0,
          'fragment_variants': 0, 'named_fixtures': 0}
MAX_ERROR = 0.0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_budget():
    if time.perf_counter() - START > 120:
        raise RuntimeError('Frozen cooperative CPU wall-time budget exceeded')


def close(actual, expected):
    global MAX_ERROR
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise AssertionError(('null mismatch', actual, expected))
        return
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise AssertionError('nonfinite result')
    error = abs(actual - expected)
    MAX_ERROR = max(MAX_ERROR, error)
    COUNTS['scalar_comparisons'] += 1
    if error > TOL:
        raise AssertionError((actual, expected, error))


def equal_outputs(actual, expected):
    close(actual['class'], expected['class'])
    for key in ['support', 'conditional']:
        for a, b in zip(actual[key], expected[key]):
            close(a, b)


def contains(interval, truth):
    if truth is None:
        if interval != [None, None]:
            raise AssertionError(('expected null interval', interval))
        return
    lo, hi = interval
    if not (math.isfinite(lo) and math.isfinite(hi) and lo - TOL <= truth <= hi + TOL):
        raise AssertionError(('bound failure', interval, truth))
    COUNTS['bound_intervals_checked'] += 1


def validate_case(proofs, q, extended):
    check_budget()
    actual = infer(proofs, q)
    reference = enumerate_worlds(proofs, q)
    COUNTS['world_assignments_enumerated'] += 1 << len(q)
    equal_outputs(actual, reference)
    for e, value in enumerate(actual['support']):
        if not -TOL <= value <= min(q[e], actual['class']) + TOL:
            raise AssertionError('Support event implication failed')
    if extended:
        variants = [proofs + proofs, proofs + proofs[:1] * 5]
        for duplicate in variants:
            equal_outputs(infer(duplicate, q), actual)
            COUNTS['duplicate_variants'] += 1
        for count in [1, 2, 5]:
            parent = {(e, part): e for e in range(len(q)) for part in range(count)}
            fragments = [[(e, part) for e in range(len(q)) if proof & (1 << e) for part in range(count)] for proof in proofs]
            equal_outputs(infer(resolve_fragments(fragments, parent), q), actual)
            COUNTS['fragment_variants'] += 1
        for k in sorted({0, 1, math.ceil(len(proofs) / 2), len(proofs)}):
            bounds = retained_bounds(proofs, q, k)
            contains(bounds['class'], reference['class'])
            for e in range(len(q)):
                contains(bounds['support'][e], reference['support'][e])
                contains(bounds['conditional'][e], reference['conditional'][e])
    return actual


def main():
    if OUT.exists():
        raise RuntimeError('Results already exist; no overwrite/replay without separate record')
    binding_path = ROOT / 'binding.json'
    binding = json.loads(binding_path.read_text(encoding='utf-8'))
    for name, expected in binding['files'].items():
        path = ROOT / name
        if sha(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise RuntimeError('Frozen file changed: ' + name)
    OUT.mkdir()
    started = {'status': 'running_cpu_symbolic_checks', 'started_utc': datetime.now(timezone.utc).isoformat(),
               'binding_sha256': sha(binding_path), 'gpu_updates': 0, 'training_updates': 0}
    (OUT / 'status.json').write_text(json.dumps(started, indent=2) + '\n', encoding='utf-8')

    fixtures = []
    overlap = validate_case([0b011, 0b101], [.5, .5, .5], True)
    close(overlap['class'], .375)
    wrong_noisy_or = 1 - (1 - .25) ** 2
    if abs(wrong_noisy_or - overlap['class']) < .05:
        raise AssertionError('Expected deliberately-invalid baseline to differ')
    fixtures.append({'name': 'overlapping_proofs', 'correct_class': overlap['class'],
                     'invalid_independent_proof_noisy_or': wrong_noisy_or,
                     'note': 'Invalid baseline; not a ProbLog/Scallop comparison'})

    absorbed = validate_case([0b01, 0b11], [.8, .7], True)
    retained = infer([0b01], [.8, .7])
    wrong_projection = infer(list(normalize([0b01, 0b11])), [.8, .7])
    close(absorbed['class'], .8)
    close(absorbed['support'][1], .56)
    close(wrong_projection['support'][1], 0)
    close(absorbed['class'] - retained['class'], 0)
    fixtures.append({'name': 'absorbed_proof_support', 'class': absorbed['class'],
                     'support_b': absorbed['support'][1], 'conditional_support_b': absorbed['conditional'][1],
                     'class_residual_after_A': absorbed['class'] - retained['class'],
                     'support_b_residual': absorbed['support'][1] - retained['support'][1],
                     'invalid_class_projection_support_b': wrong_projection['support'][1]})

    presence = validate_case([0b011, 0b100], [.5, .5, .5], True)
    presence_and_y = .5 * (.5 + .5 - .5 * .5)
    close(presence['support'][1], .25)
    close(presence_and_y, .375)
    fixtures.append({'name': 'presence_not_support', 'participation_b': presence['support'][1],
                     'presence_b_and_Y': presence_and_y})

    epsilon = 1e-5
    grad = (infer([1, 3], [.8, .7 + epsilon])['class'] - infer([1, 3], [.8, .7 - epsilon])['class']) / (2 * epsilon)
    close(grad, 0)
    fixtures.append({'name': 'classification_gradient_not_support', 'gradient_b': grad,
                     'participation_b': absorbed['support'][1]})

    parent = {'a': 0, 'b0': 1, 'b1': 1}
    aliased = infer(resolve_fragments([['a', 'b0', 'b1']], parent), [.8, .7])
    independent = infer([0b111], [.8, .7, .7])
    close(aliased['class'], .56)
    close(independent['class'], .392)
    fixtures.append({'name': 'fragment_aliasing', 'aliased_class': aliased['class'],
                     'invalid_independent_children_class': independent['class'],
                     'known_parent_correspondence_required': True})

    repaired_whole = .8 * math.sqrt(.7) ** 2
    repaired_child = math.sqrt(.7)
    close(repaired_whole, .56)
    if abs(repaired_child - .7) < .1:
        raise AssertionError('Expected probability-root repair to change partial event')
    fixtures.append({'name': 'root_probability_repair_not_general', 'whole_event': repaired_whole,
                     'original_partial_fact': .7, 'changed_partial_fact': repaired_child})

    forward, reverse = (0, 1, 2), (2, 1, 0)
    accepted = lambda path: path == (0, 1, 2)
    if not accepted(forward) or accepted(reverse):
        raise AssertionError('Deterministic order gate failed')
    # The accepted status comes from this external gate, not from WMC.
    forced_same_events = infer([sum(1 << e for e in forward)], [.5] * 3)['class']
    forced_reverse = infer([sum(1 << e for e in reverse)], [.5] * 3)['class']
    close(forced_same_events, forced_reverse)
    fixtures.append({'name': 'order_gate_required', 'forward_accepted': accepted(forward),
                     'reverse_accepted': accepted(reverse), 'same_fact_set_event_equal': True,
                     'wmc_learns_order': False})

    zero = validate_case([1], [0.0], True)
    if zero['conditional'] != [None]:
        raise AssertionError('Impossible condition must be null')
    fixtures.append({'name': 'zero_probability_null', **zero})
    COUNTS['named_fixtures'] = len(fixtures)

    # All monotone-DNF families over nonempty conjunctions on three facts.
    for family in range(1 << 7):
        proofs = [mask for mask in range(1, 8) if family & (1 << (mask - 1))]
        for q in itertools.product([0., .5, 1.], repeat=3):
            validate_case(proofs, list(q), False)
            COUNTS['exhaustive_cases'] += 1

    rng = random.Random(20261021)
    random_rows = []
    for case in range(96):
        n = rng.randint(4, 12)
        q = [rng.random() for _ in range(n)]
        if case % 5 == 0:
            q[case % n] = 0.0
        if case % 7 == 0:
            q[(case + 1) % n] = 1.0
        proofs = []
        for _ in range(rng.randint(0, 24)):
            selected = rng.sample(range(n), rng.randint(1, min(n, 6)))
            proofs.append(sum(1 << e for e in selected))
        actual = validate_case(proofs, q, True)
        random_rows.append({'case': case, 'fact_count': n, 'proofs': proofs, 'q': q, 'result': actual})
        COUNTS['random_cases'] += 1

    scaling = []
    for pairs in [2, 4, 6, 8, 10]:
        expected = 1 - .75 ** pairs
        for order in ['grouped', 'interleaved']:
            check_budget()
            proofs = [(1 << i) | (1 << (pairs + i)) if order == 'grouped'
                      else (1 << (2 * i)) | (1 << (2 * i + 1)) for i in range(pairs)]
            tick = time.perf_counter()
            result = infer(proofs, [.5] * (pairs * 2))
            seconds = time.perf_counter() - tick
            close(result['class'], expected)
            scaling.append({'pairs': pairs, 'order': order, 'class_probability': result['class'],
                            'class_bdd_nodes': result['class_bdd_nodes'], 'joint_bdd_nodes': result['joint_bdd_nodes'],
                            'seconds_observed': seconds})

    (OUT / 'fixtures.json').write_text(json.dumps(fixtures, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (OUT / 'random_cases_and_results.json').write_text(json.dumps(random_rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (OUT / 'scaling.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scaling[0]))
        writer.writeheader()
        writer.writerows(scaling)
    summary = {**started, 'status': 'correctness_pass_known_baseline_not_novel_method',
               'counts': COUNTS, 'max_absolute_error': MAX_ERROR,
               'elapsed_seconds': time.perf_counter() - START,
               'new_images': 0, 'real_f1': None, 'originality_established': False,
               'next_training_authorized_by_this_result': False,
               'class_certificate_does_not_certify_support': True,
               'new_algorithm_completed': False,
               'completed_utc': datetime.now(timezone.utc).isoformat()}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (OUT / 'status.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    check_budget()
    if sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file()) > 20 * 1024 * 1024:
        raise RuntimeError('Output size limit exceeded; outputs preserved')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        error = {'status': 'failed', 'utc': datetime.now(timezone.utc).isoformat(), 'traceback': traceback.format_exc()}
        if OUT.exists():
            (OUT / ('error_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json')).write_text(
                json.dumps(error, indent=2), encoding='utf-8')
        raise
