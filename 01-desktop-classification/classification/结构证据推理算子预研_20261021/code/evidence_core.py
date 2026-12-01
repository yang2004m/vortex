"""Known monotone-DNF / ROBDD baseline. No novelty or natural semantics claim."""
import math
from functools import lru_cache


def normalize(clauses):
    """Boolean absorption is valid for ONE query; build support queries first."""
    clauses = sorted(set(clauses), key=lambda value: (value.bit_count(), value))
    minimal = []
    for clause in clauses:
        if not any((previous & clause) == previous for previous in minimal):
            minimal.append(clause)
    return tuple(sorted(minimal))


def probability_of_proof(mask, q):
    return math.prod(p for i, p in enumerate(q) if mask & (1 << i))


def query_clauses(proofs, n):
    """Preserve original explanation memberships before Boolean projection."""
    return [list(proofs)] + [
        [proof for proof in proofs if proof & (1 << e)] for e in range(n)
    ]


class BDD:
    """Reduced ordered BDD with fixed variable order 0..n-1, exact WMC."""
    def __init__(self):
        self.nodes = [None, None]
        self.unique = {}
        self.memo = {}

    def compile(self, clauses):
        clauses = normalize(clauses)
        if not clauses:
            return 0
        if clauses[0] == 0:
            return 1
        if clauses in self.memo:
            return self.memo[clauses]
        union = 0
        for clause in clauses:
            union |= clause
        bit = union & -union
        variable = bit.bit_length() - 1
        low = self.compile([clause for clause in clauses if not clause & bit])
        high = self.compile([clause & ~bit for clause in clauses])
        if low == high:
            result = low
        else:
            key = (variable, low, high)
            result = self.unique.get(key)
            if result is None:
                result = len(self.nodes)
                self.nodes.append(key)
                self.unique[key] = result
        self.memo[clauses] = result
        return result

    def probabilities(self, roots, q):
        @lru_cache(None)
        def visit(node):
            if node < 2:
                return float(node)
            variable, low, high = self.nodes[node]
            return (1 - q[variable]) * visit(low) + q[variable] * visit(high)
        return [visit(root) for root in roots]

    def reachable_nodes(self, roots):
        seen = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node < 2 or node in seen:
                continue
            seen.add(node)
            stack.extend(self.nodes[node][1:])
        return len(seen)


def infer(proofs, q):
    n = len(q)
    if any(not 0 <= p <= 1 or not math.isfinite(p) for p in q):
        raise ValueError('Invalid physical-fact probability')
    if any(mask < 0 or mask >= 1 << n for mask in proofs):
        raise ValueError('Unknown physical-fact bit')
    bdd = BDD()
    roots = [bdd.compile(clauses) for clauses in query_clauses(proofs, n)]
    values = bdd.probabilities(roots, q)
    y, support = values[0], values[1:]
    conditional = [value / y for value in support] if y > 0 else [None] * n
    return {
        'class': y, 'support': support, 'conditional': conditional,
        'class_bdd_nodes': bdd.reachable_nodes(roots[:1]),
        'joint_bdd_nodes': bdd.reachable_nodes(roots),
    }


def enumerate_worlds(proofs, q):
    """Independent reference: enumerate assignments and active original proofs."""
    n = len(q)
    y_terms = []
    support_terms = [[] for _ in range(n)]
    for world in range(1 << n):
        weight = math.prod(p if world & (1 << i) else 1 - p for i, p in enumerate(q))
        if weight == 0:
            continue
        active = [proof for proof in proofs if (proof & world) == proof]
        if not active:
            continue
        y_terms.append(weight)
        support = 0
        for proof in active:
            support |= proof
        for i in range(n):
            if support & (1 << i):
                support_terms[i].append(weight)
    y = math.fsum(y_terms)
    support = [math.fsum(terms) for terms in support_terms]
    return {
        'class': y, 'support': support,
        'conditional': [value / y for value in support] if y > 0 else [None] * n,
    }


def retained_bounds(proofs, q, k):
    ranked = sorted(enumerate(proofs), key=lambda pair: (-probability_of_proof(pair[1], q), pair[0]))
    retained = [mask for _, mask in ranked[:k]]
    omitted = [mask for _, mask in ranked[k:]]
    lower = infer(retained, q)
    upper_y = min(1.0, lower['class'] + math.fsum(probability_of_proof(mask, q) for mask in omitted))
    upper_e = [
        min(q[e], upper_y, lower['support'][e] + math.fsum(
            probability_of_proof(mask, q) for mask in omitted if mask & (1 << e)
        )) for e in range(len(q))
    ]
    conditional = []
    for e in range(len(q)):
        if upper_y == 0:
            conditional.append([None, None])
        else:
            conditional.append([
                lower['support'][e] / upper_y,
                min(1.0, upper_e[e] / lower['class']) if lower['class'] > 0 else 1.0,
            ])
    return {'class': [lower['class'], upper_y],
            'support': [[lo, hi] for lo, hi in zip(lower['support'], upper_e)],
            'conditional': conditional}


def resolve_fragments(fragment_proofs, parent):
    """Fragments alias one latent fact, not independent Bernoulli observations."""
    result = []
    for fragments in fragment_proofs:
        mask = 0
        for fragment in fragments:
            mask |= 1 << parent[fragment]
        result.append(mask)
    return result
