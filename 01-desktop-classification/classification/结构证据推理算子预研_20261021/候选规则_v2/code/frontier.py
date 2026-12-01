"""Output-aware Shannon partition; a candidate schedule, not a new WMC claim."""
import math


class Frontier:
    def __init__(self, graph, oracle, policy='arclength'):
        self.graph = graph
        self.oracle = oracle
        self.policy = policy
        self.probs = graph['probs']
        self.lengths = graph['lengths']
        n = len(self.probs)
        if n == 0 or len(self.lengths) != n or any(value <= 0 for value in self.lengths):
            raise ValueError('Frontier requires nonempty positive physical lengths')
        if policy == 'arclength':
            total = math.fsum(self.lengths)
            self.weights = [1.] + [value / total for value in self.lengths]
        elif policy == 'uniform':
            self.weights = [1.] + [1. / n] * n
        elif policy == 'class':
            self.weights = [1.] + [0.] * n
        else:
            raise ValueError('unknown policy')
        assignment = tuple(0 if p == 0 else 1 if p == 1 else -1 for p in self.probs)
        self.leaves = [self.cell(assignment, 1.)]
        self.history = []

    def cell(self, assignment, mass):
        lower = self.oracle(assignment, False)
        upper = self.oracle(assignment, True)
        if any(lo > hi for lo, hi in zip(lower, upper)):
            raise AssertionError('non-monotone oracle')
        return {'assignment': assignment, 'mass': mass, 'lower': lower, 'upper': upper}

    def cell_width(self, cell):
        return math.fsum(weight * (hi - lo) for weight, lo, hi in zip(self.weights, cell['lower'], cell['upper']))

    def bounds(self):
        dimension = len(self.weights)
        lower = [math.fsum(cell['mass'] * cell['lower'][j] for cell in self.leaves) for j in range(dimension)]
        upper = [math.fsum(cell['mass'] * cell['upper'][j] for cell in self.leaves) for j in range(dimension)]
        # Summed disjoint-world masses can be 1 +/- a few floating ulps.
        lower = [min(1., max(0., x)) for x in lower]
        upper = [min(1., max(0., x)) for x in upper]
        total = math.fsum(self.lengths)
        spatial_width = math.fsum(length * (hi - lo) for length, lo, hi in zip(self.lengths, lower[1:], upper[1:])) / total
        conditional = []
        if upper[0] == 0:
            conditional = [[None, None] for _ in self.lengths]
            conditional_width = None
        else:
            for lo, hi in zip(lower[1:], upper[1:]):
                conditional.append([lo / upper[0], min(1., hi / lower[0]) if lower[0] > 0 else 1.])
            conditional_width = math.fsum(length * (hi - lo) for length, (lo, hi) in zip(self.lengths, conditional)) / total
        return {'lower': lower, 'upper': upper, 'spatial_width': spatial_width,
                'midpoint_l1_bound': spatial_width / 2,
                'conditional': conditional, 'conditional_width': conditional_width,
                'leaf_count': len(self.leaves)}

    def step(self):
        # Canonical assignments/physical IDs provide deterministic tie breaking.
        candidates = [(cell['mass'] * self.cell_width(cell), cell['assignment'], i)
                      for i, cell in enumerate(self.leaves) if self.cell_width(cell) > 0]
        if not candidates:
            return False
        _, _, index = max(candidates, key=lambda item: (item[0], tuple(-x for x in item[1])))
        cell = self.leaves[index]
        before = self.cell_width(cell)
        best = None
        for fact, value in enumerate(cell['assignment']):
            if value != -1:
                continue
            children = []
            expected = 0.
            for observed, probability in [(0, 1 - self.probs[fact]), (1, self.probs[fact])]:
                if probability == 0:
                    continue
                assignment = list(cell['assignment'])
                assignment[fact] = observed
                child = self.cell(tuple(assignment), cell['mass'] * probability)
                children.append(child)
                expected += probability * self.cell_width(child)
            gain = before - expected
            candidate = (gain, -fact, children)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            raise AssertionError('uncertain output with no unknown fact')
        _, negative_fact, children = best
        fact = -negative_fact
        self.history.append({'assignment': list(cell['assignment']), 'fact': fact,
                             'mass': cell['mass'], 'expected_weighted_width_gain': best[0]})
        self.leaves[index:index + 1] = children
        return True

    def run(self, budget):
        for _ in range(budget):
            if not self.step():
                break
        return self.bounds()
