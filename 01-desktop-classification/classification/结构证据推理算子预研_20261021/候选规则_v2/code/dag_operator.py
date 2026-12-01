"""Boolean all-support propagation on a physical DAG and a finite automaton.

This is a symbolic-reachability baseline, not a probabilistic path-sum.  One
``fact`` identifies one latent physical fact even when several edges alias it.
Probabilities and physical lengths are validated metadata; ``evaluate`` takes a
world (or a lower/upper partial-world completion) and returns Boolean queries.

The graph schema is:
    n_nodes: nonnegative int
    n_states: positive int
    probs, lengths: equal-length sequences, indexed by physical fact
    edges: {u, v, fact, rel}, where rel[q] is a destination-state bitmask
    starts, accepts: sequences of (physical_node, automaton_state)

The physical graph must be a DAG, including edges with an empty state relation.
Zero-edge accepted paths are allowed when a start configuration is accepting.
They make the class true but contribute no curve support.
"""

from collections import deque
from copy import deepcopy
import math
from numbers import Real


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))
    return value


def _sequence(value, name):
    if not isinstance(value, (list, tuple)):
        raise ValueError("{} must be a list or tuple".format(name))
    return value


def _configurations(values, name, n_nodes, n_states):
    configurations = []
    seen = set()
    for index, pair in enumerate(_sequence(values, name)):
        _sequence(pair, "{}[{}]".format(name, index))
        if len(pair) != 2:
            raise ValueError("{} entries must have two integers".format(name))
        node = _integer(pair[0], "{} node".format(name))
        state = _integer(pair[1], "{} state".format(name))
        if node >= n_nodes or state >= n_states:
            raise ValueError("{} configuration is outside the graph".format(name))
        # Repeated declarations are the same start/end configuration, not a
        # new automaton derivation or a new independent observation.
        configuration = (node, state)
        if configuration not in seen:
            configurations.append(configuration)
            seen.add(configuration)
    return tuple(configurations)


def _prepare(graph):
    if not isinstance(graph, dict):
        raise ValueError("graph must be a dict")
    required = ("n_nodes", "n_states", "probs", "lengths", "edges", "starts", "accepts")
    if any(key not in graph for key in required):
        raise ValueError("graph is missing a required schema field")
    n_nodes = _integer(graph["n_nodes"], "n_nodes")
    n_states = _integer(graph["n_states"], "n_states", 1)
    probabilities = _sequence(graph["probs"], "probs")
    lengths = _sequence(graph["lengths"], "lengths")
    if len(probabilities) != len(lengths):
        raise ValueError("probs and lengths must have one entry per physical fact")
    for probability in probabilities:
        if (isinstance(probability, bool) or not isinstance(probability, Real)
                or not math.isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError("physical-fact probabilities must be finite in [0, 1]")
    for length in lengths:
        if (isinstance(length, bool) or not isinstance(length, Real)
                or not math.isfinite(length) or length <= 0):
            raise ValueError("physical-fact lengths must be finite and positive")

    n_facts = len(probabilities)
    outgoing = [[] for _ in range(n_nodes)]
    indegree = [0] * n_nodes
    for index, edge in enumerate(_sequence(graph["edges"], "edges")):
        if not isinstance(edge, dict) or any(key not in edge for key in ("u", "v", "fact", "rel")):
            raise ValueError("every edge needs u, v, fact, and rel")
        u = _integer(edge["u"], "edge u")
        v = _integer(edge["v"], "edge v")
        fact = _integer(edge["fact"], "edge fact")
        if u >= n_nodes or v >= n_nodes or fact >= n_facts:
            raise ValueError("edge {} refers outside the graph/fact table".format(index))
        relation = _sequence(edge["rel"], "edge rel")
        if len(relation) != n_states:
            raise ValueError("rel must contain one bitmask row per automaton state")
        rows = []
        for row in relation:
            _integer(row, "relation bitmask")
            if row >= 1 << n_states:
                raise ValueError("relation bitmask contains an unknown state")
            rows.append(row)
        outgoing[u].append((v, fact, tuple(rows)))
        indegree[v] += 1

    queue = deque(node for node, degree in enumerate(indegree) if degree == 0)
    topological = []
    while queue:
        u = queue.popleft()
        topological.append(u)
        for v, _fact, _relation in outgoing[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    if len(topological) != n_nodes:
        raise ValueError("physical graph must be a DAG; a directed cycle was found")

    starts = _configurations(graph["starts"], "starts", n_nodes, n_states)
    accepts = _configurations(graph["accepts"], "accepts", n_nodes, n_states)
    return n_states, n_facts, tuple(topological), outgoing, starts, accepts


def validate_graph(graph):
    """Validate the full schema and return a physical-node topological order.

    Rejects physical cycles even if their automaton product would be acyclic.
    No inference, mutation, path enumeration, or probability calibration occurs.
    """
    return _prepare(graph)[2]


def _set_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def evaluate(graph, assignment, optimistic=False):
    """Return ``(class_bit, support_bits_by_physical_fact)`` without paths.

    ``assignment[e]`` is -1, 0, or 1.  Unknown facts (-1) are all completed to
    false for ``optimistic=False`` and true for ``optimistic=True``.  Monotonicity
    makes these pointwise lower/upper worlds for each Boolean output; this is
    not a numerical probability bound until weighted worlds are integrated by
    a separate, correct WMC procedure.  All aliases read the same assignment.
    """
    n_states, n_facts, topological, outgoing, starts, accepts = _prepare(graph)
    _sequence(assignment, "assignment")
    if len(assignment) != n_facts:
        raise ValueError("assignment must have one value per physical fact")
    if not isinstance(optimistic, bool):
        raise ValueError("optimistic must be a bool")
    enabled = []
    for value in assignment:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 0, 1):
            raise ValueError("assignment values must be integers -1, 0, or 1")
        enabled.append(optimistic if value == -1 else value == 1)

    prefix = [0] * graph["n_nodes"]
    suffix = [0] * graph["n_nodes"]
    for node, state in starts:
        prefix[node] |= 1 << state
    for node, state in accepts:
        suffix[node] |= 1 << state

    for u in topological:
        active = prefix[u]
        if not active:
            continue
        for v, fact, rows in outgoing[u]:
            if enabled[fact]:
                destinations = 0
                for state in _set_bits(active):
                    destinations |= rows[state]
                prefix[v] |= destinations

    for u in reversed(topological):
        for v, fact, rows in outgoing[u]:
            if enabled[fact] and suffix[v]:
                for state in range(n_states):
                    if rows[state] & suffix[v]:
                        suffix[u] |= 1 << state

    class_bit = int(any(prefix[node] & (1 << state) for node, state in accepts))
    support = [0] * n_facts
    for u in topological:
        active = prefix[u]
        if not active:
            continue
        for v, fact, rows in outgoing[u]:
            if not enabled[fact] or support[fact] or not suffix[v]:
                continue
            if any(rows[state] & suffix[v] for state in _set_bits(active)):
                support[fact] = 1
    return class_bit, tuple(support)


def split_graph(graph, parts=2):
    """Insert artificial degree-two nodes with identity state transitions.

    Only identity refinement is supported: the first ``parts-1`` pieces have
    an identity relation, the last has the original edge relation.  All pieces
    alias the original latent fact.  Physical ``lengths`` stay unchanged, so a
    length-weighted fact support is not multiplied by the number of pieces.
    Existing start/accept declarations and their order are copied unchanged.
    This is not curve fitting, automatic parent matching, or a demonstration
    that arbitrary geometric segment classifiers obey a composition law.
    """
    n_states, _n_facts, _order, _outgoing, _starts, _accepts = _prepare(graph)
    _integer(parts, "parts", 1)
    result = deepcopy(graph)
    if parts == 1:
        return result
    identity = [1 << state for state in range(n_states)]
    next_node = graph["n_nodes"]
    new_edges = []
    for edge in graph["edges"]:
        chain = [edge["u"]]
        chain.extend(range(next_node, next_node + parts - 1))
        next_node += parts - 1
        chain.append(edge["v"])
        for part in range(parts):
            piece = deepcopy(edge)
            piece["u"] = chain[part]
            piece["v"] = chain[part + 1]
            piece["fact"] = edge["fact"]
            piece["rel"] = list(edge["rel"]) if part == parts - 1 else list(identity)
            new_edges.append(piece)
    result["n_nodes"] = next_node
    result["edges"] = new_edges
    return result


def count_paths(graph):
    """Count accepted all-facts-on product-DAG derivations using integer DP.

    Distinct edge-list entries and automaton transition sequences count as
    distinct derivations; duplicate start/accept declarations do not.  An
    accepted zero-edge derivation counts once.  This count is not a WMC,
    probability, distinct-support count, or count of independent evidence.
    Python integers retain the full count without fixed-width overflow.
    """
    n_states, _n_facts, topological, outgoing, starts, accepts = _prepare(graph)
    counts = [[0] * n_states for _ in range(graph["n_nodes"])]
    for node, state in starts:
        counts[node][state] += 1
    for u in topological:
        for v, _fact, rows in outgoing[u]:
            for state, count in enumerate(counts[u]):
                if count:
                    for destination in _set_bits(rows[state]):
                        counts[v][destination] += count
    return sum(counts[node][state] for node, state in accepts)
