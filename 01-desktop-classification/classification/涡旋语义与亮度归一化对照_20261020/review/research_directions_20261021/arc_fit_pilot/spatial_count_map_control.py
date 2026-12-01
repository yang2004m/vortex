"""Additional fixed analytic control, preregistered before classification output.

Unlike pooled totals, this preserves EACH patch's count at all three sizes.
It does not fit/tune a classifier and does not modify the frozen main run.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import time
import numpy as np

from arc_core import dump_json, sha_file

ROOT = Path(__file__).resolve().parent
PROTO = ROOT / 'spatial_count_map_control_protocol.json'
RESULT = ROOT / 'spatial_count_map_control_result.json'

if sys.argv[1:] == ['--preregister']:
    if PROTO.exists() or RESULT.exists():
        raise RuntimeError('Control already registered or executed')
    if (ROOT / 'repair_v2' / 'results' / 'feature_comparison.csv').exists():
        raise RuntimeError('Cannot claim preregistration after classifier metrics exist')
    dump_json(PROTO, dict(
        utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha_file(Path(__file__)),
        geometry='Four radius16 quarter-circle path components about(64,64)',
        operation='Rotate each component by exactly pi around its own bbox center; do not move it out of its original patch',
        samples_per_component=65, patch_sizes=[32, 64, 128], epsilon=[1., 2.],
        comparisons='Per-patch piece counts, local length/absolute-curvature bag, distance+tangent endpoint connections',
        connection_rule='Endpoint distance <=2*epsilon and tangent dot >=cos(pi/6)',
        classifier_training=False, semantic_labels=False, main_protocol_modified=False,
        not_a_real_image_test=True, preregistered_before_main_classification_output=True))
    print('SPATIAL_COUNT_MAP_CONTROL_REGISTERED')
elif sys.argv[1:] == ['--run']:
    if RESULT.exists():
        raise RuntimeError('Control already executed')
    protocol = json.loads(PROTO.read_text(encoding='utf-8'))
    if sha_file(Path(__file__)) != protocol['source_sha256']:
        raise AssertionError('Control code changed')
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('v2_arc_core', ROOT / 'repair_v2' / 'arc_core.py')
    core = module_from_spec(spec)
    spec.loader.exec_module(core)
    started = time.process_time()
    original, rotated = [], []
    for i in range(4):
        theta = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 65)
        p = 64 + 16 * np.column_stack((np.cos(theta), np.sin(theta)))
        center = (p.max(axis=0) + p.min(axis=0)) / 2
        original.append(p)
        rotated.append(2 * center - p)
    comparisons = []
    for size in protocol['patch_sizes']:
        for eps in protocol['epsilon']:
            bags, maps, attrs = [], [], []
            for curves in (original, rotated):
                pieces = []
                count_map = {}
                for curve in curves:
                    fit = core.fit_grid(curve, size, 0., (eps,))[eps]
                    pieces.extend(fit['pieces'])
                    for piece in fit['pieces']:
                        key = ','.join(str(x) for x in piece['cell'])
                        count_map[key] = count_map.get(key, 0) + 1
                bags.append(pieces)
                maps.append(count_map)
                attrs.append(sorted((p['length'], abs(p['curvature'])) for p in pieces))
            delta = float(np.max(np.abs(np.asarray(attrs[0]) - np.asarray(attrs[1])))) if len(attrs[0]) == len(attrs[1]) else None
            comparisons.append(dict(patch_size=size, tolerance=eps, original_count_map=maps[0],
                                    rotated_count_map=maps[1], count_maps_equal=maps[0] == maps[1],
                                    max_local_attribute_difference=delta,
                                    original_connections=core.nearest_connections(bags[0], eps),
                                    rotated_connections=core.nearest_connections(bags[1], eps)))
    dump_json(RESULT, dict(protocol_sha256=sha_file(PROTO), comparisons=comparisons,
                          cpu_seconds=time.process_time() - started,
                          count_map_equal_in_all_fixed_settings=all(r['count_maps_equal'] for r in comparisons),
                          main_results_unchanged=True,
                          interpretation='If local counts agree but tangent connections differ, a count map alone is noninjective. This does not rule out richer patch orientation/geometry representations.',
                          limitation='Four oracle components; no proof of auroral semantic discrimination.'))
    print(json.dumps(dict(comparisons=len(comparisons), count_maps_equal=[r['count_maps_equal'] for r in comparisons],
                          cpu_seconds=time.process_time() - started)))
else:
    raise SystemExit('Use --preregister then --run')
