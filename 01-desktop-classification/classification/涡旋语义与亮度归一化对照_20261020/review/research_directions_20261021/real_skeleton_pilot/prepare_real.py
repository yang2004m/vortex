import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import csv
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy
import skimage
from PIL import Image
from scipy import ndimage as ndi

from real_core import METHODS, VIEWS, agreement, dump, extract, graph, sha

ROOT = Path(__file__).resolve().parent


def main():
    if (ROOT / 'protocol.json').exists():
        raise RuntimeError('Already frozen')
    study = next(p for p in ROOT.parents if (p / 'results' / 'binding.json').exists())
    legacy = study / 'data' / 'legacy39.json'
    records = json.loads(legacy.read_text(encoding='utf-8'))['records']
    if len(records) != 39 or sum(len(r['boxes']) for r in records) != 45 or len({r['date'] for r in records}) != 28:
        raise AssertionError('Expected historical39/45/28dates')
    binding_sha = 'e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c'
    if sha(study / 'results' / 'binding.json') != binding_sha:
        raise AssertionError('Original binding changed')
    profiles, images, evaluation = [], [], []
    for r in records:
        if sha(r['path']) != r['sha256']:
            raise AssertionError('Source image differs')
        gray = np.asarray(Image.open(r['path']).convert('L'), dtype=float) / 255
        if gray.shape != (r['height'], r['width']):
            raise AssertionError('Image dimensions differ')
        images.append({k: r[k] for k in ('id', 'path', 'sha256', 'width', 'height', 'date', 'group_id')})
        evaluation.append(dict(id=r['id'], boxes=r['boxes'], original_width=r['width'], original_height=r['height'],
                               annotation_source=r['annotation_source']))
        profiles.append(dict(id=r['id'], filename=Path(r['path']).name, date=r['date'],
                             height=r['height'], width=r['width'], min=float(gray.min()), max=float(gray.max()),
                             mean=float(gray.mean()), std=float(gray.std())))
    dump(ROOT / 'images_manifest.json', dict(records=images, contains_boxes=False))
    dump(ROOT / 'evaluation_boxes.json', dict(records=evaluation, use='post-extraction descriptive analysis only, not mask truth'))
    with (ROOT / 'source_profile.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(profiles[0]))
        writer.writeheader()
        writer.writerows(profiles)
    fixtures = {}
    a = np.zeros((15, 15), bool); a[7, 3:12] = True; fixtures['straight'] = (a, 2, 0)
    a = np.eye(15, dtype=bool); fixtures['diagonal'] = (a, 2, 0)
    a = np.zeros((15, 15), bool); a[3, 3:12] = True; a[3:12, 7] = True; fixtures['T'] = (a, 3, 1)
    a = np.zeros((15, 15), bool); a[3, 3:12] = True; a[11, 3:12] = True; a[3:12, 3] = True; a[3:12, 11] = True
    fixtures['closed_loop'] = (a, 0, 0)
    checks = []
    for name, (bone, endpoints, branches) in fixtures.items():
        paths, degree, stats = graph(bone)
        if stats['endpoints'] != endpoints or stats['branch_clusters'] != branches or stats['edge_coverage'] != 1.:
            raise AssertionError((name, stats))
        if name == 'closed_loop' and stats['closed_paths'] != 1:
            raise AssertionError('Closed loop not retained')
        json.dumps(stats, allow_nan=False)
        checks.append(dict(fixture=name, **stats, passed=True))
    y, x = np.mgrid[:128, :128]
    true = np.abs(np.hypot(x - 63.5, y - 63.5) - 29) < .6
    image = .03 + .02 * x / 128 + .8 * ndi.gaussian_filter(true.astype(float), 1.2)
    extraction_checks = []
    for method in METHODS:
        first, foreground, score, stats = extract(image, method)
        second = extract(image, method)[0]
        if not np.array_equal(first, second) or not first.any():
            raise AssertionError('Non-deterministic/empty ring fixture extraction')
        if extract(np.zeros((128, 128)), method)[0].any():
            raise AssertionError('Blank fixture produced skeleton')
        extraction_checks.append(dict(method=method, **stats,
                                      ring_tolerant_repeatability_against_known_ridge=agreement(true, first),
                                      deterministic=True, blank_is_empty=True))
    dump(ROOT / 'preflight.json', dict(status='PASS_local_graph_and_synthetic_sanity', graph_checks=checks,
                                      extraction_checks=extraction_checks, real_extractions_before_freeze=0,
                                      classification_or_model_training=False, cpu_seconds=time.process_time()))
    cases = []
    nominated = [r for r in images if Path(r['path']).stem == 'N20080120G055940']
    cases.extend(nominated)
    for r in sorted(images, key=lambda z: z['sha256']):
        if len(cases) == 4:
            break
        if r['date'] not in {q['date'] for q in cases}:
            cases.append(r)
    arc_source = ROOT.parent / 'arc_fit_pilot' / 'repair_v2' / 'arc_core.py'
    if sha(arc_source) != '8c1e2cae04fbce961c62f0b4f7a32f90f893f4c238ef1c3d70be6cefe5ed21c2':
        raise AssertionError('Expected frozen arc source')
    protocol = dict(
        version=1, name='Real-image skeleton usability, no learned classification or detection evaluation',
        frozen_utc=datetime.now(timezone.utc).isoformat(), images=39, historical_boxes=45, dates=28,
        image_input='Native-size whole grayscale image from PIL L /255; no resize or GT crop',
        independent_test=False, dataset_scope='Previously repeatedly developed historical material only',
        box_rule='Separate file read by evaluate_real only after extraction lock; boxes do not supply skeleton/shape truth',
        methods=list(METHODS), views=list(VIEWS),
        common=dict(field_radius_fraction=.47, center='((W-1)/2,(H-1)/2)',
                    normalize='Within fixed field p01/p99 linear clip; masked local background extension outside field',
                    initial_gaussian_sigma=.8, minimum_foreground_area=24,
                    thinning='skimage Zhang skeletonize', closing=False, artificial_gap_linking=False),
        E0=dict(local_gaussian_sigma=12., variance_floor=.03, clip=3., hysteresis_low=.25, hysteresis_high=.5),
        E1=dict(filter='skimage sato', sigmas=[1., 2., 3.], black_ridges=False,
                scale='divide by within-field response p99.5', hysteresis_low=.15, hysteresis_high=.35),
        graph='8-neighbor; suppress diagonal if either shared orthogonal pixel exists; trace every edge once, split at degree!=2; retain loops and isolates',
        perturbation=dict(gamma07=.7, gamma13=1.3, noise_std=.01, noise_seed='first8 sourceSHA xor2026',
                          spatial_transform=False, recalibrate_per_image_intensity=True),
        stability=dict(metric='Symmetric nearest-skeleton tolerant F1 within3 native pixels; neither view is ground truth',
                       empty_rule='Both empty:null; one empty:F1=0 with undefined precision/recall null',
                       location='whole field and posthoc boxes', endpoint_check=True),
        fitting=dict(scope='Nominal maps only, both methods; all traced paths length>=8',
                     excluded='Shorter paths retained in skeleton/maps and counts, excluded only from arc-fit eligibility',
                     sample_spacing=2., sample_cap=65, tolerances=[1., 2.], min_radius=2.,
                     source=str(arc_source), source_sha256=sha(arc_source),
                     extra_check='Recompute error also at original extracted skeleton vertices; flag dense-point violations without hiding them'),
        posthoc_box_metrics=['skeleton pixels', 'longest within-box traced subpath / box diagonal',
                            'components and endpoints', 'field included fraction', 'repeatability under perturbations'],
        proxy_flags='Empty or no within-box path length>=half box diagonal are descriptive flags, not detection FN or proven extraction failure',
        selected_visual_cases=[dict(id=r['id'], filename=Path(r['path']).name) for r in cases],
        selection_rule='User-discussed N20080120G055940 plus sourceSHA-first images from distinct dates, before extraction',
        visualization=dict(caseplates=4, rows='whole-image/GT-only posthoc detail', columns='raw/E0/E1',
                           extra_figures=1, formats=['png300dpi', 'pdf', 'svg', 'grayscale_png'],
                           no_gallery_or_all39_image_export=True),
        figure_contract=dict(goal='Assess where source image structure is absent, fragmented or branched in fixed skeletons; inspect fit information loss separately',
                             evidence='Fixed caseplates plus per-image perturbation repeatability scatter',
                             style='Image plate plus quantitative paired-method scatter; pixel units, fixed coordinate extents',
                             statistics='39images/28dates; no independent-event or significance claim; no detection F1'),
        limits=dict(cpu_seconds=1200, bytes=100*1024**2, threads=1, preflight_cpu_seconds=time.process_time()),
        original_binding=dict(path=str(study/'results'/'binding.json'), sha256=binding_sha),
        legacy_manifest=dict(path=str(legacy), sha256=sha(legacy)),
        environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, skimage=skimage.__version__),
        sources=['https://scikit-image.org/docs/0.24.x/api/skimage.filters.html#skimage.filters.sato',
                 'https://scikit-image.org/docs/0.24.x/api/skimage.morphology.html#skimage.morphology.skeletonize'],
        stop_rule='One fixed two-extractor pilot; no parameter sweep, human-label edits, neural training, synthetic classifier transfer scores or automatic extension')
    files = ['real_core.py', 'prepare_real.py', 'run_real.py', 'evaluate_real.py', 'render_real.py',
             'images_manifest.json', 'evaluation_boxes.json', 'source_profile.csv', 'preflight.json']
    protocol['frozen_files'] = {name: sha(ROOT/name) for name in files}
    dump(ROOT/'protocol.json', protocol)
    dump(ROOT/'freeze_receipt.json', dict(protocol_sha256=sha(ROOT/'protocol.json'), frozen_files=protocol['frozen_files']))
    print(json.dumps(dict(status='FROZEN', images=39, boxes=45, graph_fixtures=len(checks),
                          protocol_sha256=sha(ROOT/'protocol.json'), cpu_seconds=time.process_time())))


if __name__ == '__main__':
    main()
