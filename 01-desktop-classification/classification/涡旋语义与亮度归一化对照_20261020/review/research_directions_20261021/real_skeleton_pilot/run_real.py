import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import csv
import gzip
import importlib.util
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image

from real_core import METHODS, VIEWS, array_sha, dump, extract, flatten_paths, graph, sha, transform

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'


def csv_write(path, rows):
    if not rows:
        raise ValueError('Expected nonempty table')
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def frozen():
    p = json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    receipt = json.loads((ROOT/'freeze_receipt.json').read_text(encoding='utf-8'))
    if sha(ROOT/'protocol.json') != receipt['protocol_sha256']:
        raise AssertionError('Protocol changed')
    for name, value in p['frozen_files'].items():
        if sha(ROOT/name) != value:
            raise AssertionError(f'Source changed: {name}')
    if sha(p['original_binding']['path']) != p['original_binding']['sha256']:
        raise AssertionError('Original binding changed')
    if sha(p['fitting']['source']) != p['fitting']['source_sha256']:
        raise AssertionError('Arc dependency changed')
    return p


def load_arc(protocol):
    spec = importlib.util.spec_from_file_location('frozen_arc', protocol['fitting']['source'])
    arc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arc)
    return arc


def dense_residual(points, source_s, pieces):
    max_error, bad, covered = 0., 0, np.zeros(len(points), dtype=bool)
    errors = np.zeros(len(points))
    for piece in pieces:
        use = (source_s >= piece['source_s_start'] - 1e-9) & (source_s <= piece['source_s_end'] + 1e-9)
        q = points[use]
        if not len(q):
            continue
        a, b = np.asarray(piece['start']), np.asarray(piece['end'])
        if piece['kind'] == 'line':
            v = b-a
            t = np.clip((q-a)@v/(v@v), 0, 1)
            error = np.linalg.norm(q-a-t[:, None]*v, axis=1)
        else:
            c, r = np.asarray(piece['center']), piece['radius']
            theta = np.mod(np.sign(piece['sweep'])*(np.arctan2(q[:, 1]-c[1], q[:, 0]-c[0])-piece['start_angle']), 2*np.pi)
            theta[np.abs(theta-2*np.pi)<1e-8] = 0.
            radial = abs(np.linalg.norm(q-c, axis=1)-r)
            endpoints = np.minimum(np.linalg.norm(q-a, axis=1), np.linalg.norm(q-b, axis=1))
            error = np.where(theta<=abs(piece['sweep'])+1e-8, radial, endpoints)
        errors[use] = np.maximum(errors[use], error)
        covered[use] = True
    if not covered.all():
        raise AssertionError('Dense source interval coverage missing')
    return errors


def main():
    protocol = frozen()
    if OUT.exists():
        raise RuntimeError('Results already exist; no silent rerun')
    OUT.mkdir()
    (OUT/'maps').mkdir()
    started = time.monotonic()
    def guard(stage):
        cpu = time.process_time()+protocol['limits']['preflight_cpu_seconds']
        size = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if cpu > protocol['limits']['cpu_seconds'] or size > protocol['limits']['bytes']:
            raise RuntimeError('Fixed CPU/artifact budget reached')
        dump(OUT/'status.json', dict(status='running', stage=stage, cpu_seconds=cpu,
                                    wall_seconds=time.monotonic()-started, bytes=size))
    arc = load_arc(protocol)
    images = json.loads((ROOT/'images_manifest.json').read_text(encoding='utf-8'))['records']
    all_stats, fit_stats, input_log = [], [], []
    with gzip.open(OUT/'arc_fits.jsonl.gz', 'wt', encoding='utf-8') as fit_file:
        for image_i, record in enumerate(images):
            if sha(record['path']) != record['sha256']:
                raise AssertionError('Input image SHA differs')
            gray = np.asarray(Image.open(record['path']).convert('L'), dtype=float)/255
            arrays = {'gray':np.asarray(np.rint(gray*255), dtype=np.uint8)}
            for view in VIEWS:
                actual = transform(gray, view, record['sha256'])
                input_log.append(dict(id=record['id'], view=view, input_sha256=array_sha(actual)))
                for method in METHODS:
                    bone, foreground, score, estats = extract(actual, method)
                    paths, degree, gstats = graph(bone)
                    key = method+'__'+view
                    arrays[key+'__skeleton'] = bone
                    arrays[key+'__degree'] = degree
                    all_stats.append(dict(id=record['id'], filename=Path(record['path']).name,
                                          date=record['date'], method=method, view=view, **estats, **gstats))
                    if view != 'nominal':
                        continue
                    arrays[key+'__score'] = score.astype(np.float16)
                    arrays[key+'__foreground'] = foreground
                    arrays[key+'__points'], arrays[key+'__offsets'] = flatten_paths(paths)
                    for path_i, points in enumerate(paths):
                        points = points.astype(float)
                        source_length = arc.length(points) if len(points)>1 else 0.
                        if source_length < 8:
                            continue
                        d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
                        source_s = d/d[-1]
                        n = min(65, max(2, int(np.ceil(source_length/2))+1))
                        sampled, sample_s = arc.resample(points, n, source_s)
                        fits = arc.fit_path(sampled, (1., 2.), sample_s)
                        for eps, fit in fits.items():
                            error = dense_residual(points, source_s, fit['pieces'])
                            key_fit = f"{record['id']}/{method}/{path_i}/e{eps}"
                            fit_file.write(json.dumps(dict(key=key_fit, id=record['id'], method=method,
                                                          path_index=path_i, tolerance=eps, **fit), allow_nan=False)+'\n')
                            fit_stats.append(dict(key=key_fit, id=record['id'], method=method, path_index=path_i,
                                                  tolerance=eps, source_points=len(points), fit_points=n,
                                                  source_length=source_length, pieces=fit['count'],
                                                  sampled_max_error=fit['max_error'], dense_max_error=float(error.max()),
                                                  dense_violating_fraction=float(np.mean(error>eps+1e-8)),
                                                  fitted_length=sum(p['length'] for p in fit['pieces']),
                                                  projection_backtrack=sum(p['projection_backtrack'] for p in fit['pieces'])))
            np.savez_compressed(OUT/'maps'/f"{record['id']}.npz", **arrays)
            guard(f'image_{image_i+1}_of_39')
            print(f"IMAGE {image_i+1}/39 CPU {time.process_time():.1f}s", flush=True)
    csv_write(OUT/'graph_metrics.csv', all_stats)
    csv_write(OUT/'arc_metrics.csv', fit_stats)
    dump(OUT/'actual_inputs.json', dict(records=input_log, contains_GT=False, neural_model_calls=0))
    frozen()
    locked = {str(p.relative_to(OUT)).replace('\\','/'):dict(sha256=sha(p), bytes=p.stat().st_size)
              for p in OUT.rglob('*') if p.is_file() and p.name != 'status.json'}
    dump(OUT/'extraction_lock.json', dict(protocol_sha256=sha(ROOT/'protocol.json'),
                                        complete_whole_image_maps=312, nominal_graphs=78,
                                        source_path_fit_records=len(fit_stats), files=locked,
                                        evaluation_boxes_loaded_by_extractor=False))
    guard('whole_image_extraction_locked_before_box_analysis')
    from evaluate_real import evaluate
    evaluate(ROOT, protocol, arc)
    guard('local_numeric_and_posthoc_box_analysis_complete')
    from render_real import render
    render(ROOT, protocol)
    frozen()
    guard('figures_rendered_pending_actual_visual_QA')
    dump(OUT/'status.json', dict(status='computations_complete_pending_actual_visual_QA',
                                cpu_seconds=time.process_time()+protocol['limits']['preflight_cpu_seconds'],
                                wall_seconds=time.monotonic()-started, whole_image_extractions=312,
                                independent=False, deep_training_updates=0, real_detection_f1=False))
    print(json.dumps(json.loads((OUT/'status.json').read_text(encoding='utf-8'))), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        error = traceback.format_exc()
        (OUT/f'failure_{stamp}.log').write_text(error, encoding='utf-8')
        dump(OUT/'status.json', dict(status='failed_retained', error=error))
        raise
