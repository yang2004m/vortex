"""Post-audit scientific figures; no model inference or training.

Photo plates necessarily embed the source raster in PDF/SVG. All quantitative
charts and box annotations remain vectors, with editable SVG text.
"""
import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).absolute().parent.parent
os.environ['MPLCONFIGDIR'] = str(ROOT/'review/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import BoundaryNorm
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts')))
from setup_style import setup_style
from export_figure import export_figure
from visual_qa import audit_layout
import audit_results_v1 as audit

OUT = ROOT/'reports/figures'
REVIEW = ROOT/'review'
BLUE = '#0072B2'
ORANGE = '#D55E00'
ARMS = audit.ARMS
SEEDS = audit.SEEDS
LABELS = ('224 reused', '448 adaptation')
LAYOUT = []


def jsonfile(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())


def source_csv(name, rows):
    p = OUT/(name+'_source.csv')
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def export(fig, name):
    issues = audit_layout(fig)
    LAYOUT.append(dict(figure=name, issues=issues))
    assert not any(level == 'FAIL' for level, message in issues), issues
    paths = export_figure(fig, str(OUT/name), formats=('png', 'pdf', 'svg'),
                          size_inches=tuple(fig.get_size_inches()), dpi=300,
                          tight=False, grayscale_preview=False)
    with Image.open(OUT/(name+'.png')) as im:
        im.convert('L').save(OUT/(name+'_grayscale.png'), dpi=(300, 300))
    plt.close(fig)
    return paths


def paired(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.80, wspace=.40)
    for j, (ax, key) in enumerate(zip(axes, ('precision', 'recall', 'f1'))):
        for i, seed in enumerate(SEEDS):
            ys = [next(r[key] for r in metrics if r['arm'] == arm and r['seed'] == seed) for arm in ARMS]
            xx = np.array([0., 1.])+(i-1)*.045
            ax.plot(xx, [np.nan if y is None else y for y in ys], color='.68', lw=.85, zorder=1)
            for k, (color, marker) in enumerate(((BLUE, 'o'), (ORANGE, 's'))):
                if ys[k] is not None:
                    ax.scatter(xx[k], ys[k], color=color, marker=marker, s=26, zorder=3)
            if ys[1] is not None:
                ax.annotate(str(seed), (xx[1], ys[1]), xytext=(5, (i-1)*7), textcoords='offset points', fontsize=6.5)
        ax.set(xlim=(-.3, 1.55), ylim=(0, 1.04), xticks=(0, 1), xticklabels=('224', '448'),
               ylabel=key.capitalize(), xlabel='Input adaptation')
        ax.set_yticks((0, .25, .5, .75, 1.))
        ax.set_title('abc'[j], loc='left', fontweight='bold')
    fig.suptitle('Held-out real localization at strict IoU > 0.50', y=.96, fontsize=10)
    fig.text(.5, .035, '39 images / 45 provided boxes; points = 3 paired fine-tuning seeds, shared pretrained source.',
             ha='center', fontsize=7)
    source_csv('paired_metrics', metrics)
    export(fig, 'paired_metrics')


def tolerance(metrics):
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    fig.subplots_adjust(left=.10, right=.97, bottom=.22, top=.82)
    for arm, color, marker, style, label in zip(ARMS, (BLUE, ORANGE), ('o', 's'), ('-', '--'), LABELS):
        traces = []
        for seed in SEEDS:
            y = [next(r['f1'] for r in metrics if r['arm'] == arm and r['seed'] == seed and r['strict_iou'] == t) for t in audit.IOUS]
            traces.append(y)
            ax.plot(audit.IOUS, y, color=color, lw=.65, ls=style, alpha=.23)
        ax.plot(audit.IOUS, np.mean(traces, axis=0), color=color, marker=marker, ls=style, ms=4, lw=1.5, label=label)
    ax.axvline(.5, color='.45', lw=.7, ls=':')
    ax.set(xlim=(.08, .92), ylim=(0, 1.02), xlabel='Strict matching threshold: IoU > threshold', ylabel='Per-seed pooled F1')
    ax.set_xticks(audit.IOUS)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, borderaxespad=0)
    fig.text(.5, .045, 'Bold = mean of 3 shared-source fine-tuning seeds; thin = each seed. Score and NMS both fixed at 0.30.',
             ha='center', fontsize=7)
    source_csv('iou_tolerance', metrics)
    export(fig, 'iou_tolerance')


def coverage(rows, records):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.3))
    fig.subplots_adjust(left=.16, right=.89, bottom=.15, top=.91, hspace=.72)
    cmap = plt.get_cmap('cividis', 4)
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap.N)
    source = []
    for fold, ax in enumerate(axes):
        targets = [(r, gi) for r in records if r['fold'] == fold for gi in range(len(r['boxes']))]
        assert len(targets) == 15
        data = np.zeros((4, 15), dtype=int)
        labels = []
        for col, (r, gi) in enumerate(targets):
            label = r['id'][:6]+':'+str(gi+1)
            labels.append(label)
            for ai, arm in enumerate(ARMS):
                for center in (False, True):
                    hits = []
                    for seed in SEEDS:
                        row = next(x for x in rows if x['id'] == r['id'] and x['arm'] == arm and x['seed'] == seed)
                        m = audit.match(row['predictions_native'], r['boxes'], center=center)
                        hits.append(int(gi in {x[1] for x in m['pairs']}))
                    row_index = (2 if center else 0)+ai
                    data[row_index, col] = sum(hits)
                    source.append(dict(id=r['id'], fold=fold, gt_index=gi, arm=arm,
                                       criterion='center_inside' if center else 'strict_iou_gt_0.5',
                                       hit_seeds=sum(hits), total_seeds=3, seed26=hits[0], seed42=hits[1], seed2026=hits[2]))
        mesh = ax.pcolormesh(np.arange(16)-.5, np.arange(5)-.5, data, cmap=cmap, norm=norm, edgecolors='white', linewidth=.5)
        ax.set(xlim=(-.5, 14.5), ylim=(3.5, -.5), yticks=range(4),
               yticklabels=('224 IoU', '448 IoU', '224 center', '448 center'), xticks=range(15), xticklabels=labels)
        ax.tick_params(axis='x', rotation=55, labelsize=6.5)
        ax.tick_params(axis='y', length=0)
        for y in range(4):
            for x in range(15):
                ax.text(x, y, str(data[y, x]), ha='center', va='center', fontsize=7,
                        color='white' if data[y, x] <= 1 else 'black')
        ax.set_title(f"{'abc'[fold]}  Fold {fold}: 15 provided boxes", loc='left', fontsize=9)
    cax = fig.add_axes([.915, .36, .018, .32])
    fig.colorbar(mesh, cax=cax, ticks=(0, 1, 2, 3), label='Detected seeds / 3')
    fig.suptitle('Which targets remain missed across seeds?', y=.97, fontsize=10)
    fig.text(.5, .025, 'IoU = strict > 0.50; center = clipped-box center inside GT, separate supplementary criterion.\n'
             'Columns identify each provided box; matching is one-to-one. Historical internal exploration.',
             ha='center', fontsize=7)
    source_csv('target_coverage', source)
    export(fig, 'target_coverage')


def caseplate(index, case, rows, image_record):
    rr = [next(r for r in rows if r['id'] == case['id'] and r['seed'] == 2026 and r['arm'] == a) for a in ARMS]
    assert audit.sha(image_record['path']) == case['image_sha256']
    with Image.open(image_record['path']) as im:
        image = np.asarray(im.convert('RGB'))
    truth = np.asarray(image_record['boxes'])
    w, h = image_record['width'], image_record['height']
    xmin, ymin = truth[:, :2].min(0);xmax, ymax = truth[:, 2:].max(0)
    pad = max(xmax-xmin, ymax-ymin)*1.15
    limits = (max(0., xmin-pad), min(w, xmax+pad), min(h, ymax+pad), max(0., ymin-pad))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.1))
    fig.subplots_adjust(left=.085, right=.975, top=.87, bottom=.10, wspace=.20, hspace=.28)
    source = []
    for row_index in range(2):
        for col, r in enumerate(rr):
            ax = axes[row_index, col]
            ax.imshow(image, extent=(0, w, h, 0), interpolation='nearest')
            for gi, b in enumerate(image_record['boxes']):
                ax.add_patch(Rectangle(b[:2], b[2]-b[0], b[3]-b[1], fill=False, ec=BLUE, lw=1.6, ls='-'))
                if row_index == 0:
                    source.append(dict(id=case['id'], seed=2026, arm=r['arm'], kind='provided_GT', index=gi,
                                       x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=None))
            for pi, p in enumerate(r['predictions_native']):
                ax.add_patch(Rectangle((p['x1'], p['y1']), p['x2']-p['x1'], p['y2']-p['y1'], fill=False, ec=ORANGE, lw=1.2, ls='--'))
                ax.text(p['x1'], p['y1']-2, f"{p['score']:.2f}", fontsize=6.5, color=ORANGE,
                        bbox=dict(fc='white', ec='none', alpha=.78, pad=.25), clip_on=True)
                if row_index == 0:
                    source.append(dict(id=case['id'], seed=2026, arm=r['arm'], kind='prediction', index=pi,
                                       **{k:p[k] for k in ('x1','y1','x2','y2','score')}))
            if row_index:
                ax.set_xlim(limits[:2]);ax.set_ylim(limits[2:])
            else:
                ax.set_xlim(0, w);ax.set_ylim(h, 0)
            label = 'abcd'[row_index*2+col]
            title = f"{label}  {('224 reused','448 adaptation')[col]} | TP {r['tp']}  FP {r['fp']}  FN {r['fn']}"
            if row_index:
                title = f'{label}  Same GT-defined zoom'
            ax.set_title(title, fontsize=8, loc='left')
            ax.set_xlabel('Native image x (pixels)', fontsize=7)
            ax.set_ylabel('Native image y (pixels)', fontsize=7)
            ax.tick_params(labelsize=6.5)
    legend = [Line2D([0],[0], color=BLUE, lw=1.6, label='Provided GT, solid'),
              Line2D([0],[0], color=ORANGE, lw=1.2, ls='--', label='Prediction, dashed; score >= 0.30')]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .935), frameon=False, ncol=2, fontsize=7.5)
    fig.suptitle(f"Preselected case {index}: {case['id']} | fold {case['fold']} | seed 2026", y=.98, fontsize=9)
    fig.text(.5, .025, 'Counts use strict IoU > 0.50. Full native image above; identical GT-only zoom below.\n'
             'Four cases fixed by image SHA before training; each prediction excludes the whole test-date group.',
             ha='center', fontsize=7)
    source_csv(f'case_{index}', source)
    export(fig, f'case_{index}')


def main():
    assert audit.sha(__file__) == audit.read(REVIEW/'figure_binding_v1.json')['script_sha256']
    acceptance = audit.read(REVIEW/'numeric_audit_v1.json')
    assert acceptance['status'] == 'PASS_LOCAL_NUMERIC_AUDIT' and not acceptance['independent_P1_or_P2']
    assert acceptance['summary']['sha256'] == audit.sha(ROOT/'results/summary.json')
    OUT.mkdir(parents=True, exist_ok=True)
    assert not list(OUT.glob('*.png')), 'Retain prior figures and explicitly review before re-rendering'
    rows = audit.read(ROOT/'results/oof_records.json')['records']
    records = audit.read(ROOT/'data/legacy39.json')['records']
    metrics = acceptance['metrics']['iou']
    selected = [x for x in metrics if x['strict_iou'] == .5]
    columns = {}
    for k in ('tp', 'fp', 'fn', 'gt_count', 'precision', 'recall', 'f1'):
        values = [r[k] for r in selected if r[k] is not None]
        columns[k] = dict(dtype='numeric', defined=len(values), missing=len(selected)-len(values),
                          minimum=min(values) if values else None, maximum=max(values) if values else None,
                          mean=float(np.mean(values)) if values else None,
                          finite=all(np.isfinite(v) for v in values))
    prof = dict(images=39, provided_boxes=45, date_groups=28, seeds=3, independent_pretraining_seeds=1,
                arms=2, complete_OOF_rows=len(rows), numeric_columns=columns,
                group_rows={a:sum(r['arm']==a for r in rows) for a in ARMS},
                grouping='Repeated historical images across arms/seeds, not 234 independent observations',
                sample_structure='Three folds each15GT; per-seed pool39images before F1. No mean-of-fold F1.',
                missing_assumptions='No expert-reviewed real-negative set. No real curve masks or physical vorticity truth.')
    jsonfile(REVIEW/'figure_data_profile_v1.json', prof)
    contract = dict(backend='Matplotlib', width_inches=7.2, font='Arial if available, fallback DejaVu Sans',
                    scope='Exploratory internal historical date CV; no significance claim',
                    exports='PNG300dpi/PDF embedded TrueType/SVG editable text; grayscale previews',
                    charts=[dict(name='paired_metrics', claim='Compare precision/recall/F1 at the original strict criterion',
                                 evidence='Per-seed pooled39OOF metrics', layout='three-panel paired-dot',
                                 alternative='Six-row table; no mean bars for n3'),
                            dict(name='iou_tolerance', claim='Show sensitivity to box overlap without changing score threshold',
                                 evidence='Ten fixed IoU levels for all three paired seeds', layout='quantitative line chart',
                                 alternative='IoU-by-arm heatmap'),
                            dict(name='target_coverage', claim='Reveal persistent versus inconsistent missed provided boxes',
                                 evidence='Every one-to-one GT assignment across three seeds', layout='three-fold discrete heatmap',
                                 alternative='45-row supplementary table'),
                            dict(name='case_1..4', claim='Show native box locations and errors without selecting favorable cases',
                                 evidence='Four training-preselected SHA cases, seed2026', layout='image plate full+GT-only zoom',
                                 raster_exception='Source photos embedded in PDF/SVG, annotations remain vectors')])
    jsonfile(REVIEW/'figure_contract_v1.json', contract)
    setup_style(journal='nature', lang='en')
    plt.rcParams.update({'figure.constrained_layout.use':False, 'figure.autolayout':False,
                         'savefig.bbox':None, 'font.family':['Arial','DejaVu Sans'],
                         'font.size':8, 'axes.labelsize':8, 'xtick.labelsize':7, 'ytick.labelsize':7,
                         'legend.fontsize':8, 'svg.fonttype':'none', 'pdf.fonttype':42, 'ps.fonttype':42})
    paired(selected)
    tolerance(metrics)
    coverage(rows, records)
    cases = audit.read(ROOT/'data/preselected_cases.json')
    assert cases['seed'] == 2026 and len(cases['records']) == 4
    for i, case in enumerate(cases['records'], 1):
        caseplate(i, case, rows, next(r for r in records if r['id'] == case['id']))
    jsonfile(REVIEW/'figure_layout_issues_v1.json', LAYOUT)
    jsonfile(REVIEW/'figure_exports_v1.json', dict(files=[audit.entry(p) for p in sorted(OUT.iterdir()) if p.is_file()],
             rendered_figures=7, color_gray_views_requiring_actual_read=14, actual_visual_review=False))
    print(json.dumps(dict(state='rendered_pending_actual14view_review', figures=7, exports=28)), flush=True)


if __name__ == '__main__':
    main()
