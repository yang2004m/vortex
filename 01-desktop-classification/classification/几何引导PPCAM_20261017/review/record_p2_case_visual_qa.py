"""Record independent actual image review and read-only provenance checks.

No inference, training, original data mutation or rendering-source changes.
The observations below were written after actual view_image reads of all 12
official full plates, not inferred from a programmatic image check.
"""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "evaluation"
OUT = ROOT / "review" / "p2_case_actual_visual_qa.json"

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

errors = []
checks = 0
def check(ok, label):
    global checks
    checks += 1
    if not ok:
        errors.append(label)

manifest_path = EVAL / 'case_plates' / 'manifest.json'
manifest = read(manifest_path)
pre_path = EVAL / 'preregistered_cases.json'
pre = read(pre_path)
inputs_path = EVAL / 'input_manifest.json'
inputs = read(inputs_path)
ordered = sorted([r for r in inputs if r['group'] == 'localization'], key=lambda r: str(Path(r['path']).resolve()).casefold())
indices = [round(i * (len(ordered) - 1) / 5) for i in range(6)]
check(len(ordered) == 39 and indices == [0, 8, 15, 23, 30, 38], 'uniform selection indices')
check([str(Path(ordered[i]['path']).resolve()) for i in indices] == [str(Path(r['path']).resolve()) for r in pre['records']], 'preregistered case exact path order')
check(len(manifest) == 24, 'six cases times four files')
for row in manifest:
    check(sha(row['path']) == row['sha256'], 'output SHA: ' + row['path'])
    for source in row.get('source_maps', []):
        check(sha(source['path']) == source['sha256'], 'source SHA: ' + source['path'])

OBS = {
    'bcbccbc99106cc9a': {
        'filename': 'N20031228G060010.jpg',
        'color_read': 'Bright central/right curl is apparent in the original and ridge. Axial segments follow several arc pieces; the ridge also retains peripheral circular structure. PSA/fusion center on the bright curl in all three rows. Candidate counts visibly fall 6 -> 3 -> 2, but the geometry box extends farther right and below the dashed GT. Fewer boxes alone is not a localization improvement.',
        'gray_read': 'Same three rows, scalar structures and 6/3/2 counts remain visible after grayscale conversion. Solid versus dashed styles remain usable; contrast around the brightest target is lower than in color, so use the full PNG/PDF for close box judgments.',
    },
    '462470e8a764b78b': {
        'filename': 'N20061216G071200.jpg',
        'color_read': 'Thin bright central arc is represented by the ridge and local tangent segments. GT is a small central bend. SAF/fusion emphasize the upper-left structure and image-edge spots instead; no stable candidate covers the small GT. Geometry has 8 candidate boxes versus 6 in source/baseline; high classification probability does not repair this spatial failure.',
        'gray_read': 'Upper-left false response, right-edge fragments and central GT remain visible. Dashed GT is small but identifiable at native resolution; no class-dependent color is needed to distinguish the three rows.',
    },
    'f8751b0d957e21af': {
        'filename': 'N20071126G130140.jpg',
        'color_read': 'Long diagonal arcs and their directions are clear in the priors, but the small annotated structure is not localized. Source/baseline fusion peaks lie left of GT. Geometry SAF and fusion are uniformly zero and show 0 predictions with 1 GT, while geometry PSA still responds elsewhere. The classification probabilities .226/.021/.007 are classification outputs, not localization quality.',
        'gray_read': 'Uniform geometry SAF/fusion remain black rather than becoming an artificial peak. GT persists in the final column despite 0 predictions. The original, priors and misplaced source/baseline candidates agree with the color plate.',
    },
    '1bd76e63bfb58481': {
        'filename': 'N20080127G043930.jpg',
        'color_read': 'The dim central horizontal arc and weak bend are visible. Ridge prior strongly follows the long arc and lower peripheral bands, not only the annotated curl. All rows show 2 candidates; a left false box and an undersized/offset target-region box persist. Geometry does not visibly establish full structure coverage.',
        'gray_read': 'Weak original and narrow GT remain legible, although dashed GT over the bright arc needs native detail. Three row coordinates align; the two candidate boxes per row and the weak target failure are preserved.',
    },
    '355e5150502613a8': {
        'filename': 'N20080311G023700.jpg',
        'color_read': 'The localized bright curl is retained in the ridge and PSA. SAF and fusion are uniformly zero in every row, producing 0 predictions against 1 GT. The prior also contains a strong lower-left rim. This is direct evidence that a sensible local prior or PSA hotspot alone does not ensure usable fused localization.',
        'gray_read': 'PSA hotspot and three zero fusion maps remain clearly different. GT remains shown with dashed border and no solid candidates. The zero maps are faithfully displayed at the common scale, not filled by contrast normalization.',
    },
    '51271f1e2eabaebf': {
        'filename': 'N20091126G065140.jpg',
        'color_read': 'A long slanted arc ends in the annotated right-hand curl; ridge and axial prior follow the arc. Source/geometry target candidates are shallow relative to GT, while baseline has a larger overlapping target box. A left-of-center false response persists. Counts are 3 -> 4 -> 3, without consistent geometry improvement.',
        'gray_read': 'The same elongated prior, displaced false response and shallow target boxes are visible. Solid/dashed styles identify the target overlap at native detail. The common response scale and row ordering remain intact.',
    },
}

def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.

all_boxes = {name: read(EVAL / name / 'localization' / 'boxes_and_matches.json') for name in ('source', 'baseline_final', 'geometry_final')}
entries = []
for selected in pre['records']:
    identifier = next(r['id'] for r in ordered if r['path'] == selected['path'])
    observation = OBS[identifier]
    check(observation['filename'] == selected['filename'], 'actual read filename matches preselection')
    outputs = [dict(r, verified_sha256=sha(r['path'])) for r in manifest if r['case_id'] == identifier]
    colors = [r for r in outputs if Path(r['path']).suffix == '.png' and r['role'] == 'color image plate']
    grays = [r for r in outputs if r['role'] == 'grayscale visual QA']
    check(len(colors) == len(grays) == 1, 'one color and one gray view per case')
    with Image.open(colors[0]['path']) as im:
        check(im.size == (6510, 3330), 'native color size')
        color_pixels = np.asarray(im.convert('L'))
    with Image.open(grays[0]['path']) as im:
        check(im.mode == 'L' and im.size == (6510, 3330), 'native gray size/mode')
        check(np.array_equal(color_pixels, np.asarray(im)), 'gray is exact luminance conversion')
    sources = []
    priors = []
    row_summary = []
    for name in ('source', 'baseline_final', 'geometry_final'):
        json_path = EVAL / name / 'localization' / 'cache' / (identifier + '.json')
        npz_path = json_path.with_suffix('.npz')
        meta = read(json_path)
        check(meta['selected_class'] == 1 and meta['evaluation_size'] == [440, 440], 'fixed class and common image coordinate')
        check(meta['filename'] == selected['filename'] and meta['gt_boxes'] == selected['boxes'], 'correct image and unchanged GT per row')
        check(meta['input_sha256'] == sha(meta['path']), 'original input SHA')
        check(meta['npz_sha256'] == sha(npz_path), 'NPZ metadata binding')
        with np.load(npz_path, allow_pickle=False) as a:
            for k in a.files:
                check(np.isfinite(a[k]).all(), 'finite source array ' + name + '/' + k)
            priors.append((a['geometry_full'].copy(), a['geometry_targets'].copy()))
            for kind in ('M0_SAF_only', 'M2_PSA_only', 'M3_PSA_x_SAF'):
                value, resized = a['normalized__' + kind], a['resized__' + kind]
                check(value.shape == resized.shape == (440, 440), 'same displayed 440 map coordinates')
                lo, hi = float(resized.min()), float(resized.max())
                expected = np.zeros_like(resized) if hi <= lo else (resized - lo) / (hi - lo)
                check(np.array_equal(value, expected), 'per-map minmax from cached response')
            norm = a['normalized__M3_PSA_x_SAF']
            labels, n = ndimage.label(norm >= 0.2, structure=np.ones((3, 3), dtype=np.uint8))
            independent_boxes = []
            for sl in ndimage.find_objects(labels):
                independent_boxes.append([float(sl[1].start), float(sl[0].start), float(sl[1].stop), float(sl[0].stop)])
        record = next(r for r in all_boxes[name] if r['id'] == identifier and r['map'] == 'M3_PSA_x_SAF')
        check(sorted(independent_boxes) == sorted(r['box'] for r in record['predictions']), 'independent 8-connected threshold boxes')
        check(len(record['gt_boxes']) == 1, 'one GT in reviewed case')
        max_iou = max((iou(p, record['gt_boxes'][0]) for p in independent_boxes), default=0.)
        check(len(record['matches']) == int(max_iou > .5), 'IoU strictly above .5 reviewed-case match')
        row_summary.append(dict(name=name, classification_vortex_probability=meta['vortex_probability'], predicted_class=meta['pred_cls'], fusion_candidate_count=n, fusion_tp=len(record['matches']), fusion_fp=n-len(record['matches']), fusion_fn=1-len(record['matches']), max_fusion_iou=max_iou))
        sources.extend([dict(path=str(json_path), sha256=sha(json_path), role='source JSON'), dict(path=str(npz_path), sha256=sha(npz_path), role='source NPZ')])
    check(all(np.array_equal(priors[0][j], priors[i][j]) for i in (1,2) for j in (0,1)), 'same image-derived priors across rows')
    checklist = {
        'glyphs': dict(status='PASS', observation='All Latin filenames, row labels, thresholds, multiplication labels and colorbar text are legible; no missing-glyph boxes.'),
        'cropping': dict(status='PASS', observation='Suptitle, left rotated row labels, bottom prediction counts and right colorbar are within the canvas.'),
        'text_overlap': dict(status='PASS', observation='Column titles and row/box counts do not cover the scientific image panels.'),
        'panel_alignment': dict(status='PASS', observation='Seven columns and the source/baseline final/geometry final rows align in a uniform grid.'),
        'panel_spacing': dict(status='PASS', observation='Consistent white gutters separate panels, row captions and common colorbar.'),
        'color_and_grayscale': dict(status='PASS', observation='Sequential viridis scalar responses remain ordered in gray; GT dashed versus predicted solid gives redundant box encoding. Native gray box detail inspected; bright-target overlap has less contrast than color.'),
        'data_coverage': dict(status='PASS', observation='Full circular field and image corners are retained. Zero maps, zero candidates and peripheral false boxes are displayed honestly, without clipping to target.'),
        'cross_panel_consistency': dict(status='PASS', observation='Original, noisy ridge, axial segments, PSA, class-1 SAF, PSA x SAF and boxes use the same 440-square coordinates in every row. Common map range is minmax [0,1], explicitly not probability.'),
    }
    entries.append(dict(case_id=identifier, filename=selected['filename'], preregistered=True, actual_color_read=True, actual_grayscale_read=True, color=dict(path=colors[0]['path'], sha256=colors[0]['verified_sha256']), grayscale=dict(path=grays[0]['path'], sha256=grays[0]['verified_sha256']), outputs=outputs, source_maps=sources, actual_read_observations=observation, checklist=checklist, row_diagnostics=row_summary))

# Read-only crop derivatives for native-resolution grayscale box/line-style QA.
# These are not scientific outputs and do not replace any original artifact.
crop_dir = ROOT / 'review' / 'case_qa_native_crops'
crop_dir.mkdir(exist_ok=True)
crop_paths = []
for entry in entries:
    src = Path(entry['grayscale']['path'])
    with Image.open(src) as im:
        # The entire rightmost data column, retaining the 3 aligned box panels.
        crop = im.crop((5380, 145, 6280, 3210))
        target = crop_dir / (entry['case_id'] + '_gray_boxes.png')
        crop.save(target)
    crop_paths.append(dict(case_id=entry['case_id'], path=str(target), sha256=sha(target), source_sha256=entry['grayscale']['sha256'], crop_xyxy=[5380,145,6280,3210]))

result = dict(status='PASS' if not errors else 'FAIL', reviewer='independent geometry_p2_case_visual agent', reviewed_at_utc=datetime.now(timezone.utc).isoformat(), actual_visual_reads=12, formal_color_views=6, formal_grayscale_views=6, method='All twelve official full PNG plates were actually read using view_image, in color/gray pairs, before this recorder was written. Source/format checks below supplement rather than replace the actual visual review.', source_mutations=False, training_or_inference_started=False, selection=dict(preregistered_cases_path=str(pre_path), preregistered_cases_sha256=sha(pre_path), input_manifest_sha256=sha(inputs_path), indices_zero_based=indices, selection='six uniform absolute-path-order positions frozen before inference; no result-based selection'), manifest=dict(path=str(manifest_path), sha256=sha(manifest_path), all_output_and_source_hashes_verified=not errors), protocol=dict(fixed_class=1, classification_gate=False, threshold=.2, connectivity=8, minimum_component_area=1, iou_strict_greater_than=.5, coordinates='xyxy-exclusive; shared 440 by 440', map_scale='per-image per-map minmax 0..1; response, not probability', priors='noisy image-derived ridge and axial tangents; not GT; no time series'), entries=entries, native_grayscale_box_crop_derivatives=crop_paths, supplemental_checks=checks, errors=errors, scientific_conclusion='Preselected plates do not show consistent localization improvement. The priors often capture bright arcs but also peripheral structures. Geometry does not reliably recover weak/small annotated curls; SAF may remain zero, suppressing a PSA response in fusion. Reduced candidate count must not be called improved recall or shortcut removal. A negative scientific result does not mean figure QA failed.', limits=['Six preselected cases are illustrative; use full 39-image/45-box fixed-protocol summary for aggregate effects.', '39 diagnostic images are not the paper 150-image set or a task-3 generalization test.', 'Classification confidence and per-map minmax response do not measure localization accuracy.', 'No causal shortcut-elimination or physical temporal/vorticity claim is supported.'])
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
result['actual_native_box_detail_reads'] = 6
result['actual_visual_reads_total_including_detail_crops'] = 18
result['native_box_read_observation'] = 'All six grayscale right-column derivatives were additionally actually viewed. At native detail the dashed GT versus solid predictions is distinguishable even over bright arcs. Derivative top/bottom cuts are crop boundaries only; official full figures were reviewed separately.'
result['scientific_conclusion'] += ' All six path-preselected illustrative cases have zero fusion TP under IoU > 0.5 in each of the three rows; this must not be generalized to all 39 images, whose aggregate tables include nonzero TP.'
for entry, detail in zip(result['entries'], result['native_grayscale_box_crop_derivatives']):
    entry['actual_native_gray_box_detail_read'] = True
    entry['native_gray_box_detail_derivative'] = detail
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
print(json.dumps(dict(path=str(OUT), status=result['status'], actual_visual_reads=12, supplemental_checks=checks, errors=errors, crop_derivatives=crop_paths), ensure_ascii=False, indent=2))
