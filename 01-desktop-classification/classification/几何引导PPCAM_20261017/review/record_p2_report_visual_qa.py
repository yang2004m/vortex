"""Bind independently completed, actual 20-view inspection to final report files.

This records manual multimodal observations; executing it is not visual QA.
The parent task owns the separate file/font and numerical audits.
"""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'reports' / 'figure_manifest.json'
CHECKS = (
    'glyphs_and_symbols', 'text_not_clipped', 'text_legend_not_over_data',
    'panel_label_alignment', 'panel_spacing', 'color_and_grayscale',
    'all_data_in_view', 'cross_panel_semantics_and_scales',
)

# Observations below were written after tools.view_image returned each of the
# named color and gray files in the independent agent turn. Do not treat the
# assertions or file hashes below as a substitute for those actual image reads.
NOTES = {
 'raw_q1_split_counts': [
  'Class and split labels and all four count labels are legible.',
  'Both axes and labels fit; 2458 endpoint label remains within canvas.',
  'Count labels are beyond bar ends, without overlap; no legend required.',
  'Single panel, so panel lettering is not applicable.',
  'Four horizontal bars have distinct spacing and no interfering labels.',
  'Class0 hatch and class1 solid fill remain distinguishable in gray.',
  'Bars start at zero; displayed counts are 1922,2458,460,635.',
  'Counts, not means or replicates; sum train4380/val1095 unchanged.',
 ],
 'raw_q1_intensity_geometry': [
  'Intensity interval, ridge response and n=32 labels readable.',
  'Titles, labels, right legend and both axis endpoints fit the canvas.',
  'Legends sit in empty upper-right areas and do not cover plotted values.',
  'a/b labels align at the upper-left of their respective panels.',
  'Histogram and scatter axes have adequate separation.',
  'Dashed/solid histograms and circle/triangle scatter distinguish classes in gray.',
  'All64 fixed source rows are represented; intensity domain is [0,1].',
  'Both panels share intensity units; ridge response is an automatic image hint, not a class probability or localization score.',
 ],
 'raw_q1_geometry_examples': [
  'Column and train/val class labels and response colorbar are legible.',
  'All4x4 image tiles, headings and vertical response label fit.',
  'No text covers geometry data; direction glyphs are the intended image overlay.',
  'Matrix row/column headings consistently identify all16 tiles; no panel letters needed.',
  'Tiles and shared colorbar do not overlap.',
  'Color and gray both preserve the original, ridge and bend structures; short axial glyphs retain outlines.',
  'Four preselected examples are present; original images use same spatial framing across columns.',
  'Ridge and weighted bend share [0,1] response scale, explicitly not probability. Hints also trace non-vortex arcs; faint FOV/corner residuals remain visible and are not a vortex GT claim.',
 ],
 'process_q1_classification_curves': [
  'Epoch, validation accuracy (%) and classification loss text is readable.',
  'Epoch12 markers and all axis labels fit.',
  'Legends occupy empty upper-right space, clear of the curves.',
  'a/b panel labels are aligned.',
  'Accuracy and loss panels have separate axes and adequate spacing.',
  'Baseline circle/dashed and Geometry triangle/solid remain distinguishable in gray.',
  'All12 epochs per arm are drawn; accuracy axis is 0-100%.',
  'Classification is separate from localization; no error bars, confidence intervals or significance are implied for one paired seed. Fixed epoch12 is the primary endpoint.',
 ],
 'process_q1_geometry_losses': [
  'Five component titles, raw-loss axes and explanatory text are legible.',
  'All bottom epoch labels and rightmost values fit.',
  'No legends or annotations obscure the five curves.',
  'Component titles consistently identify the small-multiple panels; no panel letters.',
  '2x3 layout separates all5 loss panels and one explanatory text panel.',
  'One series per panel is clear in color and gray.',
  'All12 epoch values present, including connect plateau and slight final variation.',
  'Each raw component has its own numeric loss scale, not comparable height; text states image-derived hints/no vortex spatial labels/no temporal supervision/weight0.1. Declining loss is not localization success.',
 ],
 'process_q1_optimization_schedule': [
  'Learning-rate multiplier, geometry strength and pre-clip norm labels readable.',
  'All epoch12 markers, panel labels and axis text are within canvas.',
  'Legend is above baseline zero trajectory and does not hide points.',
  'a/b/c labels align across panels.',
  'Three distinct y-axes occupy separated panels; no dual-y overlay.',
  'Circle/dashed baseline and triangle/solid geometry identify both curves in gray; identical learning-rate paths intentionally overlap.',
  '12 epochs shown; geometry strength0,0.25,0.5 and then0.5, baseline0.',
  'Learning-rate paths are paired; geometry strength is adapter/bias strength, not auxiliary-loss weight. Gradient norm does not imply a causal performance improvement.',
 ],
 'result_q1_localization_metrics': [
  'All map labels, model names and numeric cell values are legible.',
  'Rotated map names, final model label and colorbar label all fit.',
  'Every cell numeric value is unobstructed.',
  'Precision/Recall/F1 panel titles identify all3 aligned panels.',
  'Matrices and common colorbar have adequate separation.',
  'Cividis and grayscale both retain all directly printed values.',
  'All3 models x4 maps x3 metrics are present; common colorbar0-100%.',
  'Source, Baseline final12 and Geometry final12 are explicitly separated; fusion F1 rounds4.8/6.0/4.2%, so geometry is not represented as improved. Fixed t=.2, ungated class1,39images45boxes; no threshold search or error bars.',
 ],
 'result_q1_per_image_errors': [
  'False-positive/missed-GT titles, model names and count axes readable.',
  'Highest FP10 and FN3 points plus axes all visible.',
  'Black horizontal medians are intentional and do not obscure distribution interpretation.',
  'Two titled panels share consistent model order; no panel letters.',
  'Per-image FP/FN panels are adequately separated.',
  'Square/circle/triangle and fixed x groups remain distinct in gray.',
  'All39 ID-jittered cases per model are included; sourceCSV has117 rows. Overlapping integer FN1 points remain truthful, not treated as one sample.',
  'Fusion PSAxSAF counts only; y units are counts, not percentages. Median is not CI, repeated/augmented relations are not independent replicates.',
 ],
 'result_q1_classification_paired': [
  'Every cell count, percentage and axis label is readable.',
  'All four matrices and lower axis labels fit.',
  'All direct cell annotations remain clear against the fills.',
  'Source/Baseline final/Geometry final/Paired correctness titles identify4 panels.',
  'Four panels and vertical axis labels do not intrude into neighbors.',
  'Color and gray preserve directly annotated values; meaning does not depend on color discrimination.',
  'Three confusion matrices total1095 each, row denominators460/635. Paired counts187,21,25,862 total1095.',
  'First3 panels use row-normalized percentages plus absolute counts; last uses raw paired-correctness counts. Because no colorbar is drawn, direct numeric annotations are authoritative and color depth must not be compared between the percentage and count panels. Classification metrics are not localization F1.',
 ],
 'flow_overall_model': [
  'All8 node labels, epoch schedule and sample-count text readable.',
  'Outer nodes, arrows and all bottom explanatory lines fit.',
  'Node text is unobstructed and arrowheads remain outside labels.',
  'Single schematic with aligned node rows; no panel lettering.',
  'Ten arrows and8nodes have sufficient clearance; diagonal hints-to-patch arrow does not cross node text.',
  'Neutral node fill and dark arrows communicate the identical meaning in color and gray.',
  'All implemented branches and counts1095/39images45boxes/40negatives are present.',
  'Automatic detached hints, baseline geometry0/noaux, geometry strength0/.25/.5, aux0.1fromepoch1 and no temporal input are explicit; does not claim learned physical vorticity or evolution.',
 ],
}
EXPECTED_ROWS = dict(zip(NOTES, (4,64,4,24,12,24,12,117,1095,10)))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bind(path, declared=None):
    path = Path(path)
    actual = sha(path)
    if declared is not None and declared != actual:
        raise RuntimeError('Hash mismatch: ' + str(path))
    return dict(path=str(path), sha256=actual, bytes=path.stat().st_size)

def main():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if [e['stem'] for e in manifest] != list(NOTES):
        raise RuntimeError('Final ten-figure coverage/order mismatch')
    counts = dict(Counter(e['category'] for e in manifest))
    if counts != dict(raw=3, process=3, result=3, flow=1):
        raise RuntimeError('Category coverage mismatch')
    before = sha(MANIFEST)
    entries = []
    for e in manifest:
        stem = e['stem']
        source = bind(e['source_csv'], e['source_csv_sha256'])
        with Path(source['path']).open(encoding='utf-8-sig', newline='') as f:
            data = list(csv.DictReader(f))
        if len(data) != EXPECTED_ROWS[stem]:
            raise RuntimeError('Unexpected source row count: ' + stem)
        source['row_count'] = len(data)
        exports = [bind(f['path'], f['sha256']) for f in e['files']]
        if sorted(Path(f['path']).suffix for f in exports) != ['.pdf','.png','.svg']:
            raise RuntimeError('Export set mismatch: ' + stem)
        previews = {}
        for mode, key in (('color','color_preview'), ('grayscale','grayscale_preview')):
            previews[mode] = dict(**bind(e[key], e[key + '_sha256']),
                                  actually_read=True, read_method='tools.view_image via functions.exec, emitted native image content')
        entries.append(dict(stem=stem, category=e['category'], status='PASS',
            actual_visual_reads=2, previews=previews, exports=exports, source_csv=source,
            source_files=[bind(s['path'], s['sha256']) for s in e.get('source_files',[])],
            eight_item_checks=[dict(item=k,status='PASS',observation=v) for k,v in zip(CHECKS,NOTES[stem])],
            layout_issues_at_export=e.get('layout_issues',[])))
    if sha(MANIFEST) != before:
        raise RuntimeError('Manifest changed during binding')
    out = dict(status='PASS', at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent actual visual inspection of final10 report figures only; caseplates and numeric/file/font audits separate.',
        reviewer='geometry_p2_report_visual', actual_visual_reads=20,
        logical_figure_counts=counts, figure_manifest=bind(MANIFEST,before),
        record_script=bind(__file__), skill='科研可视化工具',
        inspection_basis='All20 actual final PNG image contents were read before recording notes; programmatic file/hash checks do not replace those observations.',
        entries=entries, blockers=[],
        interpretation_cautions=[
            'Single-seed paired pilot; no significance or independent-generalization claim.',
            '39images/45boxes are local diagnostics at fixedthreshold, not original paper150 or task3.',
            'Geometry hints still respond to ordinary arcs and some boundary/corner structures; auxiliaryloss decrease is not proof of vortex learning.',
            'Confusion heatmaps directly annotate values; percentage and rawcount color depths must not be compared across the fourth panel.',
            'Fusion negative result is retained: geometryfinal F1 4.18848%, baselinefinal6.02410%, source4.76190%.',
        ])
    path = ROOT / 'review' / 'p2_report_actual_visual_qa.json'
    if path.exists():
        raise RuntimeError('Preserve existing record; do not overwrite: ' + str(path))
    path.write_text(json.dumps(out, ensure_ascii=False,indent=2) + '\n',encoding='utf-8')
    print(json.dumps(dict(path=str(path),status='PASS',actual_visual_reads=20,sha256=sha(path)),ensure_ascii=False))

if __name__ == '__main__':
    main()
