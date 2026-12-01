"""Record the root reviewer's actual final image observations, not an image classifier."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(ROOT / 'code'))
from study import entry, immutable, utc_now, read

observations = {
    'paired_metrics': {
        'content': 'Three panels show precision, recall and F1 for the three paired fine-tuning seeds. Precision drops for26/2026; recall rises for26 and falls for2026; F1 does not increase for any seed (42 is flat). This agrees with the source counts and does not imply stable improvement.',
        'text_scale': 'Panel labels, seed-shape legend, condition names and fixed-rule caption are readable. All three y axes show0..1 with margin, no endpoint/marker clipping or label overlap. Paired seed positions separate the close augmentation F1 values.',
        'gray': 'The x positions and circle/square/triangle seeds preserve the comparison without color. The connecting lines remain visible and the caption discloses shared-source, dependent repetitions.'
    },
    'iou_tolerance': {
        'content': 'Mean curves and individual seed traces use the10 source IoU thresholds. The augmentation curve is lower over most thresholds; the high-IoU crossing around.8 does not support selecting that criterion to claim success.',
        'text_scale': 'The primary.5 criterion is visibly dotted, all endpoints have margin, and.7/.75/.8 ticks are legible. Legend and caption are outside the data, no clipped text or line endpoints.',
        'gray': 'Control is solid/circle and augmentation dashed/square. Both the mean curves and lighter seed traces remain identifiable in grayscale.'
    },
    'miss_diagnosis': {
        'content': 'Control98/18/19 and augmentation99/17/19 stacked counts total135 per condition. Zero competition/NMS is represented only in the legend. The response ECDF shifts right for augmentation while false detections still rise in the main metrics; response alone is not a performance gain.',
        'text_scale': 'Stack counts are centered and readable; x axis starts at0 and covers the full135. ECDF axes run0..1. The footer explicitly says45 repeated GT, hindsight raw candidates, and assigned center response differs from candidate score. No overlap or cut text.',
        'gray': 'Solid, diagonal and crossed hatches distinguish the nonzero count classes; ECDF solid versus dashed lines remain distinct. Zero pink class is not mistaken for a nonzero bar.'
    },
    'case_1': {
        'content': 'Fixed354478a7905437c5/fold0/seed26. Both columns show TP1 FP1 FN0 against the provided GT. The central curled patch is enclosed by GT and predicted boxes; a second prediction appears on the bright lower object. This is a false detection relative to the provided boxes, not a new expert determination of the bright object.',
        'text_scale': 'Native coordinate labels, solid GT/dashed prediction legend, panel counts and fixed0..1 heat scale are readable. Both crops are identical and GT-defined. A small boundary fragment of the lower false box enters the crop bottom; the full photograph shows the complete box, so the crop does not hide its origin. No extra local inference.',
        'gray': 'The nearly coincident central boxes remain distinguishable by solid versus dashed lines, most clearly in the crop. The fixed heat colorbar remains a monotonic gray scale and the two peaks can still be compared.'
    },
    'case_2': {
        'content': 'Fixed436fc5031b1177ad/fold2/seed26. Both columns are TP1 FP0 FN0. The provided small folded segment is in both predicted boxes; augmentation gives a narrower box and a brighter center response, while the match count stays unchanged.',
        'text_scale': 'Native extents and identical crops align the same bend and adjacent continuation. All axes/legends/panel counts fit; absolute0..1 heatmaps share a visible colorbar. No automatic per-panel normalization is suggested.',
        'gray': 'Solid GT and dashed predictions are readable in the enlarged panels and the higher augmentation peak remains brighter. Caption and the native image remain legible.'
    },
    'case_3': {
        'content': 'Fixeddda00edc283ca76b/fold0/seed26. Both columns are TP1 FP0 FN0 on the doubled/bent bright structure. Both predicted boxes slightly inset the provided GT. The strong central peak appears in both, with a faint secondary response near the augmentation crop lower-left.',
        'text_scale': 'Identical native crops, full photograph and labeled center maps agree spatially. Colorbar uses the shared0..1 range; text and panel labels do not overlap the image or margin.',
        'gray': 'The central peak and the solid/dashed box distinction remain visible. The faint secondary response is appropriately faint; it is not presented as an additional thresholded detection.'
    },
    'case_4': {
        'content': 'Fixedfc32cea58debe018/fold0/seed26. Both columns are TP1 FP1 FN0. Each predicts the provided bend and another bright feature to its right. GT boxes and predicted boxes are offset but pass the frozen strict IoU criterion, consistent with the source result.',
        'text_scale': 'The right false detection is fully visible in each native photograph and intentionally clipped by the identical GT-defined crop. This clipping is a display crop, not clipping of evaluated coordinates. All native axes/counts/legend/footer and shared0..1 colorbar are readable.',
        'gray': 'Solid and dashed edges remain identifiable around both target and partial right-hand false box; center peaks and native contrast remain comparable without color.'
    }
}

views=[]
for name, observation in observations.items():
    for gray in (False, True):
        p=ROOT/'reports/figures'/f'{name}{"_grayscale" if gray else ""}.png'
        views.append(dict(file=entry(p),actually_opened=True,verdict='PASS',
                          mode='grayscale' if gray else 'color',
                          content=observation['content'],text_axes_boxes_scale=observation['text_scale'],
                          display_observation=observation['gray'] if gray else 'Color view actually opened: color legend, absolute heat scale and condition positions agree with the described data. No concealed annotation or overlaid narrative claim.',
                          limitations='GT-only enlarged crops may truncate predictions outside the crop; full native images show them. This is visual QA against provided labels, not new expert annotation.' if name.startswith('case_') else 'Historical dependent seed repetitions, not independent physical targets.'))

assert len(views)==14
assert read(ROOT/'review/numeric_audit.json')['status']=='PASS_LOCAL_NUMERIC_AUDIT'
immutable(ROOT/'review/actual_visual_review.json',dict(created_utc=utc_now(),reviewer='root actual rendered image inspection',
    same_author=True,independent_P2=False,actual_final_views=14,views=views,
    first_four_views='paired_metrics/iou_tolerance color+gray actually opened before the context continuation; observations preserved in the continuation record.',
    remaining_ten_views='miss_diagnosis and4fixedcase color+gray actually opened during this continuation.',
    evidence_scope='Tool view_image of final PNGs; program layout checks and export/font audit are separate evidence. No artificial claim of an independent human/expert review.'))
print('Recorded14 actual final views with current SHA256.', flush=True)
