# Independent P2 report-image visual review

Status: **PASS** for 10 logical report figures / 20 final color and grayscale views. Reviewer: `/root/p2_report_visual`. Reviewed UTC: 2026-10-18T00:06:59.092354+00:00.

Each listed view was actually opened with `tools.view_image`. Superseded views were reopened after their isolated signed repairs: 32 image opens in total, including the 20 final distinct views. P1 raw QA and program-only checks were not reused as visual acceptance. All final preview, source CSV, and 30 export hashes matched the current manifest.

## Final per-view evidence

The eight checks were PASS for every final view: glyphs, cropping, text overlap, panel alignment, panel spacing, color/grayscale distinction, data coverage, and cross-panel scales.

### raw_q1_split_counts / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_split_counts.png`
- SHA256: `8ffe4473ed170e8501bae31a52a184073a5a030cf7fa30f6b87e7b3cda088867`
- Status: **PASS**; actual image inspection completed.

Four horizontal image-count bars read 1922, 2458, 460, and 635; train totals 4380 and validation totals 1095. Zero-based count axis and outside value labels are fully visible; direct row labels avoid a detached legend. Gray hatched class0 and blue solid class1 remain distinct, including their train/validation pairs.

Source cross-check: CSV has exactly four rows matching all four printed counts. Counts describe the retained split and are not replicated uncertainty estimates.

### raw_q1_split_counts / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_split_counts_grayscale.png`
- SHA256: `3274e4ab90cbd606f55bc42e7b81c77a288a32881feba58f1819ab2a5a308ac1`
- Status: **PASS**; actual image inspection completed.

Four horizontal image-count bars read 1922, 2458, 460, and 635; train totals 4380 and validation totals 1095. Zero-based count axis and outside value labels are fully visible; direct row labels avoid a detached legend. Hatching versus solid fill preserves class distinction without color.

Source cross-check: CSV has exactly four rows matching all four printed counts. Counts describe the retained split and are not replicated uncertainty estimates.

### raw_q1_intensity_distribution / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_intensity_distribution.png`
- SHA256: `fca7522a8924d3fbe668ce3b4091e8736c40cd1ee30732509a35aef486229e06`
- Status: **PASS**; actual image inspection completed.

Panels a/b align. Mean-intensity and intensity-SD histograms each contain 32 images per class; the legends, n=32 labels, [0,1] normalization labels, and bin boundaries are readable. The isolated high-mean class1 observation near0.60 and high-SD observations near0.37 remain visible. Blue class1 outlines and gray hatched class0 outlines distinguish the overlaid distributions.

Source cross-check: CSV has64 fixed images,32 per class. Mean bin counts class0=[1,11,11,2,4,2,0,1,0,0], class1=[8,6,9,5,1,2,0,0,0,1]. SD counts class0=[0,3,8,4,6,4,4,1,1,1], class1=[0,6,5,6,9,3,1,1,0,1]. Descriptive illustration subset; brightness is not vortex truth.

### raw_q1_intensity_distribution / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_intensity_distribution_grayscale.png`
- SHA256: `b2aef1c252bbe5400efcc93c17dd6ae8dc3eabf90a32b8acba7288285920bef0`
- Status: **PASS**; actual image inspection completed.

Panels a/b align. Mean-intensity and intensity-SD histograms each contain 32 images per class; the legends, n=32 labels, [0,1] normalization labels, and bin boundaries are readable. The isolated high-mean class1 observation near0.60 and high-SD observations near0.37 remain visible. Class0 hatching and class1 unhatched outline remain readable in both panels even where bins overlap.

Source cross-check: CSV has64 fixed images,32 per class. Mean bin counts class0=[1,11,11,2,4,2,0,1,0,0], class1=[8,6,9,5,1,2,0,0,0,1]. SD counts class0=[0,3,8,4,6,4,4,1,1,1], class1=[0,6,5,6,9,3,1,1,0,1]. Descriptive illustration subset; brightness is not vortex truth.

### raw_q1_box_geometry / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_box_geometry.png`
- SHA256: `fe4512c24e57590bbf4f769068d47829f0cbc59cf8c27892d6fa005e44afc95d`
- Status: **PASS**; actual image inspection completed.

Area fraction versus width/height aspect ratio scatter has readable dimensionless axis labels and separate development/confirmation legend counts32/13. The small-area cluster, upper aspect-ratio square near1.885, and rightmost development circle near0.0361 are visible; the legend does not cover a point. Blue development circles and orange confirmation squares provide redundant fold encoding.

Source cross-check: CSV contains45 accepted boxes:32 development and13 confirmation. Area-fraction range0.0032691..0.0361277 and aspect-ratio range0.379487..1.884615 match the visible extent. Boxes come from39 historically observed images, not45 independent images.

### raw_q1_box_geometry / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\raw_q1_box_geometry_grayscale.png`
- SHA256: `5580cf9f554ca74797fde4a12e51d3f7ca0e30e3ac094f6ad06b3ecf9268e650`
- Status: **PASS**; actual image inspection completed.

Area fraction versus width/height aspect ratio scatter has readable dimensionless axis labels and separate development/confirmation legend counts32/13. The small-area cluster, upper aspect-ratio square near1.885, and rightmost development circle near0.0361 are visible; the legend does not cover a point. Circles and squares retain fold identity despite similar gray tones; no color-only distinction is required.

Source cross-check: CSV contains45 accepted boxes:32 development and13 confirmation. Area-fraction range0.0032691..0.0361277 and aspect-ratio range0.379487..1.884615 match the visible extent. Boxes come from39 historically observed images, not45 independent images.

### flow_overall_model / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\flow_overall_model.png`
- SHA256: `c617950f8985008ff97dd247167e938f4959cc48a379760e87c6bea541a7e785`
- Status: **PASS**; actual image inspection completed.

All boxes and arrows are readable and separate. The flow states original4380/1095 and39images/45boxes, same-source8arms/12epochs/seed2026, development27images/32boxes, then stage1 candidate lock. It branches to3-seed internal confirmation12images/13boxes with no reselection and fixed same-weight alpha0/0.25/0.5/0.75 for the first locked candidate. Budget<=192 is visible. The method uses neutral gray fill and dark outlines; arrowheads and branch directions remain clear.

Source cross-check: Flow CSV has6 nodes matching the displayed labels. It agrees with preregistration_resolution: stage1 locks the diagnostic object; three-seed results do not select it again. Fallback is explicitly allowed rather than claimed as a qualified improvement.

### flow_overall_model / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\flow_overall_model_grayscale.png`
- SHA256: `00294b5d6c4a9698757623ccea826e080ed2b5fa48ec95ea8592f8e022c5d0ee`
- Status: **PASS**; actual image inspection completed.

All boxes and arrows are readable and separate. The flow states original4380/1095 and39images/45boxes, same-source8arms/12epochs/seed2026, development27images/32boxes, then stage1 candidate lock. It branches to3-seed internal confirmation12images/13boxes with no reselection and fixed same-weight alpha0/0.25/0.5/0.75 for the first locked candidate. Budget<=192 is visible. Gray fills, black text, and arrowheads preserve exactly the same workflow without a color key.

Source cross-check: Flow CSV has6 nodes matching the displayed labels. It agrees with preregistration_resolution: stage1 locks the diagnostic object; three-seed results do not select it again. Fallback is explicitly allowed rather than claimed as a qualified improvement.

### process_q1_validation_trajectory / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_validation_trajectory.png`
- SHA256: `07dcca7e70604221c51af22a40f5552c4dd6cb6343f4f0544e74ff3d26fff3c0`
- Status: **PASS**; actual image inspection completed.

Two panels contain four arms each and all12 ordered epoch observations. Classification-validation-accuracy axis is0..1, with all curves near0.78..0.817. Legends avoid data, a/b align, and fixed final checkpoint at12 is explicit. After v1 the epoch12 markers sit inside a visible right margin. Arm colors plus circle/square/triangle/diamond and solid/dashed/dash-dot/dotted styles distinguish the four lines in each panel. Close curves reflect close source values.

Source cross-check: 96CSV rows=8arms x12epochs, seed2026. Read all val_accuracy series; e.g.final baseline0.8109589,c4=0.8063927,cldice=0.8127854. This is classification accuracy, not localization F1, and one screen seed supplies no error bars.

### process_q1_validation_trajectory / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_validation_trajectory_grayscale.png`
- SHA256: `7a9a8c36088a4b7882874d2c1ab4b84fe2101a29eb95cfbfe16d6fc17641f210`
- Status: **PASS**; actual image inspection completed.

Two panels contain four arms each and all12 ordered epoch observations. Classification-validation-accuracy axis is0..1, with all curves near0.78..0.817. Legends avoid data, a/b align, and fixed final checkpoint at12 is explicit. After v1 the epoch12 markers sit inside a visible right margin. Marker shapes and line styles remain available when gray tones converge; legends still identify every arm. Genuine overlaps at almost equal values are not omitted curves.

Source cross-check: 96CSV rows=8arms x12epochs, seed2026. Read all val_accuracy series; e.g.final baseline0.8109589,c4=0.8063927,cldice=0.8127854. This is classification accuracy, not localization F1, and one screen seed supplies no error bars.

### process_q1_training_ce / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_training_ce.png`
- SHA256: `02b1a120fe978e071b70081478c4eef197dbe2d720f10ab544454b02e9c07f91`
- Status: **PASS**; actual image inspection completed.

Two panels show classification cross-entropy for all8arms across12epochs. Legends stay below the data, labels and a/b align, and epoch12 markers have the repaired right margin. After v3 the shared0..0.31 y range fully contains the Ridge BCE epoch3 CE0.29090 peak and all markers; both .30 ticks and complete uppermost squares are visible. The same arm colors and four marker/line styles used by the accuracy figure carry through to CE; auxiliary BCE/clDice/DINO losses are not incorrectly pooled as CE.

Source cross-check: 96CSV rows=8arms x12epochs, seed2026. Read all train_ce series. Ridge BCE epoch3 is0.29090; baseline final0.24246898,c4 final0.25229782. CE is a loss, not an F1/proportion or a pooled auxiliary-loss measure.

### process_q1_training_ce / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_training_ce_grayscale.png`
- SHA256: `23f448b57bf1807d24a756a47ae43b36a6769b9f53709748729b147a8157f880`
- Status: **PASS**; actual image inspection completed.

Two panels show classification cross-entropy for all8arms across12epochs. Legends stay below the data, labels and a/b align, and epoch12 markers have the repaired right margin. After v3 the shared0..0.31 y range fully contains the Ridge BCE epoch3 CE0.29090 peak and all markers; both .30 ticks and complete uppermost squares are visible. Circle/square/triangle/diamond plus solid/dashed/dash-dot/dotted styles preserve arm identities. Near overlaps are supported by the paired source values.

Source cross-check: 96CSV rows=8arms x12epochs, seed2026. Read all train_ce series. Ridge BCE epoch3 is0.29090; baseline final0.24246898,c4 final0.25229782. CE is a loss, not an F1/proportion or a pooled auxiliary-loss measure.

### result_q1_development_screen / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_development_screen.png`
- SHA256: `108b316c1dd9f2eb03a358d89304997bb562dec78b48f3c6756a39f5554e9705`
- Status: **PASS**; actual image inspection completed.

Aligned panels retain source plus all8screen arms. Panel a explicitly labels pooled box F1 for27images/32boxes on0..1; panel b separately labels candidates per negative image n=40. Tiny F1 values remain near0.02..0.05 and are not exaggerated by a truncated axis. Panel/row alignment and labels are clear. Stable arm colors and direct y-axis arm names make both panels easy to match; source uses a square.

Source cross-check: M3 ungated development rows match the dots: source F1=.033333,baseline=.047244,c4=.048387,highres=.016667; c4 TP3 equals baseline TP3 and its negative FP/image=.625 versus baseline=.75. The tiny numerical F1 increase does not qualify c4 under the locked engineering rule.

### result_q1_development_screen / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_development_screen_grayscale.png`
- SHA256: `3dca1d766140f682f79c778b986d15322e650f364e68d3a089c303cfeb22a377`
- Status: **PASS**; actual image inspection completed.

Aligned panels retain source plus all8screen arms. Panel a explicitly labels pooled box F1 for27images/32boxes on0..1; panel b separately labels candidates per negative image n=40. Tiny F1 values remain near0.02..0.05 and are not exaggerated by a truncated axis. Panel/row alignment and labels are clear. Every arm remains identifiable through its labeled row, and source retains the square marker, so similar gray tones do not erase identity.

Source cross-check: M3 ungated development rows match the dots: source F1=.033333,baseline=.047244,c4=.048387,highres=.016667; c4 TP3 equals baseline TP3 and its negative FP/image=.625 versus baseline=.75. The tiny numerical F1 increase does not qualify c4 under the locked engineering rule.

### result_q1_internal_confirmation / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_internal_confirmation.png`
- SHA256: `d399c1b40f5e56014e5d9bef0282e58222595e696de30d54db64ea76084c04a0`
- Status: **PASS**; actual image inspection completed.

Panel a is localization pooled box F1 for12images/13boxes and panel b is classification accuracy for1095images; these measures are explicitly separated. Nine individual training-seed observations use horizontal offsets. After v2 all zero-valued baseline/highres42/c4_42 symbols are complete at y=0; labels and legend remain unobstructed. Baseline blue, highres orange, c4 pink and seed circle/square/triangle provide redundant arm/seed cues.

Source cross-check: CSV primary ungated confirmation: baseline seeds2026/26/42 all0; highres=.040816/.044444/0;c4=.039216/.100000/0. Accuracies remain~.805..815. Three seeds reuse the same historical image set; individual dots are descriptive stability evidence, not independent cohort replicates or CIs.

### result_q1_internal_confirmation / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_internal_confirmation_grayscale.png`
- SHA256: `5b577d6108977799c6882ec462ffc288af5cb3061e459ec507f78949acdeadd1`
- Status: **PASS**; actual image inspection completed.

Panel a is localization pooled box F1 for12images/13boxes and panel b is classification accuracy for1095images; these measures are explicitly separated. Nine individual training-seed observations use horizontal offsets. After v2 all zero-valued baseline/highres42/c4_42 symbols are complete at y=0; labels and legend remain unobstructed. Arm categories are spelled out on x, while circle/square/triangle plus consistent offsets preserve the three seed identities, including zero observations.

Source cross-check: CSV primary ungated confirmation: baseline seeds2026/26/42 all0; highres=.040816/.044444/0;c4=.039216/.100000/0. Accuracies remain~.805..815. Three seeds reuse the same historical image set; individual dots are descriptive stability evidence, not independent cohort replicates or CIs.

### result_q1_four_maps / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_four_maps.png`
- SHA256: `26e1259206706385a403749713f84a6a0c4e9773d614939ace9de053949bffa0`
- Status: **PASS**; actual image inspection completed.

Four aligned panels a SAF,b SAxSAF,c PSA,d PSAxSAF share F1 scale0..1 and retain three arms x three seed observations each. No response map is visually substituted for the preregistered M3. After v2 the nine SAF zeros and all other zero observations are fully drawn; map titles, seed legend, and axes do not overlap data. Stable arm colors and circle/square/triangle seed shapes are consistent across all four panels.

Source cross-check: CSV confirms SAF nine zeros. PSA F1 baseline=.166667/.140351/.135593;highres=.096774/.093750/.060606;c4=.093750/.156250/.119403. M3 matches the internal-confirmation figure (.0 baseline; highres .040816/.044444/0; c4 .039216/.1/0). All four panels are fixed-class1 ungated, and larger PSA values do not reselect the primary map.

### result_q1_four_maps / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\result_q1_four_maps_grayscale.png`
- SHA256: `a21c898f879fac30e28df0d324ccf1bb34ea8df76cf0ef73afafa951caa66554`
- Status: **PASS**; actual image inspection completed.

Four aligned panels a SAF,b SAxSAF,c PSA,d PSAxSAF share F1 scale0..1 and retain three arms x three seed observations each. No response map is visually substituted for the preregistered M3. After v2 the nine SAF zeros and all other zero observations are fully drawn; map titles, seed legend, and axes do not overlap data. Arm category positions and seed marker shapes/offsets preserve identity. SAF zeros remain visible as nine complete symbols rather than clipped slivers.

Source cross-check: CSV confirms SAF nine zeros. PSA F1 baseline=.166667/.140351/.135593;highres=.096774/.093750/.060606;c4=.093750/.156250/.119403. M3 matches the internal-confirmation figure (.0 baseline; highres .040816/.044444/0; c4 .039216/.1/0). All four panels are fixed-class1 ungated, and larger PSA values do not reselect the primary map.

### process_q1_fixed_strength / color

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_fixed_strength.png`
- SHA256: `60bac02c2009b29f01a5b48d5abcbbff581963af423547bbbae135df7e9343de`
- Status: **PASS**; actual image inspection completed.

Panels a/b show all four fixed alpha values0,.25,.5,.75 in their true order. The labels say same weights; the legend identifies C4 adapter/2026. Left pooled-confirmation F1 stays on0..1; right candidates-per-negative-image uses its own stated count-rate scale. After v2 the alpha.75 uppermost circle is complete and all labels/legend remain clear. One pink line with circle markers intentionally represents one fixed checkpoint, avoiding an unsupported multi-arm comparison.

Source cross-check: FourCSV rows share checkpoint SHA16078a68facf960ac43b464cf654086106b5c074afe350b42a44ff3737193308. Confirmation F1=.078431,.039216,.039216,.037736;negative FP/image=.600,.650,.625,.700. It is a fixed same-weight diagnostic: alpha0 is not the separately trained baseline, and no best-alpha or object reselection is licensed.

### process_q1_fixed_strength / grayscale

- Path: `C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\visual_review\process_q1_fixed_strength_grayscale.png`
- SHA256: `69fca7937180e0b607585e58f6d1aa778f92986d0938cd8b236923e36351e7d9`
- Status: **PASS**; actual image inspection completed.

Panels a/b show all four fixed alpha values0,.25,.5,.75 in their true order. The labels say same weights; the legend identifies C4 adapter/2026. Left pooled-confirmation F1 stays on0..1; right candidates-per-negative-image uses its own stated count-rate scale. After v2 the alpha.75 uppermost circle is complete and all labels/legend remain clear. The single gray line and circle markers are fully legible; no color key is necessary.

Source cross-check: FourCSV rows share checkpoint SHA16078a68facf960ac43b464cf654086106b5c074afe350b42a44ff3737193308. Confirmation F1=.078431,.039216,.039216,.037736;negative FP/image=.600,.650,.625,.700. It is a fixed same-weight diagnostic: alpha0 is not the separately trained baseline, and no best-alpha or object reselection is licensed.

## Scientific interpretation

**primary metric:** Fixed vortex class1, ungated M3_PSA_x_SAF, per-map image normalization, map>=0.2, IoU strictly>0.5, pooled box-level TP/FP/FN F1. Classification accuracy/F1 are separate measures; negative-image candidate rate is separate from positive GT F1.

**units and uncertainty:** Image counts, normalized intensities, dimensionless GT area/aspect ratios, classification accuracy, cross-entropy, pooled localization F1, and negative candidates/image are labeled consistently. Individual seed markers are descriptive observations; no inferential error bars, confidence intervals, p values, or independent-cohort claims are introduced.

**selection contract:** Eight screen arms use seed2026 and fixed final12. Stage1 development alone locks candidates; no candidate qualifies, so c4 is an unqualified fallback. Baseline/highres/c4 receive the planned additional26/42 seeds. Three-seed internal results do not rerank candidates, alter the diagnostic object, or select an alpha. The flow agrees with this fixed contract.

**history and scope:** Report and contracts disclose the retained4380/1095 split and same-source/leakage risk;39 localization images/45boxes were historically observed. Development27images/32boxes and confirmation12images/13boxes are internal comparisons. The40 historical AI-selected negative images are not expert spatial annotations or additional positive GT boxes. Neither blind testing, external generalization, removal of shortcut behavior, nor original-algorithm superiority is established.

**actual results consistency:** Every figure source CSV was parsed and compared with the visible data patterns/counts. C4 stage1 F1=.048387 versus baseline=.047244 with the same TP3 does not meet the improvement gate. Confirmation c4 F1 values=.039216/.1/0 versus baseline0/0/0 vary by seed. PSA-only higher values in the four-map figure do not replace M3. Same-weight alpha diagnostics include all four prespecified strengths and are not a new search.

**conclusion:** The figures support a bounded internal comparison and descriptive stability/diagnostic review. Their presentation does not establish a qualified or statistically confirmed improvement.

## Observed failures and repair closure

**v1 — process_q1_validation_trajectory, process_q1_training_ce.** Epoch12 was at x-axis right boundary, clipping the right half of endpoint markers in both panels and both views. Separate signed review helper changed only x upper bound12->12.35; source CSV and data arrays preserved. Validation retained v1; CE was reopened again after v3 and is bound only to the v3 final hashes. Evidence: `review/fix_figure_margins_v1_result.json`.

**v2 — result_q1_internal_confirmation, result_q1_four_maps, process_q1_fixed_strength.** Zero localization F1 markers were clipped at the lower axes boundary, including all nine SAF dots; the fixed-strength uppermost alpha.75 circle was suspected near the boundary and confirmed clipped by2.0498px at150dpi. Separate signed review helper set target scatter/line clip_on=False and zorder3, preserving coordinates, axis limits, tick arrays, style, and CSV bytes. All zero circles/squares/triangles and the alpha.75 circle were actually re-seen as complete; no label collision or altered scale. Evidence: `review/fix_zero_markers_v2_result.json`.

**v3 — process_q1_training_ce.** After v1 the shared CE upper limit0.2888245266 still excluded Ridge BCE epoch3 center CE0.2908984346 and clipped its marker. Separate signed review helper changed only the shared CE y upper limit to0.31, retaining zero lower limit, x0..12.35, all data/style/source CSV bytes. Both final color/grayscale views were actually reopened; the Ridge BCE peak and all markers are fully inside the axes with visible upper margin. Evidence: `review/fix_ce_range_v3_result.json`.

No visual failures remain. This PASS concerns report images; case plates and independent numerical/font/frozen-signature acceptance remain separately documented. No frozen source or data were edited by this reviewer.


## Schema metadata normalization

The original JSON and Markdown are preserved byte-for-byte as `p2_report_visual_review_before_method_schema.json` (SHA256 `ac157ef51d445f7ccb7c2549166e4f2befde6e671314a20893329b56af0a8cc5`) and `p2_report_visual_review_before_method_schema.md` (SHA256 `20a01ed225059b34d41bbbdf399a591c966fed34c1b1842a483d080da84c9f19`). Each JSON item now includes the required `actual_view_method` string describing the actual prior `tools.view_image` opening and any completed repair reread. This is schema metadata normalization only: no new image inspection is claimed, no observation/check/result is changed, and all 20 current preview hashes remain exactly as reviewed.
