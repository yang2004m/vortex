# 图表契约

q1：空间形态比较与内部复核。

All 39 historical images were previously observed; internal review, not independent blind testing.

Executed contract: stage1 seed2026 development metrics lock up to two qualified candidates, or one explicitly unqualified fallback. Highres is compared with baseline; the other adaptations with both baseline and highres. Ranking uses unrounded development F1 descending, TP descending, negative FP/image ascending, total parameter count ascending, then arm name ascending. The first locked candidate is the seed2026 mechanism diagnostic object. The three seeds provide descriptive stability review; no three-seed eligibility threshold, second candidate selection, or diagnostic-object reselection is implemented.

正式数据图600dpi；病例板300dpi。均保留TrueType PDF、可编辑SVG及150dpi彩色/灰度预览。

程序布局检查不等于实际视觉质检；图表清单在实际逐图打开前保留pending。

## raw_q1_split_counts

- 核心论点：The comparison preserves the original classification counts.
- 证据：Horizontal count bars; counts are not replicated estimates.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Known same-source train/validation overlap is retained; no leakage correction.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\raw_q1_split_counts.csv

## raw_q1_intensity_distribution

- 核心论点：A fixed balanced illustration subset exposes input brightness variation.
- 证据：Two descriptive histograms; 64 fixed images, 32 per class.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Illustration subset only, balanced by construction; brightness is not a vortex annotation.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\raw_q1_intensity_distribution.csv

## raw_q1_box_geometry

- 核心论点：The historical date folds contain varied box extent and aspect ratio.
- 证据：Scatter of all45 accepted boxes; date-fold marker redundancy.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\raw_q1_box_geometry.csv

## flow_overall_model

- 核心论点：The fixed workflow separates development selection from bounded internal confirmation.
- 证据：Code/protocol-derived workflow; method figure excluded from raw/process/result quotas.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Incremental adaptations; neither original-algorithm reproductions nor independent external validation. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\flow_overall_model.csv

## process_q1_validation_trajectory

- 核心论点：All screen arms follow the same fixed12-epoch schedule.
- 证据：Two aligned line panels with four arms each; epochs are ordered observations.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：One screen seed; no error bars. Auxiliary losses differ in semantics and are not pooled with classification CE.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\process_q1_validation_trajectory.csv

## process_q1_training_ce

- 核心论点：The observed classification optimization paths remain visible for every screen arm.
- 证据：Two aligned line panels with four arms each; epochs are ordered observations.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：One screen seed; no error bars. Auxiliary losses differ in semantics and are not pooled with classification CE.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\process_q1_training_ce.csv

## result_q1_development_screen

- 核心论点：The development screen retains every adaptation and the fixed reference arms.
- 证据：Aligned dot plots of primary development F1 and separate negative guardrail.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Fixed class 1, ungated M3; map >= 0.2; IoU > 0.5; pooled box F1. Highres qualification uses baseline; other adaptations use baseline and highres. Negative candidates are separate from45-box F1. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\result_q1_development_screen.csv

## result_q1_internal_confirmation

- 核心论点：The locked candidates and both controls are shown for every preregistered seed.
- 证据：Individual seed dots; no inferred sampling interval or pooled seed bar.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Fixed class 1, ungated M3; map >= 0.2; IoU > 0.5; pooled box F1. Descriptive stability review only; no three-seed selection threshold or candidate reselection. Seeds share the same observed image set. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\result_q1_internal_confirmation.csv

## result_q1_four_maps

- 核心论点：The four frozen response definitions are retained instead of selecting a favorable map.
- 证据：Four response-specific dot panels with individual training seed markers.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：All panels use fixed class1 and no classification gate; M3 is the preregistered primary. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\result_q1_four_maps.csv

## process_q1_fixed_strength

- 核心论点：The branch-strength response is a fixed same-weight diagnostic, not an alpha search.
- 证据：Two fixed-alpha response curves; all four preregistered strengths shown.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Object fixed as the first stage1 candidate at seed2026; no three-seed reselection, retraining or best-alpha selection. Alpha0 does not make highres/reference backbones identical. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\process_q1_fixed_strength.csv

## case_q1_01

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_01.csv

## case_q1_02

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_02.csv

## case_q1_03

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_03.csv

## case_q1_04

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_04.csv

## case_q1_05

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_05.csv

## case_q1_06

- 核心论点：A filename-order preregistered case shows the same fixed primary map across comparison arms.
- 证据：5 image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.
- 统计口径：image for classification; box for pooled localization F1; training seed shown individually
- 不确定性：No inferential CI or significance claim; seed values are individual observations, not independent cohorts.
- 限制：Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. All 39 historical images were previously observed; internal review, not independent blind testing.
- 源表：C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\reports\source_data\case_q1_06.csv


## Post-training render margin correction v1

Only process_q1_validation_trajectory and process_q1_training_ce: xlim(0,12) -> xlim(0,12.35), preserving original ticks, every line array/style, sourceCSV bytes and all metrics.

Signed helper: C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\review\fix_figure_margins_v1.py SHA256=104f400b6de8b1328863ba0956664d5dbc8ccbedbfaf2bce65ed99253b594f85

Original frozen report SHA256=97e5773a852f85ff2dda5747265213bf464bb97c6b89feb7efdcae1ae2ed37c8; render binding=C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\review\fix_figure_margins_v1_binding.json. Actual review of the four affected color/grayscale previews remains pending.


## Marker visibility correction v2

Two result figures: scatter clip_on=False, zorder=3; mechanism panel b line: same change after measured alpha.75 top overflow. All axis limits/ticks/arrays/styles/CSV bytes preserved.

Helper SHA256=eb2e2edc791563b6287eec102428249032e5045b688e22c87b4af3d12897867b; binding=C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\review\fix_zero_markers_v2_binding.json. Six affected actual previews remain pending. Prior v1 evidence unchanged.


## CE range correction v3

Only process_q1_training_ce shared ylim changes to[0,.31], retaining v1 xlim[0,12.35], all ticks,96 point values/styles and original CSV bytes. Both previews await actual re-review. Helper SHA256=f5ba46a7ce020245ec7172c1555d73f12152e8faee8d8687790e0cb8ff0d9544; binding=C:\Users\DeepLearningGroup\Desktop\classification\classification\空间形态方案对照_20261017\review\fix_ce_range_v3_binding.json.
