"""
Fix excluded quality list based on raw quality metrics.
Generate excluded_quality.csv with properly identified bad images.
"""
import csv, os

BASE_DIR = r"D:\Study\classification"
MANIFEST_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection", "manifests")

# Load all candidates
with open(os.path.join(MANIFEST_DIR, 'all_candidate_pool.csv'), 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    all_candidates = list(reader)

# Define exclusion criteria
excluded = []
for c in all_candidates:
    mb = float(c['mean_brightness'])
    blur = float(c['blur_score'])
    contrast = float(c['contrast'])
    under = float(c['underexposed_ratio'])
    over = float(c['overexposed_ratio'])

    reasons = []
    if mb < 8:
        reasons.append('extremely_dark')
    if blur < 3:
        reasons.append('very_blurry')
    if contrast < 8:
        reasons.append('ultra_low_contrast')
    if under > 0.6:
        reasons.append('severely_underexposed')
    if over > 0.3:
        reasons.append('overexposed')

    # Exclude if 2+ bad indicators OR any extreme condition
    if len(reasons) >= 2 or mb < 4 or blur < 1.5 or under > 0.7:
        c['exclusion_reasons'] = ';'.join(reasons)
        excluded.append(c)

print(f"Excluded images: {len(excluded)}")

# Write excluded CSV
CSV_COLUMNS = [
    'candidate_id', 'filename', 'base_name', 'source_path', 'source_role',
    'sha256', 'width', 'height', 'station', 'timestamp', 'date',
    'event_group', 'canonical_frame_group', 'duplicate_group',
    'current_class_label', 'mean_brightness', 'contrast', 'blur_score',
    'underexposed_ratio', 'overexposed_ratio', 'visual_category',
    'visual_reason', 'manual_vortex_visible', 'manual_difficulty',
    'manual_include', 'manual_reason', 'review_status',
]

filepath = os.path.join(MANIFEST_DIR, 'excluded_quality.csv')
with open(filepath, 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction='ignore')
    writer.writeheader()
    for row in excluded:
        filtered = {k: row.get(k, '') for k in CSV_COLUMNS}
        filtered['visual_reason'] = row.get('exclusion_reasons', '')
        writer.writerow(filtered)
print(f"Wrote {filepath}: {len(excluded)} rows")

# Show breakdown
print("\nExclusion breakdown:")
for c in excluded:
    print(f"  {c['candidate_id']}: {c['filename']} | brightness={c['mean_brightness']} blur={c['blur_score']} contrast={c['contrast']} under={c['underexposed_ratio']} | {c.get('exclusion_reasons','')}")
