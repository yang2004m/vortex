import json, csv
from collections import defaultdict

# Load all candidates
with open(r'D:\Study\classification\Claude\localization_150_v1\candidate_selection\manifests\all_candidate_pool.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    candidates = list(reader)

print(f'Total candidates: {len(candidates)}')

print('\n=== Worst brightness (mean_brightness < 8) ===')
dark = [c for c in candidates if float(c['mean_brightness']) < 8]
dark.sort(key=lambda c: float(c['mean_brightness']))
for c in dark[:15]:
    print(f"  {c['candidate_id']}: {c['filename']}, brightness={c['mean_brightness']}, blur={c['blur_score']}, contrast={c['contrast']}")
print(f'Total very dark: {len(dark)}')

print('\n=== Worst blur (blur_score < 3) ===')
blurry = [c for c in candidates if float(c['blur_score']) < 3]
blurry.sort(key=lambda c: float(c['blur_score']))
for c in blurry[:15]:
    print(f"  {c['candidate_id']}: {c['filename']}, blur={c['blur_score']}, brightness={c['mean_brightness']}")
print(f'Total very blurry: {len(blurry)}')

print('\n=== Lowest contrast (contrast < 10) ===')
lowcon = [c for c in candidates if float(c['contrast']) < 10]
lowcon.sort(key=lambda c: float(c['contrast']))
for c in lowcon[:15]:
    print(f"  {c['candidate_id']}: {c['filename']}, contrast={c['contrast']}, brightness={c['mean_brightness']}")
print(f'Total very low contrast: {len(lowcon)}')

print('\n=== High underexposed (>50% dark) ===')
under = [c for c in candidates if float(c['underexposed_ratio']) > 0.5]
print(f'Total severely underexposed: {len(under)}')
if under:
    for c in under[:10]:
        print(f"  {c['candidate_id']}: {c['filename']}, under={c['underexposed_ratio']}")

print('\n=== Quality score distribution ===')
scores = [int(c.get('quality_score', 0)) for c in candidates]
print(f'Min: {min(scores)}, Max: {max(scores)}, Mean: {sum(scores)/len(scores):.1f}')
score_dist = defaultdict(int)
for s in scores:
    score_dist[s] += 1
for s in sorted(score_dist.keys())[:20]:
    print(f'  Score {s}: {score_dist[s]}')

# Combined bad: dark AND blurry
bad = [c for c in candidates if float(c['mean_brightness']) < 8 and float(c['blur_score']) < 5]
print(f'\nDark AND blurry: {len(bad)}')

# Images to exclude: quality_score <= 10
exclude = [c for c in candidates if int(c.get('quality_score', 0)) <= 10]
print(f'\nQuality score <= 10: {len(exclude)}')
for c in exclude[:20]:
    print(f"  {c['candidate_id']}: {c['filename']}, score={c.get('quality_score')}, brightness={c['mean_brightness']}, blur={c['blur_score']}")
