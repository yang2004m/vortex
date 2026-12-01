"""
Build manifest CSV files and candidate pools.
Uses inventory data + quality metrics to select diverse candidates.
Does NOT make visual judgments about vortex presence.
"""
import os, json, csv, re
from collections import defaultdict
from datetime import datetime, timedelta

BASE_DIR = r"D:\Study\classification"
OUT_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection")
MANIFEST_DIR = os.path.join(OUT_DIR, "manifests")

# Load inventory
with open(os.path.join(OUT_DIR, "temporary", "pool_inventory.json"), 'r', encoding='utf-8') as f:
    pool = json.load(f)

with open(os.path.join(OUT_DIR, "temporary", "loc_test_inventory.json"), 'r', encoding='utf-8') as f:
    loc_test = json.load(f)

with open(os.path.join(OUT_DIR, "temporary", "candidate_pool_raw.json"), 'r', encoding='utf-8') as f:
    base_events = json.load(f)

print(f"Pool: {len(pool)}, loc_test: {len(loc_test)}, base events: {len(base_events)}")

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def get_base(fname):
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[2:]
    return fname

def get_station(fname):
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[0]
    return 'none'

def parse_timestamp(base):
    match = re.match(r'N(\d{8})G(\d{6})', base)
    if match:
        date_str = match.group(1)
        time_str = match.group(2)
        try:
            dt = datetime.strptime(date_str + time_str, '%Y%m%d%H%M%S')
            return dt, date_str, time_str
        except:
            return None, date_str, time_str
    return None, None, None

# ------------------------------------------------------------
# Build base-level grouping
# ------------------------------------------------------------
base_to_items = defaultdict(list)
for item in pool:
    base_to_items[get_base(item['filename'])].append(item)

print(f"Unique base events: {len(base_to_items)}")

# Build event groups (time-adjacent within same date, <= 10 min gap)
base_list = []
for base, items in base_to_items.items():
    dt, date_str, time_str = parse_timestamp(base)
    # Get best representative: prefer 'none' prefix, then r_, then val entries
    none_items = [i for i in items if get_station(i['filename']) == 'none']
    val_items = [i for i in items if i['source_role'] == 'val']
    r_items = [i for i in items if get_station(i['filename']) == 'r']

    if none_items:
        rep = none_items[0]
    elif val_items:
        rep = val_items[0]
    elif r_items:
        rep = r_items[0]
    else:
        rep = items[0]

    base_list.append({
        'base': base,
        'rep': rep,
        'items': items,
        'dt': dt,
        'date_str': date_str,
        'time_str': time_str,
        'stations': sorted(set(get_station(i['filename']) for i in items)),
        'n_val': len([i for i in items if i['source_role'] == 'val']),
        'n_train': len([i for i in items if i['source_role'] == 'train']),
    })

# Sort by timestamp
base_list.sort(key=lambda b: b['dt'] if b['dt'] else datetime(1900,1,1))

# Assign event groups
TIME_GAP = timedelta(minutes=10)
event_groups = []
current_group = []
current_date = None

for b in base_list:
    if b['dt'] is None:
        continue
    if current_group and current_date == b['date_str']:
        prev_dt = current_group[-1]['dt']
        if b['dt'] - prev_dt <= TIME_GAP:
            current_group.append(b)
        else:
            if current_group:
                event_groups.append(current_group)
            current_group = [b]
    else:
        if current_group:
            event_groups.append(current_group)
        current_group = [b]
        current_date = b['date_str']

if current_group:
    event_groups.append(current_group)

# Assign event IDs
event_id_counter = 0
event_map = {}
for group in event_groups:
    event_id_counter += 1
    eid = f"EVT_{event_id_counter:04d}"
    for b in group:
        b['event_group'] = eid
        event_map[b['base']] = eid

# Handle undated
for b in base_list:
    if 'event_group' not in b:
        event_id_counter += 1
        b['event_group'] = f"EVT_{event_id_counter:04d}"

print(f"Event groups: {event_id_counter}")

# ------------------------------------------------------------
# Compute duplicate groups (same base name, different prefixes)
# ------------------------------------------------------------
canonical_groups = defaultdict(list)
for b in base_list:
    canonical_groups[b['base']].append(b)

# Assign canonical_frame_group
for base, group in canonical_groups.items():
    cg_id = f"CFG_{abs(hash(base)) % 100000:05d}"
    for b in group:
        b['canonical_frame_group'] = cg_id

# ------------------------------------------------------------
# Quality score for filtering
# ------------------------------------------------------------
def quality_score(item):
    """Higher is better quality. Penalize extreme darkness and extreme blur."""
    score = 0.0
    mb = item.get('mean_brightness', 0)
    blur = item.get('blur_score', 0)
    contrast = item.get('contrast', 0)
    under = item.get('underexposed_ratio', 0)
    over = item.get('overexposed_ratio', 0)

    # Brightness: prefer 10-100 range for aurora
    if 10 <= mb <= 80:
        score += 10
    elif 5 <= mb < 10 or 80 < mb <= 120:
        score += 5
    else:
        score += 0

    # Sharpness: higher blur_score = sharper
    if blur > 20:
        score += 10
    elif blur > 10:
        score += 5
    else:
        score += 0

    # Contrast
    if contrast > 30:
        score += 5
    elif contrast > 15:
        score += 3

    # No extreme underexposure
    if under < 0.1:
        score += 5
    elif under < 0.3:
        score += 2

    # No extreme overexposure
    if over < 0.05:
        score += 5

    return score

# ------------------------------------------------------------
# Classify images by quality and source_role
# ------------------------------------------------------------
# For each base event, categorize the best representative
quality_categories = defaultdict(list)

for b in base_list:
    rep = b['rep']
    qs = quality_score(rep)
    b['quality_score'] = qs

    mb = rep.get('mean_brightness', 0)
    blur = rep.get('blur_score', 0)
    under = rep.get('underexposed_ratio', 0)
    over = rep.get('overexposed_ratio', 0)

    # Quality flags
    if mb < 3 or under > 0.8 or blur < 1.0:
        quality_categories['bad_quality'].append(b)
    elif mb < 5 or blur < 3.0 or over > 0.3:
        quality_categories['poor_quality'].append(b)
    elif qs >= 20:
        quality_categories['good_quality'].append(b)
    elif qs >= 12:
        quality_categories['medium_quality'].append(b)
    else:
        quality_categories['low_quality'].append(b)

for cat, items in quality_categories.items():
    print(f"  {cat}: {len(items)} base events")

# ------------------------------------------------------------
# Build candidate pools
# ------------------------------------------------------------
# Candidate ID counter
cid_counter = 0

def make_candidate_id():
    global cid_counter
    cid_counter += 1
    return f"C{cid_counter:05d}"

# All candidates from pool (not loc_test)
all_candidates = []
for b in base_list:
    rep = b['rep']
    dt, date_str, time_str = parse_timestamp(b['base'])
    cid = make_candidate_id()

    # Determine visual category (left blank for human)
    visual_category = ''
    visual_reason = ''

    all_candidates.append({
        'candidate_id': cid,
        'filename': rep['filename'],
        'base_name': b['base'],
        'source_path': rep['source_path'],
        'source_role': rep['source_role'],
        'sha256': rep['sha256'],
        'width': rep['width'],
        'height': rep['height'],
        'station': rep['station'],
        'timestamp': dt.isoformat() if dt else '',
        'date': date_str or '',
        'event_group': b.get('event_group', ''),
        'canonical_frame_group': b.get('canonical_frame_group', ''),
        'duplicate_group': '',
        'current_class_label': rep.get('class_label', ''),
        'mean_brightness': rep['mean_brightness'],
        'contrast': rep['contrast'],
        'blur_score': rep['blur_score'],
        'underexposed_ratio': rep['underexposed_ratio'],
        'overexposed_ratio': rep['overexposed_ratio'],
        'visual_category': visual_category,
        'visual_reason': visual_reason,
        'manual_vortex_visible': '',
        'manual_difficulty': '',
        'manual_include': '',
        'manual_reason': '',
        'review_status': 'pending',
        'quality_score': b['quality_score'],
        'n_val_versions': b['n_val'],
        'n_train_versions': b['n_train'],
        'stations_available': ','.join(b['stations']),
        'event_type': 'isolated' if sum(1 for bb in base_list if bb.get('event_group') == b.get('event_group')) == 1 else 'burst',
    })

print(f"All candidates: {len(all_candidates)}")

# ------------------------------------------------------------
# Pool A: clear_candidates (~180-220)
# Strategy: good quality + val-preferred + diverse events
# ------------------------------------------------------------
# Sort by: source_role (val first) > quality_score (desc)
val_candidates = [c for c in all_candidates if c['source_role'] == 'val']
train_candidates = [c for c in all_candidates if c['source_role'] == 'train']

# Sort val by quality
val_candidates.sort(key=lambda c: (c['quality_score'], c['mean_brightness']), reverse=True)
train_candidates.sort(key=lambda c: (c['quality_score'], c['mean_brightness']), reverse=True)

# Pick diverse set: one per event group where possible
used_events_a = set()
used_dates_a = set()
clear_pool_a = []

# First pass: pick best val candidate from each event (good quality only)
for c in val_candidates:
    if c['quality_score'] < 15:
        continue
    evt = c['event_group']
    if evt not in used_events_a:
        used_events_a.add(evt)
        used_dates_a.add(c['date'])
        clear_pool_a.append(c)

print(f"Pool A - first pass (val, per-event, good quality): {len(clear_pool_a)}")

# Second pass: add more val candidates from under-represented dates
date_counts_a = defaultdict(int)
for c in clear_pool_a:
    date_counts_a[c['date']] += 1

for c in val_candidates:
    if len(clear_pool_a) >= 220:
        break
    if c['candidate_id'] in {x['candidate_id'] for x in clear_pool_a}:
        continue
    if c['quality_score'] < 12:
        continue
    if date_counts_a.get(c['date'], 0) < 3:
        used_events_a.add(c['event_group'])
        date_counts_a[c['date']] += 1
        clear_pool_a.append(c)

print(f"Pool A - after val pass: {len(clear_pool_a)}")

# Third pass: add train candidates if needed to reach target
if len(clear_pool_a) < 180:
    for c in train_candidates:
        if len(clear_pool_a) >= 220:
            break
        if c['candidate_id'] in {x['candidate_id'] for x in clear_pool_a}:
            continue
        if c['quality_score'] < 15:
            continue
        if c['event_group'] not in used_events_a:
            used_events_a.add(c['event_group'])
            date_counts_a[c['date']] += 1
            clear_pool_a.append(c)

print(f"Pool A - final: {len(clear_pool_a)}")

# ------------------------------------------------------------
# Pool B: balanced_candidates (~100-150)
# Strategy: diverse difficulty, different events from Pool A, medium/lower quality
# ------------------------------------------------------------
used_events_b = set(c['event_group'] for c in clear_pool_a)
balanced_pool_b = []

# Pick from remaining val candidates first
remaining_val = [c for c in val_candidates if c['candidate_id'] not in {x['candidate_id'] for x in clear_pool_a}]
remaining_train = [c for c in train_candidates if c['candidate_id'] not in {x['candidate_id'] for x in clear_pool_a}]

# Priority: different events from Pool A
for c in remaining_val:
    if len(balanced_pool_b) >= 150:
        break
    if c['quality_score'] < 5:
        continue
    if c['event_group'] not in used_events_b:
        used_events_b.add(c['event_group'])
        balanced_pool_b.append(c)

print(f"Pool B - val different events: {len(balanced_pool_b)}")

# Add more val candidates up to 100
for c in remaining_val:
    if len(balanced_pool_b) >= 100:
        break
    if c['candidate_id'] in {x['candidate_id'] for x in balanced_pool_b}:
        continue
    if c['quality_score'] < 8:
        continue
    balanced_pool_b.append(c)

print(f"Pool B - val expanded: {len(balanced_pool_b)}")

# Add train candidates to fill to 150
for c in remaining_train:
    if len(balanced_pool_b) >= 150:
        break
    if c['candidate_id'] in {x['candidate_id'] for x in balanced_pool_b}:
        continue
    if c['quality_score'] < 8:
        continue
    balanced_pool_b.append(c)

print(f"Pool B - final: {len(balanced_pool_b)}")

# ------------------------------------------------------------
# Existing 39 manifest
# ------------------------------------------------------------
existing_39 = []
for idx, item in enumerate(loc_test):
    dt, date_str, time_str = parse_timestamp(item['base_name'])
    existing_39.append({
        'candidate_id': f"EX{idx+1:03d}",
        'filename': item['filename'],
        'base_name': item['base_name'],
        'source_path': item['source_path'],
        'source_role': item['source_role'],
        'sha256': item['sha256'],
        'width': item['width'],
        'height': item['height'],
        'station': item['station'],
        'timestamp': dt.isoformat() if dt else '',
        'date': date_str or '',
        'event_group': '',
        'canonical_frame_group': '',
        'duplicate_group': '',
        'current_class_label': '',
        'mean_brightness': item['mean_brightness'],
        'contrast': item['contrast'],
        'blur_score': item['blur_score'],
        'underexposed_ratio': item['underexposed_ratio'],
        'overexposed_ratio': item['overexposed_ratio'],
        'visual_category': '',
        'visual_reason': '',
        'manual_vortex_visible': '',
        'manual_difficulty': '',
        'manual_include': '',
        'manual_reason': '',
        'review_status': 'existing',
    })

# ------------------------------------------------------------
# Excluded (bad quality)
# ------------------------------------------------------------
excluded_bad = [c for c in all_candidates if c['quality_score'] < 5]

# ------------------------------------------------------------
# Write CSV manifests
# ------------------------------------------------------------
CSV_COLUMNS = [
    'candidate_id', 'filename', 'base_name', 'source_path', 'source_role',
    'sha256', 'width', 'height', 'station', 'timestamp', 'date',
    'event_group', 'canonical_frame_group', 'duplicate_group',
    'current_class_label', 'mean_brightness', 'contrast', 'blur_score',
    'underexposed_ratio', 'overexposed_ratio', 'visual_category',
    'visual_reason', 'manual_vortex_visible', 'manual_difficulty',
    'manual_include', 'manual_reason', 'review_status',
]

def write_csv(filename, rows):
    filepath = os.path.join(MANIFEST_DIR, filename)
    with open(filepath, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            # Only include CSV_COLUMNS fields
            filtered = {k: row.get(k, '') for k in CSV_COLUMNS}
            writer.writerow(filtered)
    print(f"  Wrote {filepath}: {len(rows)} rows")

write_csv('existing_39_manifest.csv', existing_39)
write_csv('clear_candidate_pool.csv', clear_pool_a)
write_csv('balanced_candidate_pool.csv', balanced_pool_b)
write_csv('all_candidate_pool.csv', all_candidates)
write_csv('excluded_quality.csv', excluded_bad)

# ------------------------------------------------------------
# Event groups CSV
# ------------------------------------------------------------
event_csv_path = os.path.join(MANIFEST_DIR, 'event_groups.csv')
with open(event_csv_path, 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['event_group', 'date', 'n_frames', 'n_candidates',
                     'first_timestamp', 'last_timestamp', 'stations',
                     'has_val_candidate', 'n_in_pool_a', 'n_in_pool_b'])

    # Build event summaries
    event_summaries = defaultdict(lambda: {
        'dates': set(), 'frames': [], 'stations': set(),
        'has_val': False, 'n_a': 0, 'n_b': 0,
    })

    pool_a_ids = {c['candidate_id'] for c in clear_pool_a}
    pool_b_ids = {c['candidate_id'] for c in balanced_pool_b}

    for c in all_candidates:
        evt = c['event_group']
        if not evt:
            continue
        es = event_summaries[evt]
        es['dates'].add(c['date'])
        es['frames'].append(c)
        if c['station']:
            es['stations'].add(c['station'])
        if c['source_role'] == 'val':
            es['has_val'] = True
        if c['candidate_id'] in pool_a_ids:
            es['n_a'] += 1
        if c['candidate_id'] in pool_b_ids:
            es['n_b'] += 1

    for evt in sorted(event_summaries.keys()):
        es = event_summaries[evt]
        frames = sorted(es['frames'], key=lambda c: c['timestamp'])
        writer.writerow([
            evt,
            ','.join(sorted(es['dates'])),
            len(frames),
            len(frames),
            frames[0]['timestamp'] if frames else '',
            frames[-1]['timestamp'] if frames else '',
            ','.join(sorted(es['stations'])),
            es['has_val'],
            es['n_a'],
            es['n_b'],
        ])
print(f"  Wrote {event_csv_path}")

# ------------------------------------------------------------
# Summary stats
# ------------------------------------------------------------
print("\n=== FINAL SUMMARY ===")
print(f"Existing 39: {len(existing_39)}")
print(f"Pool A (clear candidates): {len(clear_pool_a)}")
print(f"Pool B (balanced candidates): {len(balanced_pool_b)}")
print(f"All candidates: {len(all_candidates)}")
print(f"Excluded (bad quality): {len(excluded_bad)}")

# Source role breakdown for pools
for pool_name, pool_data in [("Pool A", clear_pool_a), ("Pool B", balanced_pool_b)]:
    roles = defaultdict(int)
    for c in pool_data:
        roles[c['source_role']] += 1
    print(f"{pool_name} by role: {dict(roles)}")

# Date coverage
for pool_name, pool_data in [("Pool A", clear_pool_a), ("Pool B", balanced_pool_b), ("All", all_candidates)]:
    dates = set(c['date'] for c in pool_data if c['date'])
    print(f"{pool_name}: {len(dates)} unique dates")

# Event coverage
pool_a_events = set(c['event_group'] for c in clear_pool_a)
pool_b_events = set(c['event_group'] for c in balanced_pool_b)
all_events = set(c['event_group'] for c in all_candidates)
print(f"Pool A events: {len(pool_a_events)}")
print(f"Pool B events: {len(pool_b_events)}")
print(f"Events in B not in A: {len(pool_b_events - pool_a_events)}")
