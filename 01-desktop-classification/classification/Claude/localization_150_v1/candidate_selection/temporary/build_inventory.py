"""
Build comprehensive image inventory for PPCAM localization candidate selection.
Read-only: does not modify any original files.
"""
import os, hashlib, csv, re, json
from collections import defaultdict
from datetime import datetime

BASE_DIR = r"D:\Study\classification"
IMG_DIR = os.path.join(BASE_DIR, "data", "Aurora", "image")
LOC_TEST_DIR = os.path.join(BASE_DIR, "data", "Aurora", "loc_test")
TRAIN_TXT = os.path.join(BASE_DIR, "data", "Aurora", "train.txt")
VAL_TXT = os.path.join(BASE_DIR, "data", "Aurora", "val.txt")
LABEL_TXT = os.path.join(BASE_DIR, "data", "Aurora", "label.txt")
BOX_TXT = os.path.join(BASE_DIR, "data", "Aurora", "box.txt")
EXP_PHOTOS_DIR = os.path.join(BASE_DIR, "data", "实验需要的照片")
OUT_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection")

# ------------------------------------------------------------
# 1. Parse split files
# ------------------------------------------------------------
def parse_split_file(path):
    """Returns dict: {full_filename: class_label}"""
    entries = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2:
                entries[parts[0]] = parts[1]
            elif len(parts) == 1:
                entries[parts[0]] = ''
    return entries

train_entries = parse_split_file(TRAIN_TXT)
val_entries = parse_split_file(VAL_TXT)
label_entries = parse_split_file(LABEL_TXT)  # full label mapping

print(f"Train entries: {len(train_entries)}")
print(f"Val entries: {len(val_entries)}")
print(f"Label entries: {len(label_entries)}")

# ------------------------------------------------------------
# 2. Helper functions
# ------------------------------------------------------------
def get_base(fname):
    """Strip c_/r_/h_/m_ prefix to get canonical frame name."""
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[2:]
    return fname

def get_station(fname):
    """Extract station prefix: c, r, h, m, or 'none'."""
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[0]
    return 'none'

def parse_timestamp(fname):
    """Extract datetime and station from filename.
    Format: [prefix_]N{YYYYMMDD}G{HHMMSS}.jpg
    Returns: (datetime, date_str, time_str) or (None, None, None)"""
    base = get_base(fname)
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

def get_source_role(fname):
    """Determine source_role for a given filename."""
    base = get_base(fname)
    # Check if this specific file (with prefix) is in train or val
    in_train_specific = fname in train_entries
    in_val_specific = fname in val_entries
    # Check if base is in train/val
    base_in_train = any(get_base(tf) == base for tf in train_entries)
    base_in_val = any(get_base(tf) == base for tf in val_entries)

    if in_train_specific:
        return 'train'
    elif in_val_specific:
        return 'val'
    elif base_in_train:
        return 'train'
    elif base_in_val:
        return 'val'
    else:
        return 'unused_raw'

# ------------------------------------------------------------
# 3. Parse box.txt for existing annotations
# ------------------------------------------------------------
existing_boxes = {}
with open(BOX_TXT, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        fname = parts[0]
        coords = [float(x) for x in parts[1:]]
        # Group into (x1,y1,x2,y2) tuples
        boxes = []
        for i in range(0, len(coords), 4):
            if i + 3 < len(coords):
                boxes.append(tuple(coords[i:i+4]))
        existing_boxes[fname] = boxes

print(f"Existing box annotations: {len(existing_boxes)} images")

# ------------------------------------------------------------
# 4. Scan loc_test images
# ------------------------------------------------------------
loc_test_images = sorted([f for f in os.listdir(LOC_TEST_DIR) if f.endswith('.jpg')])
print(f"loc_test images: {len(loc_test_images)}")

existing_39_inventory = []
for fname in loc_test_images:
    filepath = os.path.join(LOC_TEST_DIR, fname)
    stat = os.stat(filepath)
    dt, date_str, time_str = parse_timestamp(fname)
    boxes = existing_boxes.get(fname, [])
    existing_39_inventory.append({
        'filename': fname,
        'source_path': filepath,
        'source_role': 'loc_test_existing',
        'station': get_station(fname),
        'timestamp': dt.isoformat() if dt else '',
        'date': date_str or '',
        'time': time_str or '',
        'file_size': stat.st_size,
        'num_boxes': len(boxes),
        'boxes': boxes,
    })

# ------------------------------------------------------------
# 5. Scan image/ pool
# ------------------------------------------------------------
all_pool = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')])
print(f"Image pool: {len(all_pool)}")

# Build base-level mapping
base_to_files = defaultdict(list)
for fname in all_pool:
    base = get_base(fname)
    base_to_files[base].append(fname)

print(f"Unique base events: {len(base_to_files)}")

# Determine source_role for each base
base_roles = {}
for base, files in base_to_files.items():
    roles = set()
    for f in files:
        roles.add(get_source_role(f))
    if 'val' in roles and 'train' not in roles:
        base_roles[base] = 'val'
    elif 'train' in roles:
        base_roles[base] = 'train'
    elif 'unused_raw' in roles:
        base_roles[base] = 'unused_raw'
    else:
        base_roles[base] = 'unknown'

role_counts = defaultdict(int)
for role in base_roles.values():
    role_counts[role] += 1
print(f"Base event roles: {dict(role_counts)}")

# Count by prefix in pool
prefix_counts = defaultdict(int)
for fname in all_pool:
    prefix_counts[get_station(fname)] += 1
print(f"By station prefix: {dict(prefix_counts)}")

# ------------------------------------------------------------
# 6. Build candidate pool (one representative per base event)
# ------------------------------------------------------------
candidate_pool = []
for base, files in sorted(base_to_files.items()):
    role = base_roles[base]
    dt, date_str, time_str = parse_timestamp(base)

    # Pick best representative: prefer non-prefixed, then r_, then c_, then h_, then m_
    prefix_priority = {'none': 0, 'r': 1, 'c': 2, 'h': 3, 'm': 4}
    best_file = min(files, key=lambda f: prefix_priority.get(get_station(f), 99))

    # Get all stations available for this base
    stations_available = sorted(set(get_station(f) for f in files))

    # Count total versions
    total_versions = len(files)

    # Get the preferred representative's full path
    rep_path = os.path.join(IMG_DIR, best_file)

    # Get class label
    class_label = ''
    for f in files:
        if f in train_entries:
            class_label = train_entries[f]
            break
        if f in val_entries:
            class_label = val_entries[f]
            break

    candidate_pool.append({
        'base_name': base,
        'representative_file': best_file,
        'source_path': rep_path,
        'source_role': role,
        'station': get_station(best_file),
        'stations_available': ','.join(stations_available),
        'total_versions': total_versions,
        'all_files': '|'.join(sorted(files)),
        'timestamp': dt.isoformat() if dt else '',
        'date': date_str or '',
        'time': time_str or '',
        'class_label': class_label,
    })

print(f"Candidate pool (unique events): {len(candidate_pool)}")

# ------------------------------------------------------------
# 7. Event grouping (time-adjacent frames)
# ------------------------------------------------------------
# Sort by timestamp
dated_candidates = [c for c in candidate_pool if c['timestamp']]
dated_candidates.sort(key=lambda c: c['timestamp'])

# Group into events: consecutive frames within 10 minutes on same date
from datetime import timedelta
event_groups = []
current_event = []
current_date = None
TIME_GAP = timedelta(minutes=10)

for c in dated_candidates:
    dt = datetime.fromisoformat(c['timestamp'])
    c_date = c['date']

    if current_event and current_date == c_date:
        prev_dt = datetime.fromisoformat(current_event[-1]['timestamp'])
        if dt - prev_dt <= TIME_GAP:
            current_event.append(c)
        else:
            event_groups.append(current_event)
            current_event = [c]
    else:
        if current_event:
            event_groups.append(current_event)
        current_event = [c]
        current_date = c_date

if current_event:
    event_groups.append(current_event)

# Assign event IDs
event_id = 0
for group in event_groups:
    event_id += 1
    for c in group:
        c['event_group'] = f"E{event_id:04d}"
    if len(group) == 1:
        c['event_type'] = 'isolated'
    elif len(group) <= 5:
        for c in group:
            c['event_type'] = 'small_burst'
    elif len(group) <= 20:
        for c in group:
            c['event_type'] = 'medium_burst'
    else:
        for c in group:
            c['event_type'] = 'large_burst'

# Handle undated candidates
for c in candidate_pool:
    if 'event_group' not in c:
        event_id += 1
        c['event_group'] = f"E{event_id:04d}"
        c['event_type'] = 'undated'

print(f"Event groups: {event_id}")

# Event size distribution
event_sizes = defaultdict(int)
for c in candidate_pool:
    event_sizes[c.get('event_type', 'unknown')] += 1
print(f"Event type distribution: {dict(event_sizes)}")

# ------------------------------------------------------------
# 8. Save inventory
# ------------------------------------------------------------
# Save candidate pool
pool_path = os.path.join(OUT_DIR, "temporary", "candidate_pool_raw.json")
with open(pool_path, 'w', encoding='utf-8') as f:
    json.dump(candidate_pool, f, ensure_ascii=False, indent=2)
print(f"Saved candidate pool: {pool_path}")

# Save existing 39 inventory
existing_path = os.path.join(OUT_DIR, "temporary", "existing_39_inventory.json")
with open(existing_path, 'w', encoding='utf-8') as f:
    json.dump(existing_39_inventory, f, ensure_ascii=False, indent=2)
print(f"Saved existing 39: {existing_path}")

# Summary stats
print("\n=== SUMMARY ===")
print(f"Total unique base events: {len(candidate_pool)}")
print(f"  train: {role_counts.get('train', 0)}")
print(f"  val: {role_counts.get('val', 0)}")
print(f"  unused_raw: {role_counts.get('unused_raw', 0)}")
print(f"Existing loc_test: {len(existing_39_inventory)}")
print(f"Event groups: {event_id}")
print(f"  isolated: {event_sizes.get('isolated', 0)}")
print(f"  small_burst: {event_sizes.get('small_burst', 0)}")
print(f"  medium_burst: {event_sizes.get('medium_burst', 0)}")
print(f"  large_burst: {event_sizes.get('large_burst', 0)}")
