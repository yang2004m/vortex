"""
Add extra metadata columns to the manifests that were computed but not written.
"""
import csv, json, os

BASE_DIR = r"D:\Study\classification"
MANIFEST_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection", "manifests")

# Load the base events data
with open(os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection", "temporary", "candidate_pool_raw.json"), 'r', encoding='utf-8') as f:
    base_events = json.load(f)

# Build lookup by base_name
base_lookup = {}
for be in base_events:
    base_lookup[be['base_name']] = be

# Load all_candidate_pool.csv
with open(os.path.join(MANIFEST_DIR, 'all_candidate_pool.csv'), 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    existing_columns = reader.fieldnames
    candidates = list(reader)

print(f"Existing columns: {existing_columns}")
print(f"Candidates: {len(candidates)}")

# New columns to add
new_columns = ['stations_available', 'event_type', 'n_val_versions', 'n_train_versions']

# Update candidates with extra data
for c in candidates:
    base = c.get('base_name', '')
    be = base_lookup.get(base, {})

    # Extract stations
    if not c.get('stations_available'):
        c['stations_available'] = be.get('stations_available', '')

    # Event type
    if not c.get('event_type'):
        c['event_type'] = be.get('event_type', '')

    # N val/train versions
    c['n_val_versions'] = str(be.get('n_val', ''))
    c['n_train_versions'] = str(be.get('n_train', ''))

# Updated columns
updated_columns = list(existing_columns)
for col in new_columns:
    if col not in updated_columns:
        updated_columns.append(col)

# Write updated CSV
filepath = os.path.join(MANIFEST_DIR, 'all_candidate_pool.csv')
with open(filepath, 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=updated_columns, extrasaction='ignore')
    writer.writeheader()
    for row in candidates:
        writer.writerow(row)
print(f"Updated {filepath} with columns: {new_columns}")

# Also update clear and balanced pools
for pool_name in ['clear_candidate_pool.csv', 'balanced_candidate_pool.csv']:
    pool_path = os.path.join(MANIFEST_DIR, pool_name)
    with open(pool_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        existing_cols = reader.fieldnames
        pool_candidates = list(reader)

    pool_updated_cols = list(existing_cols)
    for col in new_columns:
        if col not in pool_updated_cols:
            pool_updated_cols.append(col)

    for c in pool_candidates:
        base = c.get('base_name', '')
        be = base_lookup.get(base, {})
        if not c.get('stations_available'):
            c['stations_available'] = be.get('stations_available', '')
        if not c.get('event_type'):
            c['event_type'] = be.get('event_type', '')
        c['n_val_versions'] = str(be.get('n_val', ''))
        c['n_train_versions'] = str(be.get('n_train', ''))

    with open(pool_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=pool_updated_cols, extrasaction='ignore')
        writer.writeheader()
        for row in pool_candidates:
            writer.writerow(row)
    print(f"Updated {pool_path}: {len(pool_candidates)} rows")

print("Done adding extra columns.")
