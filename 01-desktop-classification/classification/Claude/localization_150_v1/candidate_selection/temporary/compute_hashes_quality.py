"""
Compute SHA256 hashes and image quality metrics for all candidate images.
Read-only: opens images for reading only.
"""
import os, hashlib, json, csv
from collections import defaultdict
import numpy as np
from PIL import Image, ImageStat

BASE_DIR = r"D:\Study\classification"
IMG_DIR = os.path.join(BASE_DIR, "data", "Aurora", "image")
LOC_TEST_DIR = os.path.join(BASE_DIR, "data", "Aurora", "loc_test")
TRAIN_TXT = os.path.join(BASE_DIR, "data", "Aurora", "train.txt")
VAL_TXT = os.path.join(BASE_DIR, "data", "Aurora", "val.txt")
OUT_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection")

def get_base(fname):
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[2:]
    return fname

def get_station(fname):
    if len(fname) > 2 and fname[1] == '_' and fname[0] in 'crmh':
        return fname[0]
    return 'none'

def compute_sha256(filepath):
    """Compute SHA256 hash of file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def compute_quality_metrics(filepath):
    """Compute image quality metrics.
    Returns dict with mean_brightness, contrast, blur_score,
    underexposed_ratio, overexposed_ratio, width, height."""
    try:
        img = Image.open(filepath).convert('L')  # Grayscale for analysis
        arr = np.array(img, dtype=np.float64)
        width, height = img.size

        # Mean brightness (0-255)
        mean_brightness = float(np.mean(arr))

        # Contrast = std dev of pixel values
        contrast = float(np.std(arr))

        # Blur score: variance of Laplacian (higher = sharper)
        # Simple approximation: compute gradient magnitude
        gy, gx = np.gradient(arr)
        gmag = np.sqrt(gy**2 + gx**2)
        blur_score = float(np.var(gmag))  # Variance of gradient magnitude

        # Underexposed: fraction of pixels < 10
        underexposed_ratio = float(np.sum(arr < 10) / arr.size)

        # Overexposed: fraction of pixels > 245
        overexposed_ratio = float(np.sum(arr > 245) / arr.size)

        return {
            'width': width,
            'height': height,
            'mean_brightness': round(mean_brightness, 2),
            'contrast': round(contrast, 2),
            'blur_score': round(blur_score, 2),
            'underexposed_ratio': round(underexposed_ratio, 6),
            'overexposed_ratio': round(overexposed_ratio, 6),
        }
    except Exception as e:
        return {
            'width': 0, 'height': 0,
            'mean_brightness': -1, 'contrast': -1, 'blur_score': -1,
            'underexposed_ratio': -1, 'overexposed_ratio': -1,
            'error': str(e),
        }

# Load split entries
def parse_split(path):
    entries = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(',', ' ').split()
            if len(parts) >= 2:
                entries[parts[0]] = parts[1]
    return entries

train_entries = parse_split(TRAIN_TXT)
val_entries = parse_split(VAL_TXT)

# ------------------------------------------------------------
# Process all images in image/ pool
# ------------------------------------------------------------
all_images = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')])
print(f"Processing {len(all_images)} images from image/ pool...")

pool_inventory = []
sha256_map = defaultdict(list)
processed = 0

for fname in all_images:
    filepath = os.path.join(IMG_DIR, fname)
    sha = compute_sha256(filepath)
    sha256_map[sha].append(fname)
    metrics = compute_quality_metrics(filepath)

    # Determine source_role
    if fname in val_entries:
        source_role = 'val'
    elif fname in train_entries:
        source_role = 'train'
    else:
        # Check if base is in train or val
        base = get_base(fname)
        base_in_train = any(get_base(tf) == base for tf in train_entries)
        base_in_val = any(get_base(tf) == base for tf in val_entries)
        if base_in_train:
            source_role = 'train'
        elif base_in_val:
            source_role = 'val'
        else:
            source_role = 'unused_raw'

    class_label = ''
    if fname in train_entries:
        class_label = train_entries[fname]
    elif fname in val_entries:
        class_label = val_entries[fname]

    base = get_base(fname)
    pool_inventory.append({
        'filename': fname,
        'base_name': base,
        'source_path': filepath,
        'source_role': source_role,
        'station': get_station(fname),
        'sha256': sha,
        'class_label': class_label,
        **metrics,
    })

    processed += 1
    if processed % 500 == 0:
        print(f"  {processed}/{len(all_images)}...")

print(f"Done: {len(pool_inventory)} images processed")

# Duplicate detection
duplicates = {sha: files for sha, files in sha256_map.items() if len(files) > 1}
print(f"Duplicate groups (SHA256): {len(duplicates)}")
for sha, files in list(duplicates.items())[:5]:
    print(f"  {sha[:12]}... : {len(files)} files: {files[:3]}...")

# ------------------------------------------------------------
# Process loc_test images
# ------------------------------------------------------------
loc_test_files = sorted([f for f in os.listdir(LOC_TEST_DIR) if f.endswith('.jpg')])
print(f"\nProcessing {len(loc_test_files)} loc_test images...")

loc_test_inventory = []
for fname in loc_test_files:
    filepath = os.path.join(LOC_TEST_DIR, fname)
    sha = compute_sha256(filepath)
    metrics = compute_quality_metrics(filepath)
    base = get_base(fname)
    loc_test_inventory.append({
        'filename': fname,
        'base_name': base,
        'source_path': filepath,
        'source_role': 'loc_test_existing',
        'station': get_station(fname),
        'sha256': sha,
        'class_label': '',
        **metrics,
    })

print(f"loc_test: {len(loc_test_inventory)} images")

# ------------------------------------------------------------
# Save results
# ------------------------------------------------------------
# Save full pool inventory
with open(os.path.join(OUT_DIR, "temporary", "pool_inventory.json"), 'w', encoding='utf-8') as f:
    json.dump(pool_inventory, f, ensure_ascii=False, indent=2)

with open(os.path.join(OUT_DIR, "temporary", "loc_test_inventory.json"), 'w', encoding='utf-8') as f:
    json.dump(loc_test_inventory, f, ensure_ascii=False, indent=2)

# Save duplicate map
dup_data = {sha: files for sha, files in duplicates.items()}
with open(os.path.join(OUT_DIR, "temporary", "duplicates.json"), 'w', encoding='utf-8') as f:
    json.dump(dup_data, f, ensure_ascii=False, indent=2)

# Summary
roles = defaultdict(int)
for item in pool_inventory:
    roles[item['source_role']] += 1
print(f"\nPool source roles: {dict(roles)}")

stations = defaultdict(int)
for item in pool_inventory:
    stations[item['station']] += 1
print(f"Stations: {dict(stations)}")

# Quality statistics
brightness_vals = [item['mean_brightness'] for item in pool_inventory if item['mean_brightness'] >= 0]
contrast_vals = [item['contrast'] for item in pool_inventory if item['contrast'] >= 0]
blur_vals = [item['blur_score'] for item in pool_inventory if item['blur_score'] >= 0]
print(f"\nQuality stats (image/ pool):")
print(f"  Brightness: min={min(brightness_vals):.1f}, max={max(brightness_vals):.1f}, mean={np.mean(brightness_vals):.1f}")
print(f"  Contrast: min={min(contrast_vals):.1f}, max={max(contrast_vals):.1f}, mean={np.mean(contrast_vals):.1f}")
print(f"  Blur score: min={min(blur_vals):.1f}, max={max(blur_vals):.1f}, mean={np.mean(blur_vals):.1f}")

# Also compute for loc_test
lt_bright = [item['mean_brightness'] for item in loc_test_inventory if item['mean_brightness'] >= 0]
lt_contrast = [item['contrast'] for item in loc_test_inventory if item['contrast'] >= 0]
lt_blur = [item['blur_score'] for item in loc_test_inventory if item['blur_score'] >= 0]
print(f"\nQuality stats (loc_test):")
print(f"  Brightness: min={min(lt_bright):.1f}, max={max(lt_bright):.1f}, mean={np.mean(lt_bright):.1f}")
print(f"  Contrast: min={min(lt_contrast):.1f}, max={max(lt_contrast):.1f}, mean={np.mean(lt_contrast):.1f}")
print(f"  Blur score: min={min(lt_blur):.1f}, max={max(lt_blur):.1f}, mean={np.mean(lt_blur):.1f}")
