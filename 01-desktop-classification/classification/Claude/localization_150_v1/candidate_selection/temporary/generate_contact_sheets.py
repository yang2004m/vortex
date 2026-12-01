"""
Generate contact sheet images for human review.
Each page: 4x4 grid of 16 thumbnails with metadata labels.
Read-only: opens source images, writes contact sheets to Claude/ output directory.
"""
import os, csv, json
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = r"D:\Study\classification"
OUT_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection", "contact_sheets")
MANIFEST_DIR = os.path.join(BASE_DIR, "Claude", "localization_150_v1", "candidate_selection", "manifests")

# Contact sheet layout
THUMB_SIZE = (220, 220)  # thumbnail size
LABEL_HEIGHT = 60  # pixels for label below each thumbnail
COLS = 4
ROWS = 4
IMAGES_PER_PAGE = COLS * ROWS
BORDER = 4
PAGE_MARGIN = 20

# Colors
BG_COLOR = (30, 30, 30)
TEXT_COLOR = (220, 220, 220)
HEADER_COLOR = (255, 200, 50)

# Try to get a font
try:
    FONT = ImageFont.truetype("arial.ttf", 11)
    FONT_SM = ImageFont.truetype("arial.ttf", 9)
    FONT_TITLE = ImageFont.truetype("arial.ttf", 14)
except:
    FONT = ImageFont.load_default()
    FONT_SM = ImageFont.load_default()
    FONT_TITLE = ImageFont.load_default()

def get_label_lines(candidate):
    """Generate label text lines for a candidate."""
    lines = []
    lines.append(f"{candidate.get('candidate_id','')} | {candidate.get('filename','')}")
    lines.append(f"role={candidate.get('source_role','')} | {candidate.get('date','')} | stn={candidate.get('station','')}")
    vcat = candidate.get('visual_category','') or 'TBD'
    lines.append(f"visual={vcat} | evt={candidate.get('event_group','')}")
    return lines

def create_contact_sheet(candidates, title, output_dir, prefix):
    """Create contact sheet pages from candidate list."""
    os.makedirs(output_dir, exist_ok=True)

    pages = []
    current_page = []
    for c in candidates:
        current_page.append(c)
        if len(current_page) >= IMAGES_PER_PAGE:
            pages.append(current_page)
            current_page = []
    if current_page:
        pages.append(current_page)

    print(f"  {title}: {len(pages)} pages, {len(candidates)} images")

    for page_idx, page_candidates in enumerate(pages):
        # Calculate page dimensions
        cell_w = THUMB_SIZE[0] + BORDER * 2
        cell_h = THUMB_SIZE[1] + LABEL_HEIGHT + BORDER * 2
        page_w = cell_w * COLS + PAGE_MARGIN * 2
        page_h = cell_h * ROWS + PAGE_MARGIN * 2 + 40  # extra 40 for title

        # Create page image
        page_img = Image.new('RGB', (page_w, page_h), BG_COLOR)
        draw = ImageDraw.Draw(page_img)

        # Draw title
        page_title = f"{title} - Page {page_idx+1}/{len(pages)}"
        draw.text((PAGE_MARGIN, 10), page_title, fill=HEADER_COLOR, font=FONT_TITLE)

        # Place thumbnails
        for i, candidate in enumerate(page_candidates):
            row = i // COLS
            col = i % COLS

            x = PAGE_MARGIN + col * cell_w + BORDER
            y = 40 + row * cell_h + BORDER

            # Load and resize thumbnail
            src_path = candidate.get('source_path', '')
            try:
                if os.path.exists(src_path):
                    img = Image.open(src_path).convert('L')  # Grayscale for consistency
                    img.thumbnail(THUMB_SIZE, Image.LANCZOS)
                    # Center in thumbnail area
                    tx = x + (THUMB_SIZE[0] - img.width) // 2
                    ty = y + (THUMB_SIZE[1] - img.height) // 2
                    page_img.paste(img, (tx, ty))
                else:
                    # Draw placeholder
                    draw.rectangle([x, y, x+THUMB_SIZE[0], y+THUMB_SIZE[1]], outline=(100,100,100))
                    draw.text((x+10, y+THUMB_SIZE[1]//2-6), "MISSING", fill=(200,50,50), font=FONT)
            except Exception as e:
                draw.rectangle([x, y, x+THUMB_SIZE[0], y+THUMB_SIZE[1]], outline=(100,100,100))
                draw.text((x+5, y+5), f"ERR: {str(e)[:30]}", fill=(200,50,50), font=FONT_SM)

            # Draw border around thumbnail
            draw.rectangle([x-1, y-1, x+THUMB_SIZE[0]+1, y+THUMB_SIZE[1]+1], outline=(80,80,80))

            # Draw label text below thumbnail
            label_y = y + THUMB_SIZE[1] + 4
            lines = get_label_lines(candidate)
            for li, line in enumerate(lines):
                draw.text((x, label_y + li * 14), line, fill=TEXT_COLOR, font=FONT_SM)

        # Save page
        page_filename = f"{prefix}_page{page_idx+1:03d}.jpg"
        page_path = os.path.join(output_dir, page_filename)
        page_img.save(page_path, 'JPEG', quality=85)
        print(f"    Saved {page_path}")

    return len(pages)

# ------------------------------------------------------------
# Load manifests
# ------------------------------------------------------------
def load_csv(filename):
    filepath = os.path.join(MANIFEST_DIR, filename)
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

existing_39 = load_csv('existing_39_manifest.csv')
clear_pool = load_csv('clear_candidate_pool.csv')
balanced_pool = load_csv('balanced_candidate_pool.csv')
excluded = load_csv('excluded_quality.csv')

print(f"Loaded: existing_39={len(existing_39)}, clear={len(clear_pool)}, balanced={len(balanced_pool)}, excluded={len(excluded)}")

# ------------------------------------------------------------
# Generate contact sheets
# ------------------------------------------------------------
total_pages = 0

total_pages += create_contact_sheet(
    existing_39,
    "Existing 39 Localization Test Images",
    os.path.join(OUT_DIR, "existing_39"),
    "existing39"
)

total_pages += create_contact_sheet(
    clear_pool,
    "Pool A - Clear Candidates",
    os.path.join(OUT_DIR, "clear_candidates"),
    "clear"
)

total_pages += create_contact_sheet(
    balanced_pool,
    "Pool B - Balanced Candidates",
    os.path.join(OUT_DIR, "balanced_candidates"),
    "balanced"
)

total_pages += create_contact_sheet(
    excluded,
    "Excluded - Poor Quality Images",
    os.path.join(OUT_DIR, "excluded_quality"),
    "excluded"
)

print(f"\nTotal contact sheet pages: {total_pages}")
print(f"  existing_39: {len(existing_39)} images")
print(f"  clear_candidates: {len(clear_pool)} images")
print(f"  balanced_candidates: {len(balanced_pool)} images")
print(f"  excluded_quality: {len(excluded)} images")
