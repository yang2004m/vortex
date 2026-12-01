import sys
from pathlib import Path
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
import verify as V
from PIL import Image
dims = {}
for split in ("A", "B"):
    for _, r in C.load_images(split).iterrows():
        try:
            with Image.open(r["path"]) as im:
                dims[str(r["image_id"])] = im.size
        except Exception:
            pass
for s in ("AuroraAlign-HVRG", "AuroraAlign-SP"):
    for split in ("A", "B"):
        probs = V.audit(s, split, dims)
        print(s, split, "OK" if not probs else probs)
