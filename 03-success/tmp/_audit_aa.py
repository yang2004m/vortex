import sys
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import common_io as C
from verify import audit
from PIL import Image
dims = {}
for split in ("A","B"):
    for _, r in C.load_images(split).iterrows():
        try:
            with Image.open(r["path"]) as im:
                dims[str(r["image_id"])] = im.size
        except Exception:
            pass
probs = audit("AuroraAlign","A",dims) + audit("AuroraAlign","B",dims)
print("PROBLEMS:", probs if probs else "NONE")
