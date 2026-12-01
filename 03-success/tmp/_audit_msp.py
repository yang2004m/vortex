import sys
from pathlib import Path
sys.path.insert(0, r"D:\success\predict_boxes_all_schemes\code")
import verify
dims = {}
for split in ("A","B"):
    for _, r in verify.C.load_images(split).iterrows():
        try:
            from PIL import Image
            with Image.open(r["path"]) as im:
                dims[str(r["image_id"])] = im.size
        except Exception as e:
            print("no image", r["image_id"], e)
print("dims collected:", len(dims), "| A samples:", list(dims.items())[:2])
for spl in ("A","B"):
    probs = verify.audit("AuroraAlign-MSP", spl, dims)
    print("===", spl, "===")
    print("\n".join("   "+x for x in probs) if probs else "   OK")
