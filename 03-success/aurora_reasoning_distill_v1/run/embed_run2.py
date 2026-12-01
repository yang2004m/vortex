"""Embedding run using the OFFICIAL Qwen3-VL-Embedding wrapper (vendored copy).

Why not the hand-rolled path: the official wrapper also builds the system
instruction, applies min_pixels / max_pixels, and calls process_vision_info.
Skipping those (my first attempt) produced near-collinear vectors where one
generic caption won for every crop -- i.e. the image tower barely mattered.
"""
import importlib.util
import json
import os
import sys

LIBS = r"D:\success\aurora_reasoning_distill_v1\run\pylibs"
sys.path.insert(0, LIBS)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\success"
MODEL = os.path.join(ROOT, "Qwen3-VL-Embedding-2B")
OFFICIAL = os.path.join(MODEL, "scripts", "qwen3_vl_embedding.py")
IMG1 = os.path.join(ROOT, "data", "杨卓强审核", "image", "train", "002", "c_N20031219G033143.jpg")
IMG2 = os.path.join(ROOT, "data", "杨卓强审核", "image", "train", "002", "c_N20031223G031401.jpg")


def load_official():
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding_official", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen3_vl_embedding_official"] = mod
    spec.loader.exec_module(mod)
    return mod


CROPS = {
    "1219_vortex": (IMG1, (158, 203, 302, 302)),
    "1219_arcs": (IMG1, (40, 205, 155, 265)),
    "1219_blob": (IMG1, (60, 290, 150, 350)),
    "1223_fold": (IMG2, (88, 238, 200, 302)),
}

TEXTS = [
    ("OP001", "亮带绕同一个局部中心卷过一百八十度以上，形成闭合或近闭合的回弯。"),
    ("OP002", "亮带内部夹着一条暗线，两侧均为亮辐射且两端闭合，说明极光幕对折成两层叠置。"),
    ("OP003", "卷曲内部是被亮臂半包围的辐射亏缺暗核。"),
    ("OP004", "折点或亮结上方出现向高纬散开的扇形细条纹束。"),
    ("OP005", "亮带只折了一个角或横向错位成台阶，没有绕中心卷曲，内侧暗湾与外部暗天空连通。"),
    ("OP001e", "The bright band winds more than 180 degrees around one local center, forming a closed or nearly closed return."),
    ("OP002e", "A dark lane runs inside the bright band with bright emission on both sides and closed ends, showing the curtain is folded into two layers."),
    ("OP003e", "The curl encloses a dark emission-depleted core half-surrounded by the bright arm."),
    ("OP004e", "A fan of fine striations rises above the fold or bright knot."),
    ("OP005e", "The bright band only kinks or steps sideways without winding, and the dark bay opens to the sky."),
    ("GEN_spiral", "A spiral auroral structure."),
    ("GEN_arc", "A parallel auroral arc."),
    ("GEN_bright", "A bright patch of aurora."),
]

INSTR = "Represent the user's input."


def main():
    official = load_official()
    emb = official.Qwen3VLEmbedder(
        model_name_or_path=MODEL,
        max_length=8192,
        min_pixels=4096,
        max_pixels=1843200,
        default_instruction=INSTR,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )

    names, ivec = [], []
    for name, (path, box) in CROPS.items():
        im = Image.open(path).convert("RGB").crop(box)
        scale = 448.0 / max(im.size)
        im = im.resize((max(16, int(im.width * scale)), max(16, int(im.height * scale))), Image.LANCZOS)
        v = emb.process([{"image": im, "instruction": INSTR}], normalize=True)
        names.append(name)
        ivec.append(v.float())
        im.save(os.path.join(HERE, f"crop_{name}.png"))
    I = F.normalize(torch.cat(ivec, 0), dim=-1)

    tnames, tvec = [], []
    for tid, t in TEXTS:
        v = emb.process([{"text": t, "instruction": INSTR}], normalize=True)
        tnames.append(tid)
        tvec.append(v.float())
    T = F.normalize(torch.cat(tvec, 0), dim=-1)

    sim = (I @ T.T).cpu().numpy()
    out = {
        "model": "Qwen3-VL-Embedding-2B",
        "device": str(emb.model.device),
        "dtype": str(next(emb.model.parameters()).dtype),
        "instruction": INSTR,
        "images": names,
        "texts": tnames,
        "sim": [[round(float(x), 4) for x in row] for row in sim],
        "image_image_sim": [[round(float(x), 4) for x in row] for row in (I @ I.T).cpu().numpy()],
    }

    ranks = {}
    for i, n in enumerate(names):
        order = np.argsort(-sim[i])
        ranks[n] = [(tnames[j], round(float(sim[i, j]), 4)) for j in order]
    out["ranking_per_image"] = ranks
    out["margin_vortex_minus_fold"] = {t: round(float(sim[0, j] - sim[3, j]), 4)
                                       for j, t in enumerate(tnames)}
    out["margin_vortex_minus_arcs"] = {t: round(float(sim[0, j] - sim[1, j]), 4)
                                       for j, t in enumerate(tnames)}

    with open(os.path.join(HERE, "emb_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(os.path.join(HERE, "emb_matrix.csv"), "w", encoding="utf-8") as f:
        f.write("image," + ",".join(tnames) + "\n")
        for i, n in enumerate(names):
            f.write(n + "," + ",".join(f"{v:.4f}" for v in sim[i]) + "\n")

    print(json.dumps({
        "top1": {k: v[0] for k, v in ranks.items()},
        "margin_OP002": out["margin_vortex_minus_fold"]["OP002"],
        "margin_OP005": out["margin_vortex_minus_fold"]["OP005"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
