"""Step 2: run Qwen3-VL-4B as the checklist teacher on the calibration pair.

A = c_N20031219G033143 vortex crop, B = c_N20031223G031401 fold crop.
Runs both the v2 holistic prompt (EVIDENCE) and the v3 checklist prompt, so the
difference is measured, not asserted. Greedy decode, max_new_tokens=220.

The 4B does not fit the 6 GB card, so layers are split GPU/CPU by accelerate.
"""
import argparse
import json
import os
import sys
import time

LIBS = r"D:\success\aurora_reasoning_distill_v1\run\pylibs"
sys.path.insert(0, LIBS)
sys.path.insert(0, r"D:\success\aurora_reasoning_distill_v1")

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from validate_contract import check, derived_winner
from teacher_prompt_v3 import prompt_for

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\success"
MODEL = os.path.join(ROOT, "Qwen3-VL-4B")
IMG1 = os.path.join(ROOT, "data", "杨卓强审核", "image", "train", "002", "c_N20031219G033143.jpg")
IMG2 = os.path.join(ROOT, "data", "杨卓强审核", "image", "train", "002", "c_N20031223G031401.jpg")

BOX_A = (158, 203, 302, 302)   # vortex
BOX_B = (88, 238, 200, 302)    # fold


def crop(path, box, size=448):
    im = Image.open(path).convert("RGB").crop(box)
    s = size / max(im.size)
    return im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)


def run_one(model, processor, system_prompt, imA, imB, max_new_tokens=220):
    conv = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Image A (first crop):"},
            {"type": "image", "image": imA},
            {"type": "text", "text": "Image B (second crop):"},
            {"type": "image", "image": imB},
            {"type": "text", "text": "Compare A and B. Return the JSON object only."},
        ]},
    ]
    text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[imA, imB], return_tensors="pt", padding=True)
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dt = time.perf_counter() - t0
    gen = out[0][inputs["input_ids"].shape[1]:]
    raw = processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
    return raw, round(dt, 2), int(gen.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="checklist,evidence")
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--box-a", default="")
    ap.add_argument("--box-b", default="")
    ap.add_argument("--out", default="teacher_result.json")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    global BOX_A, BOX_B
    if args.box_a:
        BOX_A = tuple(int(v) for v in args.box_a.split(","))
    if args.box_b:
        BOX_B = tuple(int(v) for v in args.box_b.split(","))

    imA, imB = crop(IMG1, BOX_A), crop(IMG2, BOX_B)
    imA.save(os.path.join(HERE, "pair_A_vortex.png"))
    imB.save(os.path.join(HERE, "pair_B_fold.png"))

    load_log = {}
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map="auto",
            max_memory={0: "4GiB", "cpu": "20GiB"},
            low_cpu_mem_usage=True, local_files_only=True,
            attn_implementation="sdpa",
        )
        load_log["placement"] = "device_map_auto"
    except Exception as e:
        load_log["auto_error"] = repr(e)[:400]
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map="cpu",
            low_cpu_mem_usage=True, local_files_only=True,
            attn_implementation="sdpa",
        )
        load_log["placement"] = "cpu"
    model.eval()
    load_log["load_seconds"] = round(time.perf_counter() - t0, 1)
    load_log["param_gb"] = round(sum(p.numel() for p in model.parameters()) * 2 / 1e9, 2)

    results = []
    for mode in args.modes.split(","):
        prompt = prompt_for(mode)
        raw, dt, ntok = run_one(model, processor, prompt, imA, imB, args.max_new_tokens)
        rec = {"mode": mode, "raw": raw, "seconds": dt, "new_tokens": ntok}
        # try to parse the JSON inside the output
        obj = None
        s = raw.find("{")
        if s >= 0:
            try:
                obj = json.loads(raw[s:raw.rfind("}") + 1])
            except Exception as e:
                rec["parse_error"] = repr(e)[:200]
        if isinstance(obj, dict):
            errs = check(dict(obj), require_pred=mode.startswith("checklist"))
            rec["obj"] = obj
            rec["contract_errors"] = errs
            if "pred" in obj and isinstance(obj["pred"], dict) and set(obj["pred"]) == {"A", "B"}:
                rec["derived_winner"] = derived_winner(obj["pred"]["A"], obj["pred"]["B"],
                                                       obj.get("visibility", "clear"))
        results.append(rec)
        print(f"[{mode}] {dt}s, {ntok} tok, contract={rec.get('contract_errors')}")

    out = {"model": "Qwen3-VL-4B", "load": load_log, "pair": {
        "A": {"image": "c_N20031219G033143", "box": BOX_A},
        "B": {"image": "c_N20031223G031401", "box": BOX_B}},
        "max_new_tokens": args.max_new_tokens, "results": results}
    with open(os.path.join(HERE, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote " + args.out)


if __name__ == "__main__":
    main()

