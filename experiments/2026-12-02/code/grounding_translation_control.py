"""Evaluate faithful English translations of held-out own-image captions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re

import torch

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.joint_experiment import cleanup
from aurora_qwen.text_prompt_experiment import configuration

from fusion_experiment import read_jsonl, write_json, write_jsonl
from grounding_prompt_controls import LOCATE_EN, annotation_text, compare, grounded_sentence, infer, summarize


TRANSLATION_REQUEST = (
    "Translate the following annotated aurora image description into faithful English. "
    "Preserve every visible spatial relation, contour, and uncertainty. Translate its left, right, top, and bottom "
    "references as written. Do not add explanations, interpretations, or a localization instruction. "
    "Return only the translated description.\n\n"
)
RETRY_REQUEST = (
    "把下面的极光形态标注完整翻译为纯英文。保留局部方位、形状和不确定性，不要保留任何中文字。"
    "只输出翻译后的英文。\n\n"
)


def translate_batch(wrapper, texts, token_budget, instruction=TRANSLATION_REQUEST, repetition_penalty=1.0):
    tokenizer = wrapper.processor.tokenizer
    prompts = [wrapper.processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": instruction + text}]}],
        tokenize=False, add_generation_prompt=True) for text in texts]
    batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(wrapper.model.device)
    with torch.inference_mode():
        output = wrapper.model.generate(**batch, max_new_tokens=token_budget, do_sample=False,
                                        top_p=None, top_k=None, temperature=None,
                                        repetition_penalty=repetition_penalty, pad_token_id=tokenizer.pad_token_id)
    suffix = output[:, batch["input_ids"].shape[1]:]
    eos = wrapper.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    results = []
    for tokens, decoded in zip(suffix, tokenizer.batch_decode(suffix, skip_special_tokens=True), strict=True):
        value = re.sub(r"^\s*(?:English translation|Translation)\s*:\s*", "", decoded, flags=re.I)
        value = " ".join(value.strip().strip('"“”').split())
        if eos and not eos.intersection(tokens.tolist()) or not re.search(r"[a-zA-Z]{3,}", value) or re.search(r"[\u3400-\u9fff]", value):
            results.append(None)
        else:
            results.append(value)
    return results


def translations(cfg, sources, output, batch_size):
    dest = output / "translations.jsonl"
    if dest.is_file():
        saved = read_jsonl(dest)
        if [(row["id"], row["caption_zh"]) for row in saved] != sources:
            raise ValueError("Cached translation input differs from the requested captions")
        return saved
    progress = output / "translations-progress.jsonl"
    finished = {row["id"]: row for row in read_jsonl(progress)} if progress.is_file() else {}
    keys = dict(sources)
    if any(keys.get(key) != row["caption_zh"] for key, row in finished.items()):
        raise ValueError("Partial translation cache does not match the input")
    pending = [(key, caption) for key, caption in sources if key not in finished]
    failed = []
    with loaded(lambda: Instruct(cfg)) as wrapper:
        wrapper.processor.tokenizer.padding_side = "left"
        for start in range(0, len(pending), batch_size):
            block = pending[start:start + batch_size]
            replies = translate_batch(wrapper, [text for _, text in block], 192, repetition_penalty=1.06)
            for (key, caption), english in zip(block, replies, strict=True):
                if english is None:
                    english, = translate_batch(wrapper, [caption], 256, RETRY_REQUEST, repetition_penalty=1.10)
                if english is None:
                    failed.append({"id": key, "caption_zh": caption})
                    print(f"Translation needs review: {key}", flush=True)
                    continue
                result = {"id": key, "caption_zh": caption, "caption_en": english}
                finished[key] = result
                with progress.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if start == 0 or start % (batch_size * 5) == 0 or start + batch_size >= len(pending):
                print(f"Translations {len(finished)}/{len(sources)}", flush=True)
    if failed:
        write_jsonl(output / "translations-needing-review.jsonl", failed)
        raise ValueError(f"{len(failed)} English translations need review")
    findings = [finished[key] for key, _ in sources]
    write_jsonl(dest, findings)
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("dino", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    rows = [row for row in read_jsonl(args.prior / "original_fixed.jsonl") if row["label"]]
    if [row["id"] for row in rows] != [key for key, f in frames.items() if f["split"] == "test" and f["label"]]:
        raise ValueError("This comparison requires precisely the previous held-out positives")
    captions = {raw["frame_id"]: annotation_text(raw) for raw in read_jsonl(args.manifest)
                if raw["frame_id"] in frames and frames[raw["frame_id"]]["split"] == "test" and frames[raw["frame_id"]]["label"]}
    source = [(row["id"], captions[row["id"]]) for row in rows]
    if any(not caption for _, caption in source):
        raise ValueError("A held-out positive lacks a caption")
    cfg = configuration(args.config)
    translated = translations(cfg, source, args.out, args.batch)
    cleanup()
    cfg = replace(cfg, paths={**cfg.paths, "dino": args.dino})
    prompts = {"own_en_caption": [grounded_sentence(row["caption_en"]) for row in translated],
               "own_en_plus_localize_en": [grounded_sentence(LOCATE_EN + " " + row["caption_en"]) for row in translated]}
    predictions, tokens = infer(cfg, rows, frames, prompts)
    previous = {name: read_jsonl(args.prior / f"{name}.jsonl") for name in
                ("original_fixed", "strong_fixed", "own_cn_caption", "own_cn_plus_localize_en")}
    for name, mode in previous.items():
        previous[name] = [row for row in mode if row["label"]]
    metrics = {name: summarize(items) for name, items in (previous | predictions).items()}
    for values in metrics.values():
        values.pop("prompt_counts")
        values.pop("negative_boxes_with_shared_gate")
    contrast = {"translation_only_vs_chinese_only": compare(previous["own_cn_caption"], predictions["own_en_caption"]),
                "english_instruction_given_translation": compare(predictions["own_en_caption"], predictions["own_en_plus_localize_en"]),
                "translated_plus_instruction_vs_chinese_plus_instruction": compare(
                    previous["own_cn_plus_localize_en"], predictions["own_en_plus_localize_en"]),
                "translated_plus_instruction_vs_original_fixed": compare(
                    previous["original_fixed"], predictions["own_en_plus_localize_en"])}
    for name, items in predictions.items():
        write_jsonl(args.out / f"{name}.jsonl", items)
    summary = {"translation_model": str(cfg.paths["instruct"]), "translation_adapter": None, "instruction_en": LOCATE_EN,
               "uses_heldout_annotations": True, "test_observation_dates": len({row["date"] for row in rows}),
               "modes": metrics, "tokenization": tokens, "contrast": contrast}
    write_json(args.out / "translation_comparison.json", summary)
    print({name: values["hits_iou50"] for name, values in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
