"""扩库验收。流程：同一批查询 → 固定检索预算对照 → 记录命中和排除依据。"""

from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from aurora_qwen.adapters import Embedder, index_identity, loaded
from aurora_qwen.config import load_config
from aurora_qwen.geometry import wider
from aurora_qwen.knowledge import Exclusions, Gallery, gallery_key, read_cards, role_gallery, weighted_views
from aurora_qwen.storage import json_dump, jsonl_read, open_rgb


def main():
    settings = {name: load_config(ROOT / "aurora_qwen" / filename) for name, filename in (
        ("original", "smoke_local.toml"), ("expanded", "expanded_kb_local.toml"))}
    rows = list(jsonl_read(ROOT / "aurora_qwen/data/development_split.jsonl"))
    stamps = ("20060219G032140", "20070201G054630", "20051218G064200", "20060217G052740")
    queries = [next(row for row in rows if stamp in row["frame_id"]) for stamp in stamps]
    query_inputs = []
    for row in queries:
        image = open_rgb(Path(row["image"]))
        box = tuple(row["regions"][0]["box"])
        query_inputs.extend([{"image": image.crop(box)}, {"image": image.crop(wider(box, image.size, 0.65))}])
    output = {}
    allowed_training_dates = frozenset(row["date"] for row in rows if row["split"] == "train")
    with loaded(lambda: Embedder(settings["expanded"])) as encoder:
        base, adapted = encoder.encode(query_inputs)
        base = weighted_views(base[::2], base[1::2])
        adapted = weighted_views(adapted[::2], adapted[1::2])
        for name, cfg in settings.items():
            cards = read_cards(cfg.paths["image_cards"], cfg.paths["text_cards"])
            eligible = role_gallery(cards)
            key = gallery_key(eligible, index_identity(cfg, None, None))
            path = cfg.paths["index"]
            index_path = path.with_name(f"{path.stem}-{key[:16]}.npz")
            gallery = Gallery.load_or_build(index_path, eligible, encoder, key)
            stats = {"roles": dict(Counter(card.role for card in cards.values())),
                     "indexed": len(eligible), "index_file": str(index_path), "queries": []}
            for row, b, a in zip(queries, base, adapted):
                rule = Exclusions(row["date"], row["event_id"], row["sha256"],
                                  allowed_dates=allowed_training_dates)
                picked, trace = gallery.retrieve(b, a, cfg.retrieval, rule, {})
                assert all(rule.reason(card, {}) is None for card in picked)
                stats["queries"].append({"frame_id": row["frame_id"], "date": row["date"],
                                         "source_split": row["split"], **trace})
            output[name] = stats
            print(f"{name}: {len(eligible)} entries, {len(queries)} retrieval checks", flush=True)
    json_dump(HERE / "retrieval_check.json", {
        "scope": "fixed-budget development retrieval audit; no scoring of physical shape",
        "training_date_allowlist_used": True, **output,
    })


if __name__ == "__main__":
    main()
