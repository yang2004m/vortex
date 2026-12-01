"""Select small smoke-test inputs from the newly exported full training data."""

from collections import Counter
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    prepared = ROOT / "prepared"
    destination = ROOT / "fixtures"
    destination.mkdir(exist_ok=False)
    embed_train = read_rows(prepared / "train_embedding.jsonl")[:4]
    embed_val = read_rows(prepared / "val_embedding.jsonl")[:2]
    assert Counter(row["kind"] for row in embed_train) == {"image_image": 2, "image_text": 2}
    assert Counter(row["kind"] for row in embed_val) == {"image_image": 1, "image_text": 1}
    dump_rows(destination / "train_embedding.jsonl", embed_train)
    dump_rows(destination / "val_embedding.jsonl", embed_val)

    instruct = read_rows(prepared / "train_instruct.jsonl")
    locate = next(row for row in instruct if row["task"] == "localize" and row["answer"]["boxes"])
    review = next(row for row in instruct if row["task"] == "verify" and row["answer"]["verdict"] == "supports_vortex")
    dump_rows(destination / "train_instruct.jsonl", [locate, review])

    splits = read_rows(ROOT / "split.jsonl")
    training_dates = {}
    for row in splits:
        if row["split"] == "train":
            training_dates.setdefault(row["date"], row)
    tests = [row for row in splits if row["split"] == "test" and row["complete"]]
    positive = next(row for row in tests if row["frame_id"] == "c_N20031222G050131_e70223aea035")
    assert any(region["status"] == "supports_vortex" for region in positive["regions"])
    negative = next(row for row in tests if not row["source_user_is_vortex"] and row["date"] != positive["date"])
    dump_rows(destination / "batch_split.jsonl", [*training_dates.values(), positive, negative])

    summary = {
        "embedding_train": dict(Counter(row["kind"] for row in embed_train)),
        "embedding_val": dict(Counter(row["kind"] for row in embed_val)),
        "instruct": [locate["task"], review["task"]],
        "preserved_training_dates": len(training_dates),
        "batch": [{k: row[k] for k in ("frame_id", "date", "image", "source_user_is_vortex")}
                  for row in (positive, negative)],
    }
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
