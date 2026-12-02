"""Head-only controls for the fresh LoRA by hard-negative-weighting factorial."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from aurora_qwen.adapters import Instruct, loaded
from aurora_qwen.five_view_experiment import read_frames
from aurora_qwen.text_prompt_experiment import configuration
from aurora_qwen.training import _setup_lora
from fusion_experiment import read_jsonl, write_json
from qwen_b_fresh_lora import PRIMARY, RANK, RATES, final_evaluation, predict, run_epoch, validate
from qwen_candidate_review import candidate_records, request
from strict_date_recheck import batch_features


def feature_bank(cfg, frames, groups, output, batch):
    with loaded(lambda: Instruct(cfg)) as wrapper:
        model, _ = _setup_lora(wrapper.model, RANK, embedding=False)
        initial_head = torch.nn.Linear(model.config.text_config.hidden_size, 1, device=model.device).state_dict()
        state = {name: value.detach().cpu().clone() for name, value in initial_head.items()}
        wrapper.model = model.eval()
        with model.disable_adapter(), torch.inference_mode():
            for part, rows in groups.items():
                cache = output / f"{part}-base-features.npy"
                if cache.is_file():
                    if len(np.load(cache, mmap_mode="r", allow_pickle=False)) != len(rows):
                        raise ValueError("Stored base features differ in size")
                    continue
                blocks = []
                for start in range(0, len(rows), batch):
                    chunk = rows[start:start+batch]
                    blocks.append(batch_features(wrapper, [request(frames, row, None) for row in chunk]))
                    if start == 0 or start % 400 == 0 or start + batch >= len(rows):
                        print(f"Frozen original Qwen {part} {min(start+batch,len(rows))}/{len(rows)}", flush=True)
                np.save(cache, np.concatenate(blocks), allow_pickle=False)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("top1", type=Path)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = read_frames(args.manifest)
    train = read_jsonl(args.top1 / "training-top1.jsonl")
    held = {p: read_jsonl(args.proposals / f"{p}-top5.jsonl") for p in ("val", "test")}
    groups = {"train": train} | {p: list(candidate_records(
        [{**r, "candidates": r["candidates"][:1]} for r in raw])) for p, raw in held.items()}
    for part, rows in groups.items():
        if any(frames[r["frame"]]["split"] != part for r in rows):
            raise ValueError("Feature input does not match the locked date split")
    state = feature_bank(configuration(args.config), frames, groups, args.out, 8)
    vectors = {}
    for part, rows in groups.items():
        x = torch.from_numpy(np.load(args.out / f"{part}-base-features.npy", allow_pickle=False)).cuda()
        vectors.update({row["key"]: tensor for row, tensor in zip(rows, x, strict=True)})
    for weight in (1., 4.):
        folder = args.out / f"head-weight-{int(weight)}"
        folder.mkdir(exist_ok=True)
        options = SimpleNamespace(batch=8, accumulation=2, epochs=5, wrong_box_weight=weight)
        head = torch.nn.Linear(state["weight"].shape[1], 1, device="cuda")
        head.load_state_dict(state)
        optimizer = torch.optim.AdamW([{"params": [], "lr": RATES[0]}, {"params": list(head.parameters()), "lr": RATES[1]}],
                                      weight_decay=.01)

        def scorer(rows):
            return head(torch.stack([vectors[row["key"]] for row in rows])).squeeze(-1)

        reports = {}
        with (folder / "loss.jsonl").open("w", encoding="utf-8") as stream:
            for epoch in range(1, 6):
                dest = folder / f"epoch-{epoch:02d}"
                dest.mkdir(exist_ok=True)
                run_epoch(epoch, scorer, head, head, train, optimizer, options, stream)
                torch.save(head.state_dict(), dest / "head.pt")
                reports[epoch] = validate(dest, predict(scorer, head, head, held["val"], 8, f"Head weight={weight} val epoch={epoch}"))
        best = max(reports, key=lambda e: (reports[e][PRIMARY]["scores"]["hits"]["0.50"],
                                           -reports[e][PRIMARY]["scores"]["false_boxes"], -e))
        write_json(folder / "selected.json", {"epoch": best, "weight": weight, "selected_before_test": True})
        head.load_state_dict(torch.load(folder / f"epoch-{best:02d}/head.pt", weights_only=True))
        test = predict(scorer, head, head, held["test"], 8, f"Head weight={weight} test")
        results = final_evaluation(folder, reports[best], test, held, args.top1)
        write_json(folder / "summary.json", {"selected_epoch": best, "wrong_box_weight": weight, "epochs": reports,
                                             "test_results": results, "lora": False})
    print("Both frozen-base head-only controls completed", flush=True)


if __name__ == "__main__":
    main()
