from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, seed_all, sha, utc, write


def macro_metrics(target: np.ndarray, prediction: np.ndarray, classes: int):
    confusion = np.zeros((classes, classes), dtype=np.int64)
    for truth, predicted in zip(target, prediction):
        confusion[int(truth), int(predicted)] += 1
    recalls = []
    f1s = []
    per_class = []
    for index in range(classes):
        tp = confusion[index, index]
        fp = confusion[:, index].sum() - tp
        fn = confusion[index, :].sum() - tp
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        recalls.append(recall)
        f1s.append(f1)
        per_class.append(
            dict(
                class_index=index,
                precision=float(precision),
                recall=float(recall),
                f1=float(f1),
                support=int(confusion[index].sum()),
            )
        )
    return dict(
        accuracy=float(np.mean(target == prediction)),
        macro_f1=float(np.mean(f1s)),
        balanced_accuracy=float(np.mean(recalls)),
        confusion=confusion.tolist(),
        per_class=per_class,
    )


def make_model(name: str, prototypes: np.ndarray, classes: int, seed: int):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class VisualLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = nn.Parameter(torch.zeros(2560), requires_grad=False)
            self.std = nn.Parameter(torch.ones(2560), requires_grad=False)
            self.network = nn.Sequential(
                nn.LayerNorm(2560), nn.Linear(2560, classes)
            )

        def forward(self, features):
            return self.network((features - self.mean) / self.std)

    class VisualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = nn.Parameter(torch.zeros(2560), requires_grad=False)
            self.std = nn.Parameter(torch.ones(2560), requires_grad=False)
            self.network = nn.Sequential(
                nn.LayerNorm(2560),
                nn.Linear(2560, 512),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(512, classes),
            )

        def forward(self, features):
            return self.network((features - self.mean) / self.std)

    class TextAligned(nn.Module):
        def __init__(self):
            super().__init__()
            self.mean = nn.Parameter(torch.zeros(2560), requires_grad=False)
            self.std = nn.Parameter(torch.ones(2560), requires_grad=False)
            self.visual_projection = nn.Sequential(
                nn.LayerNorm(2560),
                nn.Linear(2560, 256, bias=False),
                nn.GELU(),
                nn.Linear(256, 128, bias=False),
            )
            self.text_projection = nn.Sequential(
                nn.LayerNorm(1024),
                nn.Linear(1024, 256, bias=False),
                nn.GELU(),
                nn.Linear(256, 128, bias=False),
            )
            self.register_buffer(
                "text_prototypes", torch.as_tensor(prototypes, dtype=torch.float32)
            )
            self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

        def forward(self, features):
            visual = (features - self.mean) / self.std
            visual = F.normalize(self.visual_projection(visual).float(), dim=-1)
            text = F.normalize(
                self.text_projection(self.text_prototypes).float(), dim=-1
            )
            return visual @ text.T * self.logit_scale.exp()

    seed_all(seed)
    if name == "visual_linear":
        return VisualLinear()
    if name == "visual_mlp":
        return VisualMLP()
    if name in {"text_correct", "text_random"}:
        return TextAligned()
    raise ValueError(name)


def evaluate(model, features, target, classes: int, device: str):
    import torch

    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(features), 256):
            batch = torch.as_tensor(
                features[start : start + 256], device=device, dtype=torch.float32
            )
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
            ):
                output = model(batch)
            logits.append(output.float().cpu())
    logits = torch.cat(logits)
    prediction = logits.argmax(1).numpy()
    metrics = macro_metrics(target, prediction, classes)
    metrics["loss"] = float(
        torch.nn.functional.cross_entropy(
            logits, torch.as_tensor(target, dtype=torch.long)
        )
    )
    metrics["predictions"] = prediction.tolist()
    return metrics


def train_one(
    name: str,
    seed: int,
    features: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    prototypes: np.ndarray,
    epochs: int,
    patience: int,
    device: str,
):
    import torch
    from torch.nn import functional as F

    seed_all(seed)
    train_index = np.flatnonzero(splits == "train")
    val_index = np.flatnonzero(splits == "validation")
    test_index = np.flatnonzero(splits == "test")
    assert len(train_index) == 768 and len(val_index) == len(test_index) == 192
    train_features = features[train_index]

    if name == "text_random":
        generator = np.random.default_rng(seed + 73011)
        prototypes = generator.normal(size=prototypes.shape).astype(np.float32)
        prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    model = make_model(name, prototypes, 12, seed).to(device)
    model.mean.copy_(
        torch.as_tensor(train_features.mean(0), device=device, dtype=torch.float32)
    )
    model.std.copy_(
        torch.as_tensor(
            np.maximum(train_features.std(0), 1e-5), device=device, dtype=torch.float32
        )
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-3,
        weight_decay=1e-4,
    )
    best = None
    best_epoch = -1
    stale = 0
    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(train_features, dtype=torch.float32),
        torch.as_tensor(labels[train_index], dtype=torch.long),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            if name in {"visual_linear", "visual_mlp"}:
                batch_features = batch_features + torch.randn_like(batch_features) * 0.006
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
            ):
                logits = model(batch_features)
                loss = F.cross_entropy(logits.float(), batch_labels, label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_features)
        train_loss = total_loss / len(dataset)
        validation = evaluate(model, features[val_index], labels[val_index], 12, device)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=validation["loss"],
                val_accuracy=validation["accuracy"],
                val_macro_f1=validation["macro_f1"],
            )
        )
        score = validation["macro_f1"] - 0.1 * validation["loss"]
        if best is None or score > best["score"]:
            best = dict(
                score=score,
                epoch=epoch,
                state={
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                validation={
                    key: value
                    for key, value in validation.items()
                    if key not in {"confusion", "per_class", "predictions"}
                },
            )
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch % 20 == 0 or epoch == 1:
            print(
                f"{name} seed={seed} epoch={epoch} train={train_loss:.4f} "
                f"val_f1={validation['macro_f1']:.4f}",
                flush=True,
            )
        if stale >= patience:
            break
    model.load_state_dict(best["state"])
    test = evaluate(model, features[test_index], labels[test_index], 12, device)
    return dict(
        config=name,
        seed=seed,
        selected_epoch=best_epoch,
        best_val=best["validation"],
        test=test,
        history=history,
        parameters=sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )


def build_report(output: Path, results: list[dict], categories: list[dict]) -> None:
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "config",
                "seed",
                "selected_epoch",
                "parameters",
                "test_accuracy",
                "test_macro_f1",
                "test_balanced_accuracy",
                "test_loss",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                dict(
                    config=result["config"],
                    seed=result["seed"],
                    selected_epoch=result["selected_epoch"],
                    parameters=result["parameters"],
                    test_accuracy=result["test"]["accuracy"],
                    test_macro_f1=result["test"]["macro_f1"],
                    test_balanced_accuracy=result["test"]["balanced_accuracy"],
                    test_loss=result["test"]["loss"],
                )
            )
    summaries = []
    for config in sorted({result["config"] for result in results}):
        group = [result for result in results if result["config"] == config]
        row = dict(config=config, seeds=len(group))
        for metric in ["accuracy", "macro_f1", "balanced_accuracy", "loss"]:
            values = np.asarray([result["test"][metric] for result in group])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
        summaries.append(row)
    write(output / "seed_summary.json", summaries)
    html_rows = []
    for row in summaries:
        html_rows.append(
            "<tr>"
            f"<td>{row['config']}</td><td>{row['seeds']}</td>"
            f"<td>{row['accuracy_mean']:.4f}</td><td>{row['macro_f1_mean']:.4f}</td>"
            f"<td>{row['balanced_accuracy_mean']:.4f}</td><td>{row['loss_mean']:.4f}</td>"
            "</tr>"
        )
    names = {index: category["name_zh"] for index, category in enumerate(categories)}
    per_class_rows = []
    for result in results:
        for item in result["test"]["per_class"]:
            per_class_rows.append(
                f"<tr><td>{result['config']}</td><td>{result['seed']}</td>"
                f"<td>{names[item['class_index']]}</td>"
                f"<td>{item['precision']:.3f}</td><td>{item['recall']:.3f}</td>"
                f"<td>{item['f1']:.3f}</td></tr>"
            )
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>12类区域—文本训练结果</title>
<style>body{{font:16px/1.65 system-ui;margin:28px;background:#f3f6f8;color:#20384a}}
table{{border-collapse:collapse;background:white;margin:16px 0}}th,td{{border:1px solid #d5dfe5;padding:7px 10px}}
th{{background:#e8eff3}}.note{{background:#fff2d8;padding:14px}}</style>
<h1>12类区域—文本训练结果</h1>
<p class="note">模型选择只使用validation；test在模型冻结后评估一次。随机文本组和视觉基线用于判断正确文本是否带来额外信息。本阶段为区域形状对齐门控，不是真实图像定位F1。</p>
<h2>三种子测试汇总</h2><table><tr><th>配置</th><th>种子数</th><th>Accuracy</th><th>Macro-F1</th><th>Balanced Accuracy</th><th>Loss</th></tr>{''.join(html_rows)}</table>
<h2>逐类测试结果</h2><table><tr><th>配置</th><th>Seed</th><th>类别</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{''.join(per_class_rows)}</table>
<p><a href="metrics.csv">metrics.csv</a> · <a href="seed_summary.json">seed_summary.json</a> · <a href="results.json">完整结果</a></p></html>"""
    (output / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "prepared"))
    parser.add_argument("--output", default=str(ROOT / "runs" / "region12_screen"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[26, 27, 28])
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    import torch

    prepared = Path(args.prepared).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt_path = prepared / "receipt.json"
    receipt = read(receipt_path)
    assert receipt["status"] == "PASS"
    index = read(prepared / "index.json")
    features = np.load(prepared / "region_features_1152x2560.npy", allow_pickle=False)
    labels = np.load(prepared / "labels.npy", allow_pickle=False)
    splits = np.load(prepared / "splits.npy", allow_pickle=False).astype(str)
    prototypes = np.load(
        prepared / "text_prototypes_12x1024.npy", allow_pickle=False
    )
    assert features.shape == (1152, 2560)
    assert labels.shape == splits.shape == (1152,)
    assert prototypes.shape == (12, 1024)
    device = torch.device(args.device)
    assert torch.cuda.is_available()

    configs = ["visual_linear", "visual_mlp", "text_correct", "text_random"]
    results = []
    for config in configs:
        for seed in args.seeds:
            result = train_one(
                config,
                seed,
                features,
                labels,
                splits,
                prototypes,
                args.epochs,
                args.patience,
                args.device,
            )
            results.append(result)
            write(
                output / "partial_results.json",
                dict(status="RUNNING", completed=len(results), results=results),
            )
            print(
                f"COMPLETE {config} seed={seed} "
                f"test_f1={result['test']['macro_f1']:.4f}",
                flush=True,
            )
    write(
        output / "results.json",
        dict(status="PASS", categories=index["categories"], results=results),
    )
    build_report(output, results, index["categories"])
    summaries = read(output / "seed_summary.json")
    complete = dict(
        status="PASS",
        utc=utc(),
        prepared_receipt_sha256=sha(prepared / "receipt.json"),
        seeds=args.seeds,
        configs=configs,
        model_selection="validation macro-F1 minus 0.1 validation loss",
        test_evaluations=1,
        summaries=summaries,
        optimizer_updates=sum(len(result["history"]) * (768 // 128) for result in results),
    )
    write(output / "completion_receipt.json", complete)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
