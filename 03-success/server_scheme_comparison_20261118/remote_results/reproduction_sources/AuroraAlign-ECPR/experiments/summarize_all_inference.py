"""Summarize whole-archive inference: CSV + per-folder contact sheets."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ecpr_utils.common import fmt, md_table  # noqa: E402

OUT = ROOT / "predictions" / "all_images"


def sheet(files, out, title):
    if not files:
        return
    cols, rows = 3, 4
    tw, th = 300, 300
    canvas = Image.new("RGB", (cols * tw, rows * (th + 18) + 26), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 6), title, fill="black")
    for k, f in enumerate(files[: cols * rows]):
        im = Image.open(f).convert("RGB")
        im.thumbnail((tw, th))
        x = (k % cols) * tw
        y = 26 + (k // cols) * (th + 18)
        canvas.paste(im, (x, y))
        dr.text((x + 4, y + th + 2), f.parent.name, fill="black")
    canvas.save(out, quality=90)


def main():
    imgs = sorted(OUT.rglob("*.jpg"))
    rows = []
    for f in imgs:
        j = f.with_suffix(".json")
        if not j.exists():
            continue
        import json
        d = json.loads(j.read_text(encoding="utf-8"))
        rec = {"relative": str(f.relative_to(OUT)), "width": d["width"],
               "height": d["height"], "n_windows": d["n_windows"]}
        for i, t in enumerate(d["top5"], 1):
            rec[f"top{i}_score"] = t["score"]
            rec[f"top{i}_box"] = " ".join(f"{v:.1f}" for v in t["box"])
        rows.append(rec)
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    # one sheet per top-level folder
    (OUT / "_contact_sheets").mkdir(exist_ok=True)
    for top in sorted({f.relative_to(OUT).parts[0] for f in imgs}):
        fs = [f for f in imgs if f.relative_to(OUT).parts[0] == top]
        if not fs:
            continue
        idx = [int(i * (len(fs) - 1) / 11) for i in range(min(12, len(fs)))] if len(fs) > 1 else [0]
        sheet([fs[i] for i in idx], OUT / "_contact_sheets" / f"{top}.jpg", f"{top}  ({len(fs)} images)")
    allidx = [int(i * (len(imgs) - 1) / 11) for i in range(12)] if len(imgs) > 1 else [0]
    sheet([imgs[i] for i in allidx], OUT / "_contact_sheets" / "_global.jpg", f"all images ({len(imgs)})")
    L = [
        "# 全量图片推理：D8 框与热力图", "",
        md_table([["已推理图片", len(D)], ["顶层目录", D.relative.nunique() if len(D) else 0],
                  ["平均窗口", fmt(D.n_windows.mean(), 1) if len(D) else "n/a"],
                  ["平均 top1 分数", fmt(D.top1_score.mean()) if len(D) else "n/a"]],
                 ["项目", "值"]), "",
        "每个 JPEG 叠加候选分数热力图与 D8 top-5 框（红），JSON 保存框与分数；"
        "这是**定性全量推理**，不是有标签的基准评估，不能报告 R@5/FPR。", "",
        "## 目录", "",
        md_table([[k, v] for k, v in D.relative.str.split("/").str[0].value_counts().items()],
                 ["顶层目录", "图片数"]), "",
    ]
    (ROOT / "reports" / "all_images_inference.md").write_text("\n".join(L), encoding="utf-8")
    print("SUMMARY_OK", len(D))


if __name__ == "__main__":
    main()
