"""Figure for the local run: crops, embedding margins, 4B teacher verdicts."""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
INK, BODY, MUTED = "#1B2430", "#3A4453", "#6B7484"
CV, CF = "#B2453F", "#3E6FA8"   # vortex / fold colour

W, H = 1680, 1260


def F(s, b=False):
    return ImageFont.truetype(FONT_B if b else FONT, s)


def main():
    emb = json.load(open(os.path.join(HERE, "emb_result.json"), encoding="utf-8"))
    runs = []
    for fn, tag in [("teacher_result.json", "crop 448"), ("teacher_result_zoom.json", "zoom")]:
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            t = json.load(open(p, encoding="utf-8"))
            for r in t["results"]:
                runs.append((tag, r))

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    d.text((60, 30), "本地实跑：Qwen3-VL-Embedding-2B + Qwen3-VL-4B", font=F(38, True), fill=INK)
    d.text((60, 84), "RTX 2060 6 GB ｜ torch 2.5.1+cu124 ｜ transformers 4.57.6 ｜ 4B 以 bf16 分层放置（GPU 4 GiB + CPU）",
           font=F(19), fill=MUTED)
    d.line([60, 122, W - 60, 122], fill="#D6DBE3", width=2)

    # ---------- crops ----------
    def paste_crop(fn, x, y, size, label, col):
        im = Image.open(os.path.join(HERE, fn)).convert("RGB").resize((size, size), Image.LANCZOS)
        img.paste(im, (x, y))
        d.rectangle([x - 2, y - 2, x + size + 2, y + size + 2], outline=col, width=3)
        d.text((x, y + size + 8), label, font=F(18, True), fill=col)

    paste_crop("pair_A_vortex.png", 60, 150, 300, "A｜N20031219：卷曲（rubric 4/4）", CV)
    paste_crop("pair_B_fold.png", 400, 150, 300, "B｜N20031223：折叠（rubric 0/4）", CF)
    d.text((60, 500), "整块 crop（448 px）", font=F(18), fill=MUTED)

    paste_crop("zoom_A.png", 60, 552, 150, "", CV)
    paste_crop("zoom_B.png", 250, 552, 150, "", CF)
    d.text((60, 712), "A zoom：折点/暗缝特写", font=F(16, True), fill=CV)
    d.text((286, 712), "B zoom：折角特写", font=F(16, True), fill=CF)

    # ---------- margins ----------
    bx, by, zero = 780, 160, 880
    d.text((bx, 130), "rubric 文本的判别方向：vortex − fold（cosine）", font=F(22, True), fill=INK)
    keys = ["OP001", "OP002", "OP003", "OP004", "OP005",
            "OP001e", "OP002e", "OP003e", "OP004e", "OP005e"]
    mg = emb["margin_vortex_minus_fold"]
    vals = [mg[k] for k in keys]
    scale = 520 / max(0.12, max(abs(v) for v in vals))
    for i, (k, v) in enumerate(zip(keys, vals)):
        y = by + i * 38
        w = abs(v) * scale
        col = CV if v > 0 else CF
        if v >= 0:
            d.rectangle([zero, y, zero + w, y + 22], fill=col)
        else:
            d.rectangle([zero - w, y, zero, y + 22], fill=col)
        d.text((bx, y), k, font=F(17), fill=BODY)
        d.text((zero + 560, y), f"{v:+.3f}", font=F(17, True), fill=col)
    d.line([zero, by - 4, zero, by + len(keys) * 38], fill="#8A93A3", width=2)
    d.text((bx, by + len(keys) * 38 + 6),
           "正=更像卷曲，负=更像折叠。OP005 是“折叠”负文本，理想应为负。",
           font=F(17), fill=MUTED)
    d.text((bx, by + len(keys) * 38 + 34),
           "OP001/003/004 方向正确且幅度较大；OP002（暗缝）虽为正但只有 +0.056；OP005 符号相反。",
           font=F(17), fill=MUTED)

    # ---------- teacher ----------
    ty = 760
    d.line([60, ty - 24, W - 60, ty - 24], fill="#D6DBE3", width=2)
    d.text((60, ty), "4B 教师输出（贪心解码，220 token 上限）", font=F(24, True), fill=INK)
    y = ty + 46
    for tag, rec in runs:
        obj = rec.get("obj") or {}
        errs = [e for e in (rec.get("contract_errors") or []) if not (e == "pred_shape" and not obj.get("pred"))]
        if not errs:
            ok = "contract OK" if obj.get("pred") else "OK（v2 不要求 pred）"
        else:
            ok = "contract: " + ",".join(errs)
        head = f"{tag:9s} {rec['mode']:9s} winner={obj.get('winner','?'):9s} {rec['seconds']:6.1f}s"
        d.text((60, y), head, font=F(19, True), fill=INK)
        d.text((760, y), ok, font=F(17), fill=("#2F6F6F" if not errs else CV))
        y += 26
        pred = obj.get("pred")
        extra = f"pred A={pred['A']} B={pred['B']}" if pred else "no pred (v2 prompt)"
        d.text((78, y), f"{extra}   visibility={obj.get('visibility')}", font=F(17), fill=BODY)
        y += 24
        d.text((78, y), "“" + (obj.get("evidence") or "")[:110] + "”", font=F(17), fill=MUTED)
        y += 34

    d.text((60, y + 16),
           "结论：checklist 把失败模式从“欠判（tie / poor）”换成“过判（把 B 判成 4/4）”，并没有稳定变对。",
           font=F(21, True), fill=CV)
    d.text((60, y + 48),
           "这正是 gate 要拦的情况：先在成对集上量 order consistency，再决定是否值得蒸馏。",
           font=F(18), fill=MUTED)

    img.save(os.path.join(HERE, "fig_local_run.png"))
    print("saved", img.size)


if __name__ == "__main__":
    main()



