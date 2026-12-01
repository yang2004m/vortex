"""把 instruct / embedding 两次 demo 的结果 JSON 拼成一页 report.html。"""
from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INS = HERE / "result_instruct_fullframe.json"
EMB = HERE / "result_embedding.json"
IMAGE = HERE / "samples" / "sample_N0001.png"


def esc(x: str) -> str:
    return html.escape(str(x))


def main() -> None:
    ins = json.loads(INS.read_text(encoding="utf-8"))
    emb = json.loads(EMB.read_text(encoding="utf-8"))

    rows = []
    order = emb["ranked"]
    for rank, i in enumerate(order, 1):
        rows.append(
            f"<tr><td>{rank}</td><td>{emb['cosine'][i]:+.4f}</td>"
            f"<td>{esc(emb['captions'][i])}</td></tr>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-VL 本地调用结果</title>
<style>
 body{{margin:36px auto;padding:0 20px;max-width:920px;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#17222c}}
 h1{{font-size:24px}} h2{{font-size:19px;margin-top:34px;border-bottom:1px solid #ccd5db;padding-bottom:6px}}
 img{{width:300px;height:300px;object-fit:contain;background:#111;border-radius:6px}}
 .flex{{display:flex;gap:24px;align-items:flex-start}}
 .meta{{font-size:13px;color:#5a6b78}} code{{background:#eef2f5;padding:1px 5px;border-radius:4px;font-size:13px}}
 blockquote{{margin:10px 0;padding:10px 16px;background:#eef3f6;border-left:3px solid #8aa7bb;white-space:pre-wrap}}
 table{{border-collapse:collapse;margin-top:8px}} th,td{{border-bottom:1px solid #dde4e9;padding:6px 12px;text-align:left}}
 th{{font-weight:600;color:#3b4d5c}} td:first-child{{color:#7a8a96}}
</style>
<h1>本地 Qwen3-VL 调用结果</h1>
<p class="meta">GPU: RTX 2060 6 GB · torch 2.5.1+cu124 · transformers 4.57.1 · 模型均为本目录下的本地权重</p>

<h2>1. Qwen3-VL-4B-Instruct：图像 + 提示词 → 文本</h2>
<div class="flex">
  <img src="samples/sample_N0001.png" alt="sample">
  <div>
    <p class="meta">量化 {esc(ins['quantization'])} · 图像 {ins['image_size'][0]}x{ins['image_size'][1]} ·
    图像 token {ins['image_tokens']} · 生成 {ins['new_tokens']} token ·
    加载 {ins['load_seconds']}s · 推理 {ins['generate_seconds']}s · 显存峰值 {ins['peak_vram_gib']} GiB</p>
    <p><b>提示词</b></p>
    <blockquote>{esc(ins['prompt'])}</blockquote>
    <p><b>回答</b></p>
    <blockquote>{esc(ins['answer'])}</blockquote>
  </div>
</div>

<h2>2. Qwen3-VL-Embedding-2B：图像 / 文本 → 2048 维向量</h2>
<p class="meta">{esc(emb['mode'])} · 维度 {emb['dim']} · 加载 {emb['load_seconds']}s ·
编码 {emb['encode_seconds']}s · 显存峰值 {emb['peak_vram_gib']} GiB</p>
<div class="flex">
  <img src="samples/sample_N0001.png" alt="sample">
  <div>
    <p>用同一张图与 4 句候选描述做余弦相似度排序：</p>
    <table><tr><th>名次</th><th>余弦</th><th>候选描述</th></tr>{''.join(rows)}</table>
    <p class="meta">注：4 句都只是“像不像”的粗粒度匹配，第 1 名与第 2 名只差
    {abs(emb['cosine'][order[0]] - emb['cosine'][order[1]]):.3f}；细粒度形态判断要靠 Instruct 或几何特征，不能只看 embedding 名次。</p>
  </div>
</div>

<h2>3. 怎么复现</h2>
<blockquote>cd D:\\success
.venv\\Scripts\\python.exe qwen_call_demo_20261119\\instruct_demo.py --image qwen_call_demo_20261119\\samples\\sample_N0001.png --prompt "用中文描述这张全天空极光图像"
.venv\\Scripts\\python.exe qwen_call_demo_20261119\\embedding_demo.py --image qwen_call_demo_20261119\\samples\\sample_N0001.png</blockquote>
</html>"""
    out = HERE / "report.html"
    out.write_text(page, encoding="utf-8")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
