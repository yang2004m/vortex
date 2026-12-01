"""图形界面：给一张图打几条候选描述，看模型觉得哪条最像。

不需要命令行：双击本目录的「启动-比一比描述.bat」即可。
"""
from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

import torch
from PIL import Image, ImageTk

import qwen_core

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "Qwen3-VL-Embedding-2B"
SAMPLE = HERE / "samples" / "sample_N0001.png"

DEFAULT_CAPTIONS = """一条明亮的极光弧带从画面下部中央伸向右上角，中段有明显折弯，末端变宽变亮。
画面中央有一个闭合的螺旋状极光涡旋。
夜空中只有均匀的暗背景，没有任何极光结构。
极光带近似水平地横穿天顶，亮度沿走向基本均匀。"""

FONT = ("Microsoft YaHei", 11)
FONT_BOLD = ("Microsoft YaHei", 11, "bold")

LOG = HERE / "logs"
LOG.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG / "app.log", level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8",
)


class EmbeddingApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.embedder = None
        self.busy = False
        self.image_path = SAMPLE if SAMPLE.exists() else None
        self.photo = None
        self.queue: queue.Queue = queue.Queue()

        self._build()
        if self.image_path:
            self._show_preview(self.image_path)
        if os.environ.get("QWEN_DEMO_AUTORUN") == "1":  # 截图/演示用
            self.root.after(1500, self.start)
        self.root.after(120, self._poll)

    # ---------------------------------------------------------------- UI
    def _build(self) -> None:
        self.root.title("图片和描述有多像 — Qwen3-VL-Embedding 本地模型")
        self.root.geometry("820x900")
        self.root.minsize(720, 780)

        head = tk.Frame(self.root)
        head.pack(fill="x", padx=18, pady=(14, 4))
        tk.Label(head, text="图片和描述有多像？", font=("Microsoft YaHei", 17, "bold")).pack(anchor="w")
        tk.Label(head, text="给同一张图写几句描述，程序逐句打分：分数越接近 1，模型认为越像。",
                 font=FONT, fg="#5a6b78").pack(anchor="w", pady=(2, 0))

        img_row = tk.Frame(self.root)
        img_row.pack(fill="x", padx=18, pady=10)

        self.preview = tk.Label(img_row, width=220, height=220, bg="#0f1418", fg="#8fa3b3")
        self.preview.pack(side="left")

        right = tk.Frame(img_row)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        tk.Button(right, text="换一张图片…", font=FONT_BOLD, padx=12, pady=6,
                  command=self.choose_image).pack(anchor="w")
        self.file_label = tk.Label(right, text="", font=FONT, fg="#33475a",
                                   wraplength=470, justify="left")
        self.file_label.pack(anchor="w", pady=(10, 0))
        tk.Label(right, text="提示：首次计算要先加载模型，约 10 秒；之后每张图约 2 秒。",
                 font=("Microsoft YaHei", 10), fg="#7a8a96",
                 wraplength=470, justify="left").pack(anchor="w", pady=(12, 0))

        tk.Label(self.root, text="候选描述（一行一句，可以自己改、自己加）：",
                 font=FONT_BOLD).pack(anchor="w", padx=18)
        self.captions = tk.Text(self.root, height=6, font=FONT, wrap="word",
                                relief="solid", bd=1, padx=8, pady=6)
        self.captions.pack(fill="x", padx=18, pady=(4, 10))
        self.captions.insert("1.0", DEFAULT_CAPTIONS)

        self.run_btn = tk.Button(self.root, text="计算相似度", font=("Microsoft YaHei", 13, "bold"),
                                 bg="#1f6feb", fg="white", activebackground="#1a5fd0",
                                 activeforeground="white", relief="flat", pady=9,
                                 command=self.start)
        self.run_btn.pack(fill="x", padx=18)

        self.status = tk.Label(self.root, text="就绪。", font=("Microsoft YaHei", 10), fg="#5a6b78")
        self.status.pack(anchor="w", padx=18, pady=(6, 8))

        # 结果区：先占住底部按钮条，结果框再吃掉剩余空间
        bottom = tk.Frame(self.root)
        bottom.pack(side="bottom", fill="x", padx=18, pady=(0, 14))
        tk.Button(bottom, text="复制结果", font=FONT, padx=10, pady=4,
                  command=self.copy_result).pack(side="left")
        tk.Button(bottom, text="清空", font=FONT, padx=10, pady=4,
                  command=lambda: self.set_result("")).pack(side="left", padx=8)

        tk.Label(self.root, text="排序结果：", font=FONT_BOLD).pack(anchor="w", padx=18)
        self.result = ScrolledText(self.root, height=10, font=FONT, wrap="word",
                                   relief="solid", bd=1, padx=10, pady=8)
        self.result.pack(fill="both", expand=True, padx=18, pady=(4, 6))
        self.result.configure(state="disabled")

    # ------------------------------------------------------------- 交互
    def choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择一张图片",
            initialdir=str(HERE / "samples"),
            filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self.image_path = Path(path)
        self._show_preview(self.image_path)
        self.set_result("")
        self.status.config(text="已选择图片，可以点「计算相似度」。")

    def _show_preview(self, path: Path) -> None:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((220, 220))
                self.photo = ImageTk.PhotoImage(im)
            self.preview.config(image=self.photo, text="")
            self.file_label.config(text=str(path))
        except Exception as exc:
            self.preview.config(image="", text="无法预览")
            self.file_label.config(text=f"{path}\n（预览失败：{exc}）")
            logging.exception("preview failed")

    def start(self) -> None:
        if self.busy:
            return
        if not self.image_path or not Path(self.image_path).exists():
            messagebox.showwarning("还没有选图片", "请先点「换一张图片…」选一张图。")
            return
        captions = [line.strip() for line in
                    self.captions.get("1.0", "end").splitlines() if line.strip()]
        if len(captions) < 2:
            messagebox.showwarning("描述太少", "至少写两句不同的描述才能排序。")
            return

        self.busy = True
        self.run_btn.config(state="disabled", text="正在计算，请稍等…")
        self.set_result("")
        self.status.config(text="正在加载模型（第一次约 10 秒）…")
        threading.Thread(target=self._work, args=(str(self.image_path), captions),
                         daemon=True).start()

    # ------------------------------------------------------------- 后台
    def _work(self, image_path: str, captions: list[str]) -> None:
        try:
            if self.embedder is None:
                self.embedder = qwen_core.load_embedder(MODEL_DIR)
                self.queue.put(("status", "模型已加载，正在计算向量…"))
            else:
                self.queue.put(("status", "正在计算向量…"))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            ranked = qwen_core.rank_captions(self.embedder, image_path, captions)
            elapsed = time.perf_counter() - t0
            peak = qwen_core.peak_vram_gib()
            self.queue.put(("done", {"ranked": ranked, "peak": peak, "seconds": elapsed}))
        except Exception as exc:
            logging.error("embedding failed\n%s", traceback.format_exc())
            self.queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "status":
                    self.status.config(text=payload)
                elif kind == "done":
                    self._show_result(payload)
                elif kind == "error":
                    self._show_error(payload)
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _show_result(self, payload: dict) -> None:
        ranked = payload["ranked"]
        lines = []
        for i, item in enumerate(ranked, 1):
            lines.append(f"{i}.  {item['score']:+.3f}    {item['caption']}")
        if len(ranked) >= 2:
            gap = ranked[0]["score"] - ranked[1]["score"]
            lines.append("")
            lines.append(f"第 1 名领先第 2 名 {gap:+.3f}；差距小于 0.02 时，模型基本分不清这两句。")
        self.set_result("\n".join(lines))
        self.status.config(text=f"完成 · 用时 {payload['seconds']:.1f} 秒 · "
                                f"显存峰值 {payload['peak']} GiB")
        self._reset_button()

    def _show_error(self, message: str) -> None:
        self._reset_button()
        self.status.config(text="出错了，详情见弹窗。")
        messagebox.showerror("计算失败",
                             f"{message}\n\n常见原因：显存被其他程序占用。\n"
                             f"可以关掉浏览器里占显卡的页面后重试。\n\n日志：{LOG / 'app.log'}")

    def _reset_button(self) -> None:
        self.busy = False
        self.run_btn.config(state="normal", text="计算相似度")

    # ------------------------------------------------------------- 其他
    def set_result(self, text: str) -> None:
        self.result.configure(state="normal")
        self.result.delete("1.0", "end")
        if text:
            self.result.insert("1.0", text)
        self.result.configure(state="disabled")

    def copy_result(self) -> None:
        text = self.result.get("1.0", "end").strip()
        if not text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.config(text="结果已复制到剪贴板。")


def selftest() -> None:
    print("loading embedder …", flush=True)
    emb = qwen_core.load_embedder(MODEL_DIR)
    captions = [line for line in DEFAULT_CAPTIONS.splitlines() if line.strip()]
    ranked = qwen_core.rank_captions(emb, SAMPLE, captions)
    print(f"vram={qwen_core.peak_vram_gib()}", flush=True)
    for i, item in enumerate(ranked, 1):
        print(f"{i}. {item['score']:+.4f}  {item['caption']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true", help="不开窗口，跑一次计算")
    args, _ = parser.parse_known_args()
    if args.selftest:
        selftest()
        return

    root = tk.Tk()
    try:
        EmbeddingApp(root)
        root.mainloop()
    except Exception:
        logging.error("gui crashed\n%s", traceback.format_exc())
        messagebox.showerror("程序出错", traceback.format_exc()[-800:])
        raise


if __name__ == "__main__":
    if sys.stdout is not None:  # pythonw.exe 下 stdout 为 None
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
