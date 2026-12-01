"""图形界面：选图 → 写问题 → 看回答。

不需要命令行：双击本目录的「启动-看图回答.bat」即可。
"""
from __future__ import annotations

import argparse
import logging
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

import qwen_core

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "Qwen3-VL-4B"
SAMPLE = HERE / "samples" / "sample_N0001.png"

DEFAULT_PROMPT = (
    "这是一张全天空极光相机（ASI）拍摄的灰度图像：鱼眼镜头对准天顶，"
    "外围八边形是相机外壳遮挡，暗背景是夜空，图中的亮带是极光。"
    "请用中文描述：最亮的结构在画面什么位置、主要走向是什么、有没有回折或近闭合。"
)

FONT = ("Microsoft YaHei", 11)
FONT_BOLD = ("Microsoft YaHei", 11, "bold")

LOG = HERE / "logs"
LOG.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG / "app.log", level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8",
)


class InstructApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model = None
        self.processor = None
        self.quant = ""
        self.busy = False
        self.image_path = SAMPLE if SAMPLE.exists() else None
        self.photo = None
        self.last = None  # 上一次的 {image, prompt, answer}，供「继续写」用
        self.queue: queue.Queue = queue.Queue()

        self._build()
        if self.image_path:
            self._show_preview(self.image_path)
        if os.environ.get("QWEN_DEMO_AUTORUN") == "1":  # 截图/演示用
            self.root.after(1500, self.start)
        self.root.after(120, self._poll)

    # ---------------------------------------------------------------- UI
    def _build(self) -> None:
        self.root.title("极光图像识别 — Qwen3-VL 本地模型")
        self.root.geometry("820x900")
        self.root.minsize(720, 780)

        head = tk.Frame(self.root)
        head.pack(fill="x", padx=18, pady=(14, 4))
        tk.Label(head, text="极光图像识别", font=("Microsoft YaHei", 17, "bold")).pack(anchor="w")
        tk.Label(head, text="选一张图 → 写上你的问题 → 点「开始识别」。模型在本机运行，不联网。",
                 font=FONT, fg="#5a6b78").pack(anchor="w", pady=(2, 0))

        # 图片区
        img_row = tk.Frame(self.root)
        img_row.pack(fill="x", padx=18, pady=10)

        self.preview = tk.Label(img_row, width=240, height=240, bg="#0f1418",
                                fg="#8fa3b3", text="")
        self.preview.pack(side="left")

        right = tk.Frame(img_row)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        tk.Button(right, text="换一张图片…", font=FONT_BOLD, padx=12, pady=6,
                  command=self.choose_image).pack(anchor="w")

        self.file_label = tk.Label(right, text="", font=FONT, fg="#33475a",
                                   wraplength=430, justify="left")
        self.file_label.pack(anchor="w", pady=(10, 0))

        tk.Label(right, text="提示：首次识别要先加载模型，约 10 秒；之后每张图约 20 秒。",
                 font=("Microsoft YaHei", 10), fg="#7a8a96",
                 wraplength=430, justify="left").pack(anchor="w", pady=(12, 0))

        # 问题区
        tk.Label(self.root, text="你要问的问题（可以按需要修改）：",
                 font=FONT_BOLD).pack(anchor="w", padx=18)
        self.prompt = tk.Text(self.root, height=4, font=FONT, wrap="word",
                              relief="solid", bd=1, padx=8, pady=6)
        self.prompt.pack(fill="x", padx=18, pady=(4, 10))
        self.prompt.insert("1.0", DEFAULT_PROMPT)

        # 运行按钮
        self.run_btn = tk.Button(self.root, text="开始识别", font=("Microsoft YaHei", 13, "bold"),
                                 bg="#1f6feb", fg="white", activebackground="#1a5fd0",
                                 activeforeground="white", relief="flat", pady=9,
                                 command=self.start)
        self.run_btn.pack(fill="x", padx=18)

        self.status = tk.Label(self.root, text="就绪。", font=("Microsoft YaHei", 10),
                               fg="#5a6b78", wraplength=770, justify="left")
        self.status.pack(anchor="w", padx=18, pady=(6, 8))

        # 结果区：先占住底部按钮条，结果框再吃掉剩余空间，窗口变矮时按钮也不会被裁掉
        bottom = tk.Frame(self.root)
        bottom.pack(side="bottom", fill="x", padx=18, pady=(0, 14))
        tk.Button(bottom, text="复制回答", font=FONT, padx=10, pady=4,
                  command=self.copy_result).pack(side="left")
        self.continue_btn = tk.Button(bottom, text="继续写", font=FONT, padx=10, pady=4,
                                      state="disabled", command=self.continue_writing)
        self.continue_btn.pack(side="left", padx=8)
        tk.Button(bottom, text="清空", font=FONT, padx=10, pady=4,
                  command=self.clear_all).pack(side="left")

        tk.Label(self.root, text="模型回答：", font=FONT_BOLD).pack(anchor="w", padx=18)
        self.result = ScrolledText(self.root, height=10, font=("Microsoft YaHei", 12),
                                   wrap="word", relief="solid", bd=1, padx=10, pady=8)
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
        self.status.config(text="已选择图片，可以点「开始识别」。")

    def _show_preview(self, path: Path) -> None:
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((240, 240))
                self.photo = ImageTk.PhotoImage(im)
            self.preview.config(image=self.photo, text="")
            self.file_label.config(text=str(path))
        except Exception as exc:  # 预览失败不影响识别
            self.preview.config(image="", text="无法预览")
            self.file_label.config(text=f"{path}\n（预览失败：{exc}）")
            logging.exception("preview failed")

    def start(self) -> None:
        if self.busy:
            return
        if not self.image_path or not Path(self.image_path).exists():
            messagebox.showwarning("还没有选图片", "请先点「换一张图片…」选一张图。")
            return
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            messagebox.showwarning("问题为空", "请在「你要问的问题」里写一句话。")
            return

        self.busy = True
        self.run_btn.config(state="disabled", text="正在识别，请稍等…")
        self.continue_btn.config(state="disabled")
        self.last = None
        self.set_result("")
        self.status.config(text="正在加载模型（第一次约 10 秒）…")
        threading.Thread(target=self._work, args=(str(self.image_path), prompt),
                         daemon=True).start()

    # ------------------------------------------------------------- 后台
    def _work(self, image_path: str, prompt: str) -> None:
        try:
            if self.model is None:
                self.model, self.processor, self.quant = qwen_core.load_instruct(MODEL_DIR)
                self.queue.put(("status", f"模型已加载（{self.quant}），正在看图和生成回答…"))
            else:
                self.queue.put(("status", "正在看图和生成回答…"))
            result = qwen_core.answer_image(self.model, self.processor, image_path, prompt)
            self.queue.put(("done", result))
        except Exception as exc:
            logging.error("inference failed\n%s", traceback.format_exc())
            self.queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def continue_writing(self) -> None:
        if self.busy or not self.last:
            return
        self.busy = True
        self.run_btn.config(state="disabled")
        self.continue_btn.config(state="disabled")
        self.status.config(text="正在接着写…")
        threading.Thread(target=self._work_continue, daemon=True).start()

    def _work_continue(self) -> None:
        try:
            result = qwen_core.continue_answer(
                self.model, self.processor,
                self.last["image"], self.last["prompt"], self.last["answer"],
            )
            self.queue.put(("continued", result))
        except Exception as exc:
            logging.error("continue failed\n%s", traceback.format_exc())
            self.queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "status":
                    self.status.config(text=payload)
                elif kind == "done":
                    self._show_result(payload)
                elif kind == "continued":
                    self._show_continued(payload)
                elif kind == "error":
                    self._show_error(payload)
        except queue.Empty:
            pass
        self.root.after(120, self._poll)

    def _show_result(self, result: dict) -> None:
        answer = result["answer"] or "（模型没有给出回答）"
        self.set_result(answer)
        self.last = {"image": result["image"], "prompt": result["prompt"], "answer": answer}
        self._report(result["seconds"], result["new_tokens"], result["truncated"])
        self._reset_button()

    def _show_continued(self, result: dict) -> None:
        if not self.last:
            return
        self.last["answer"] += result["text"]
        self.set_result(self.last["answer"])
        self._report(result["seconds"], result["new_tokens"], result["truncated"])
        self._reset_button()

    def _report(self, seconds: float, tokens: int, truncated: bool) -> None:
        text = f"完成 · {seconds:.1f} 秒 · 生成 {tokens} token"
        if truncated:
            text += " · 回答到上限、可能没写完，可点「继续写」"
            self.continue_btn.config(state="normal")
        else:
            self.continue_btn.config(state="disabled")
        self.status.config(text=text)

    def _show_error(self, message: str) -> None:
        self._reset_button()
        self.status.config(text="出错了，详情见弹窗。")
        messagebox.showerror("识别失败",
                             f"{message}\n\n常见原因：显存被其他程序占用。\n"
                             f"可以关掉浏览器里占显卡的页面后重试。\n\n日志：{LOG / 'app.log'}")

    def _reset_button(self) -> None:
        self.busy = False
        self.run_btn.config(state="normal", text="开始识别")

    # ------------------------------------------------------------- 其他
    def set_result(self, text: str) -> None:
        self.result.configure(state="normal")
        self.result.delete("1.0", "end")
        if text:
            self.result.insert("1.0", text)
        self.result.configure(state="disabled")
        self.result.see("1.0")
        self.result.yview_moveto(0.0)

    def clear_all(self) -> None:
        self.set_result("")
        self.last = None
        self.continue_btn.config(state="disabled")
        self.status.config(text="就绪。")

    def copy_result(self) -> None:
        text = self.result.get("1.0", "end").strip()
        if not text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.config(text="回答已复制到剪贴板。")


def selftest() -> None:
    print("loading model …", flush=True)
    model, processor, quant = qwen_core.load_instruct(MODEL_DIR)
    print(f"loaded ({quant})", flush=True)
    result = qwen_core.answer_image(model, processor, SAMPLE, DEFAULT_PROMPT)
    print(f"seconds={result['seconds']} tokens={result['new_tokens']} "
          f"vram={result['peak_vram_gib']}", flush=True)
    print(result["answer"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true", help="不开窗口，跑一次推理")
    args, _ = parser.parse_known_args()
    if args.selftest:
        selftest()
        return

    root = tk.Tk()
    try:
        InstructApp(root)
        root.mainloop()
    except Exception:
        logging.error("gui crashed\n%s", traceback.format_exc())
        messagebox.showerror("程序出错", traceback.format_exc()[-800:])
        raise


if __name__ == "__main__":
    if sys.stdout is not None:  # pythonw.exe 下 stdout 为 None
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
