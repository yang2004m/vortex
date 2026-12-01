"""ASI image four-point bounding box viewer.

Install: pip install pillow
Run: python asi_bbox_tool.py
"""

import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk


class BoxTool(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ASI 极光定位框工具")
        self.geometry("1000x760")
        self.minsize(700, 550)
        self.source = None
        self.source_path = None
        self.annotated = None
        self.preview_photo = None

        controls = ttk.Frame(self, padding=12)
        controls.pack(side="left", fill="y")
        ttk.Button(controls, text="导入图片", command=self.open_image).pack(fill="x", pady=4)
        self.info = ttk.Label(controls, text="尚未加载图片")
        self.info.pack(anchor="w", pady=(4, 16))

        ttk.Label(controls, text="输入四个点的真实像素坐标 (x, y)：").pack(anchor="w")
        self.coords = []
        for n in range(4):
            row = ttk.Frame(controls)
            row.pack(fill="x", pady=5)
            ttk.Label(row, text=f"P{n + 1}", width=4).pack(side="left")
            x = ttk.Entry(row, width=9)
            y = ttk.Entry(row, width=9)
            x.pack(side="left", padx=3)
            ttk.Label(row, text=",").pack(side="left")
            y.pack(side="left", padx=3)
            self.coords.append((x, y))

        ttk.Label(controls, text="或者粘贴 Qwen 输出的 JSON / bbox：").pack(anchor="w", pady=(18, 4))
        self.paste = tk.Text(controls, height=8, width=32)
        self.paste.pack(fill="x")
        ttk.Button(controls, text="从粘贴内容读取四点", command=self.parse_paste).pack(fill="x", pady=5)
        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Button(controls, text="绘制水平矩形框", command=self.draw_box).pack(fill="x", pady=5)
        ttk.Button(controls, text="保存标注图片", command=self.save_image).pack(fill="x", pady=5)
        ttk.Label(controls, text="说明：自动取四点的最小/最大 x、y，\n生成水平矩形框；不改变原图尺寸。", justify="left").pack(anchor="w", pady=12)

        display = ttk.Frame(self, padding=12)
        display.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(display, background="#222222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.refresh_preview())

    def open_image(self):
        path = filedialog.askopenfilename(
            title="选择 ASI 图片",
            filetypes=[("图像", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            with Image.open(path) as image:
                self.source = image.convert("RGB")
        except Exception as exc:
            messagebox.showerror("无法打开图片", str(exc))
            return
        self.source_path = Path(path)
        self.annotated = self.source.copy()
        w, h = self.source.size
        self.info.config(text=f"{self.source_path.name}\n真实尺寸：{w} × {h} 像素")
        self.refresh_preview()

    def parse_paste(self):
        raw = self.paste.get("1.0", "end").strip()
        try:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                # Accept a bbox copied from inside a longer response.
                match = re.search(r'"bbox"\s*:\s*(\[\s*\[[\s\S]*?\]\s*\])', raw)
                if not match:
                    raise ValueError("请粘贴包含 bbox 的 JSON，或四点数组")
                parsed = json.loads(match.group(1))
            points = parsed.get("bbox") if isinstance(parsed, dict) else parsed
            if not isinstance(points, list) or len(points) != 4 or any(
                not isinstance(point, list) or len(point) != 2 for point in points
            ):
                raise ValueError("bbox 应包含四个 [x, y] 坐标")
            for (x_entry, y_entry), (x, y) in zip(self.coords, points):
                if isinstance(x, bool) or isinstance(y, bool):
                    raise ValueError("坐标必须为整数")
                x, y = int(x), int(y)
                x_entry.delete(0, "end")
                y_entry.delete(0, "end")
                x_entry.insert(0, str(x))
                y_entry.insert(0, str(y))
        except (ValueError, TypeError) as exc:
            messagebox.showerror("读取失败", str(exc))

    def draw_box(self):
        if self.source is None:
            messagebox.showwarning("请先导入图片", "先点击‘导入图片’。")
            return
        try:
            points = [(int(x.get().strip()), int(y.get().strip())) for x, y in self.coords]
        except ValueError:
            messagebox.showerror("坐标格式错误", "请为四个点输入整数 x 和 y。")
            return
        w, h = self.source.size
        if any(not (0 <= x < w and 0 <= y < h) for x, y in points):
            messagebox.showerror(
                "坐标越界",
                f"图片为 {w}×{h}，x 必须在 0–{w-1}，y 必须在 0–{h-1}。\n"
                "如果模型输出了 0–1000 归一化坐标，请先转换成真实像素坐标。",
            )
            return
        xs, ys = zip(*points)
        left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        if left == right or top == bottom:
            messagebox.showerror("无效矩形", "矩形宽度和高度必须大于零。")
            return
        self.annotated = self.source.copy()
        drawer = ImageDraw.Draw(self.annotated)
        drawer.rectangle((left, top, right, bottom), outline="#ff3030", width=max(2, round(min(w, h) / 150)))
        self.refresh_preview()
        self.info.config(text=f"{self.source_path.name}\n{w} × {h} 像素\n框：({left}, {top}) – ({right}, {bottom})")

    def refresh_preview(self):
        if self.annotated is None:
            return
        available_w = self.canvas.winfo_width() - 20
        available_h = self.canvas.winfo_height() - 20
        if available_w < 20 or available_h < 20:
            return
        image = self.annotated.copy()
        image.thumbnail((available_w, available_h), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(
            self.canvas.winfo_width() // 2,
            self.canvas.winfo_height() // 2,
            image=self.preview_photo,
            anchor="center",
        )

    def save_image(self):
        if self.annotated is None:
            messagebox.showwarning("没有图片", "请先导入并绘制图片。")
            return
        suggested = f"{self.source_path.stem}_bbox.png"
        path = filedialog.asksaveasfilename(
            title="保存标注图片", defaultextension=".png", initialfile=suggested,
            filetypes=[("PNG 图片", "*.png"), ("JPEG 图片", "*.jpg")],
        )
        if path:
            try:
                self.annotated.save(path)
                messagebox.showinfo("保存成功", f"已保存至：\n{path}")
            except Exception as exc:
                messagebox.showerror("保存失败", str(exc))


if __name__ == "__main__":
    BoxTool().mainloop()
