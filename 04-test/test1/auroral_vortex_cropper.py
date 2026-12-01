import argparse
import hashlib
import io
import json
import math
import os
import re
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk


Box = tuple[int, int, int, int]
HERE = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SourceFrame:
    path: Path
    data: bytes
    pixels: Image.Image
    sha256: str

    @classmethod
    def read(cls, path: Path):
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            pixels = image.copy()
        return cls(path, data, pixels, hashlib.sha256(data).hexdigest())

    def sample_dir(self, output: Path) -> Path:
        return output / f"{self.path.stem}_{self.sha256[:12]}"


@dataclass
class PreviewBounds:
    left: int
    top: int
    width: int
    height: int

    def contains(self, point: tuple[int, int]) -> bool:
        return (self.left <= point[0] <= self.left + self.width
                and self.top <= point[1] <= self.top + self.height)

    def to_box(self, start: tuple[int, int], end: tuple[int, int],
               size: tuple[int, int]) -> Box | None:
        left, right = sorted((start[0], end[0]))
        top, bottom = sorted((start[1], end[1]))
        left = max(left, self.left) - self.left
        top = max(top, self.top) - self.top
        right = min(right, self.left + self.width) - self.left
        bottom = min(bottom, self.top + self.height) - self.top
        if right - left < 2 or bottom - top < 2:
            return None
        width, height = size
        return (max(0, math.floor(left * width / self.width)),
                max(0, math.floor(top * height / self.height)),
                min(width, math.ceil(right * width / self.width)),
                min(height, math.ceil(bottom * height / self.height)))


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def crop_name(box: Box) -> str:
    return "vortex_" + "_".join(map(str, box)) + ".png"


def validate_boxes(boxes: list[Box], size: tuple[int, int]):
    width, height = size
    for box in boxes:
        if len(box) != 4 or any(type(value) is not int for value in box):
            raise ValueError("区域坐标必须是四个整数。")
        left, top, right, bottom = box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("区域超出原图或没有面积。")


def load_boxes(frame: SourceFrame, output: Path) -> list[Box]:
    record = load_annotation(frame, output)
    return [tuple(region["bbox_xyxy_px"]) for region in record["regions"]] if record else []


def load_annotation(frame: SourceFrame, output: Path) -> dict | None:
    path = frame.sample_dir(output) / "annotation.json"
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["source_sha256"] != frame.sha256
                or (record["width"], record["height"]) != frame.pixels.size):
            raise ValueError("记录与原图不匹配。")
        boxes = [tuple(region["bbox_xyxy_px"]) for region in record["regions"]]
        validate_boxes(boxes, frame.pixels.size)
        return record
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"无法读取标注 {path}：{exc}") from exc


def save_sample(frame: SourceFrame, boxes: list[Box], output: Path,
                classification: str | None = None) -> Path:
    classification = classification or ("auroral_vortex" if boxes else None)
    if classification not in {"auroral_vortex", "non_vortex"}:
        raise ValueError("空框图请用 N 明确标记为非涡旋。")
    if (classification == "non_vortex") != (not boxes):
        raise ValueError("涡旋图需要至少一个框，非涡旋图的框应为空。")
    validate_boxes(boxes, frame.pixels.size)
    old_boxes = load_boxes(frame, output)
    sample = frame.sample_dir(output)
    crops = sample / "regions"
    crops.mkdir(parents=True, exist_ok=True)
    original = sample / f"original{frame.path.suffix.lower()}"
    if not original.exists():
        atomic_write(original, frame.data)
    elif original.read_bytes() != frame.data:
        raise ValueError(f"已有原图副本与输入不一致，未覆盖：{original}")

    regions = []
    for box in boxes:
        crop = frame.pixels.crop(box)
        if crop.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16"}:
            crop = crop.convert("RGB")
        crop.info.pop("exif", None)
        crop.info.pop("Raw profile type exif", None)
        name = crop_name(box)
        with io.BytesIO() as buffer:
            crop.save(buffer, format="PNG")
            atomic_write(crops / name, buffer.getvalue())
        regions.append({"label": "auroral_vortex", "bbox_xyxy_px": list(box),
                        "crop_path": f"regions/{name}"})

    width, height = frame.pixels.size
    record = {"schema_version": 2, "image_id": sample.name, "source_filename": frame.path.name,
              "source_sha256": frame.sha256, "original_path": original.name, "width": width,
              "height": height, "coordinate_system": "original_xyxy_half_open", "regions": regions,
              "classification": classification, "complete": True, "annotation_source": "user_manual"}
    atomic_write(sample / "annotation.json", (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    for old_box in set(old_boxes).difference(boxes):
        (crops / crop_name(old_box)).unlink(missing_ok=True)
    return sample


HELP = """鼠标左键拖动     新建矩形框，一张图可画多个框
单击已有框       选中该框，左侧显示原像素裁剪预览
Delete / Backspace 删除选中的框
Ctrl+Z / Ctrl+Y   撤销 / 重做
Ctrl+Shift+X      清空当前图的框
Esc              取消正在画的框或取消选择

Ctrl+S           保存当前图并裁剪
Enter            保存、裁剪并进入下一张
N                明确标为非涡旋并进入下一张
Space            跳到下一张，保留未完成状态
← / →            上一张 / 下一张
PageUp / PageDown 上一张 / 下一张
J                跳到下一张未完成图

鼠标滚轮 / + / - 放大 / 缩小，鼠标位置作为缩放中心
鼠标右键或中键拖动 平移
F                恢复适应窗口
Ctrl+F           搜索文件名
Ctrl+O           打开图像文件夹
F1               查看快捷键

输入文字时，N、J、F、Space 等按键用于输入。
完成一张图里的所有框后按 Enter。没有涡旋时按 N。
跳过的图仍列入未完成，已有手工标注可用 J 跳过。
"""


def image_order(path: Path):
    match = re.search(r"N(\d{8}G\d{6})", path.stem)
    prefix = path.stem.split("_", 1)[0] if "_" in path.stem else ""
    return (match.group(1) if match else path.name.casefold(),
            {"": 0, "c": 1, "h": 2, "m": 3, "r": 4}.get(prefix, 5),
            path.name.casefold())


class Cropper:
    def __init__(self, root: tk.Tk, output: Path):
        self.root = root
        self.output = output
        self.folder = HERE
        self.files: list[Path] = []
        self.visible: list[Path] = []
        self.frame: SourceFrame | None = None
        self.boxes: list[Box] = []
        self.saved: list[Box] = []
        self.verdict = None
        self.saved_verdict = None
        self.selected = None
        self.bounds: PreviewBounds | None = None
        self.start = None
        self.pan_start = None
        self.zoom = 1.
        self.pan = (0., 0.)
        self.undo_stack = []
        self.redo_stack = []
        self.reviewed = {}
        self.photo = None
        self.crop_photo = None
        self.resize_job = None
        self.query = tk.StringVar()
        self.only_pending = tk.BooleanVar()
        self.status = tk.StringVar()
        self.progress = tk.StringVar()
        self.region_info = tk.StringVar(value="单击一个框，可预览裁图。")
        self.sessions = self.read_sessions()

        root.title("涡旋极光手工标注与裁剪")
        root.geometry("1280x900")
        root.minsize(1000, 700)
        toolbar = ttk.Frame(root, padding=(8, 8, 8, 3))
        toolbar.pack(fill="x")
        for label, command in (
            ("打开文件夹  Ctrl+O", self.choose_folder),
            ("上一张  ←", lambda: self.step(-1)),
            ("下一张  →", lambda: self.step(1)),
            ("下一张未完成  J", self.next_pending),
            ("保存裁图  Ctrl+S", self.save),
            ("保存并下一张  Enter", self.save_next),
            ("非涡旋并下一张  N", self.negative_next),
        ):
            ttk.Button(toolbar, text=label, command=command).pack(side="left", padx=(0, 5))
        editing = ttk.Frame(root, padding=(8, 3, 8, 7))
        editing.pack(fill="x")
        for label, command in (
            ("撤销  Ctrl+Z", self.undo), ("重做  Ctrl+Y", self.redo),
            ("删除所选  Del", self.delete_selected), ("清空  Ctrl+Shift+X", self.clear),
            ("缩小  -", lambda: self.change_zoom(.8)),
            ("适应窗口  F", self.fit),
            ("放大  +", lambda: self.change_zoom(1.25)),
            ("打开输出目录", self.open_output), ("快捷键  F1", self.help),
        ):
            ttk.Button(editing, text=label, command=command).pack(side="left", padx=(0, 5))

        content = ttk.Frame(root, padding=(8, 0, 8, 0))
        content.pack(fill="both", expand=True)
        sidebar = ttk.Frame(content, width=292)
        sidebar.pack(side="left", fill="y", padx=(0, 8))
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="文件名搜索  Ctrl+F").pack(anchor="w")
        self.search = ttk.Entry(sidebar, textvariable=self.query)
        self.search.pack(fill="x", pady=(3, 5))
        ttk.Checkbutton(sidebar, text="只看未完成的图", variable=self.only_pending,
                        command=self.filter_files).pack(anchor="w")
        ttk.Label(sidebar, textvariable=self.progress, wraplength=286).pack(fill="x", pady=(4, 5))
        panel = ttk.Frame(sidebar)
        panel.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(panel)
        self.file_list = tk.Listbox(panel, exportselection=False, yscrollcommand=scrollbar.set,
                                    font=("Consolas", 10))
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        scrollbar.configure(command=self.file_list.yview)
        self.file_list.bind("<<ListboxSelect>>", self.select_file)
        ttk.Label(sidebar, text="当前图的涡旋框").pack(anchor="w", pady=(7, 2))
        self.region_list = tk.Listbox(sidebar, height=4, exportselection=False)
        self.region_list.pack(fill="x")
        self.region_list.bind("<<ListboxSelect>>", self.select_region)
        ttk.Label(sidebar, textvariable=self.region_info, wraplength=286).pack(fill="x", pady=(4, 2))
        self.crop_preview = tk.Label(sidebar, background="#151922", height=1)
        self.crop_preview.pack(fill="x", pady=(0, 4))
        self.canvas = tk.Canvas(content, background="#151922", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", self.resize)
        self.canvas.bind("<ButtonPress-1>", self.begin_box)
        self.canvas.bind("<B1-Motion>", self.drag_box)
        self.canvas.bind("<ButtonRelease-1>", self.end_box)
        self.canvas.bind("<MouseWheel>", self.wheel)
        for button in (2, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self.begin_pan)
            self.canvas.bind(f"<B{button}-Motion>", self.drag_pan)
            self.canvas.bind(f"<ButtonRelease-{button}>", self.end_pan)
        ttk.Label(root, textvariable=self.status, padding=(8, 6)).pack(fill="x")
        ttk.Label(root, text="左键画框 · 滚轮缩放 · 右键拖动平移 · Enter 保存全部框并下一张 · N 非涡旋",
                  padding=(8, 0, 8, 3)).pack(fill="x")
        ttk.Label(root, text=f"裁图输出  {output}", padding=(8, 0, 8, 7)).pack(fill="x")
        self.query.trace_add("write", lambda *_: self.filter_files())
        self.bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def read_sessions(self):
        path = self.output / "_cropper_progress.json"
        if not path.is_file():
            return {}
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record.get("folders"), dict):
                raise ValueError("缺少有效的 folders 进度字段。")
            return record["folders"]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            messagebox.showwarning("进度文件无法读取", f"{exc}\n将从已有 annotation.json 恢复已完成记录。", parent=self.root)
            return {}

    def remember(self):
        if not self.frame:
            return
        state = {"last_filename": self.frame.path.name}
        if self.dirty:
            state["draft"] = {"filename": self.frame.path.name, "sha256": self.frame.sha256,
                              "boxes": [list(box) for box in self.boxes], "classification": self.verdict}
        self.sessions[str(self.folder.resolve()).casefold()] = state
        record = {"schema_version": 1, "folders": self.sessions}
        try:
            atomic_write(self.output / "_cropper_progress.json",
                         (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        except OSError as exc:
            self.status.set(f"当前画面可继续操作，但进度写入失败  {exc}")

    @property
    def dirty(self):
        return self.boxes != self.saved or self.verdict != self.saved_verdict

    @staticmethod
    def typing(event):
        return event.widget.winfo_class() in {"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"}

    def bind_keys(self):
        commands = {
            "<Control-s>": self.save, "<Control-o>": self.choose_folder,
            "<Control-f>": self.focus_search, "<F1>": self.help,
            "<Return>": self.save_next, "<KP_Enter>": self.save_next,
            "<Control-z>": self.undo, "<Control-y>": self.redo,
            "<Control-Shift-X>": self.clear, "<Delete>": self.delete_selected,
            "<BackSpace>": self.delete_selected, "<Escape>": self.cancel,
            "<KeyPress-n>": self.negative_next, "<KeyPress-N>": self.negative_next,
            "<KeyPress-j>": self.next_pending, "<KeyPress-J>": self.next_pending,
            "<KeyPress-f>": self.fit, "<KeyPress-F>": self.fit,
            "<space>": lambda: self.step(1),
            "<plus>": lambda: self.change_zoom(1.25),
            "<equal>": lambda: self.change_zoom(1.25),
            "<minus>": lambda: self.change_zoom(.8),
            "<KP_Add>": lambda: self.change_zoom(1.25),
            "<KP_Subtract>": lambda: self.change_zoom(.8),
        }
        for sequence, action in commands.items():
            editing_text = sequence not in {"<Control-s>", "<Control-o>", "<Control-f>", "<F1>", "<Escape>"}
            self.root.bind(sequence, lambda event, fn=action, guard=editing_text: self.key_action(event, fn, guard))
        for sequence, delta in (("<Left>", -1), ("<Right>", 1), ("<Up>", -1), ("<Down>", 1),
                                ("<Prior>", -1), ("<Next>", 1)):
            callback = lambda event, offset=delta: self.key_action(event, lambda: self.step(offset))
            self.root.bind(sequence, callback)
            self.file_list.bind(sequence, callback)
        self.region_list.bind("<Delete>", lambda event: self.key_action(event, self.delete_selected))

    def key_action(self, event, action, guard=True):
        if guard and self.typing(event):
            return
        action()
        return "break"

    def help(self):
        messagebox.showinfo("快捷键与操作", HELP, parent=self.root)

    def focus_search(self):
        self.search.focus_set()
        self.search.selection_range(0, tk.END)

    def open_output(self):
        try:
            self.output.mkdir(parents=True, exist_ok=True)
            os.startfile(self.output)
        except OSError as exc:
            messagebox.showerror("无法打开输出目录", str(exc), parent=self.root)

    def confirm_leave(self):
        if not self.dirty:
            return True
        choice = messagebox.askyesnocancel("当前图有未保存修改", "保存全部框并裁剪后继续？\n选「否」会丢弃本图本次修改。",
                                           parent=self.root)
        if choice is True:
            return self.save()
        if choice is False:
            self.boxes = self.saved.copy()
            self.verdict = self.saved_verdict
            self.selected = None
            self.redraw()
            self.remember()
            return True
        return False

    def close(self):
        if self.confirm_leave():
            self.remember()
            if self.resize_job:
                self.root.after_cancel(self.resize_job)
            self.root.destroy()

    def choose_folder(self):
        folder = filedialog.askdirectory(initialdir=self.folder, parent=self.root)
        if folder and self.confirm_leave():
            self.open_folder(Path(folder))

    def scan_reviewed(self):
        self.reviewed = {}
        sources = {p.name: p for p in self.files}
        self.output.mkdir(parents=True, exist_ok=True)
        for path in self.output.glob("*/annotation.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                source = sources.get(record["source_filename"])
                if not source or record.get("complete", True) is not True:
                    continue
                frame = SourceFrame.read(source)
                if frame.sample_dir(self.output) != path.parent:
                    continue
                annotation = load_annotation(frame, self.output)
                if annotation:
                    self.reviewed[source.name] = "auroral_vortex" if annotation["regions"] else "non_vortex"
            except (OSError, KeyError, TypeError, ValueError, Image.DecompressionBombError):
                continue

    def open_folder(self, folder):
        folder = folder.resolve()
        try:
            files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                           key=image_order)
            if not files:
                raise ValueError("此目录没有 JPG、PNG 或 BMP 图像。")
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法打开图像目录", str(exc), parent=self.root)
            return
        self.folder, self.files = folder.resolve(), files
        self.frame, self.boxes, self.saved = None, [], []
        self.verdict = self.saved_verdict = None
        self.selected = self.start = None
        self.scan_reviewed()
        self.query.set("")
        self.filter_files()
        session = self.sessions.get(str(self.folder).casefold(), {})
        by_name = {p.name: p for p in files}
        target = by_name.get(session.get("last_filename"))
        target = target or next((p for p in files if p.name not in self.reviewed), files[0])
        if self.load_frame(target):
            draft = session.get("draft")
            if isinstance(draft, dict) and draft.get("filename") == target.name and draft.get("sha256") == self.frame.sha256:
                try:
                    restored = [tuple(box) for box in draft["boxes"]]
                    validate_boxes(restored, self.frame.pixels.size)
                    self.boxes = restored
                    self.verdict = ("auroral_vortex" if restored else
                                    "non_vortex" if draft.get("classification") == "non_vortex" else None)
                    self.selected = len(restored)-1 if restored else None
                    self.redraw()
                    self.update_regions()
                    self.status.set("已恢复上次未保存的框选草稿。按 Ctrl+S 保存裁图。")
                except (KeyError, TypeError, ValueError):
                    pass
            self.remember()
        self.sync_selection()

    def filter_files(self):
        query = self.query.get().strip().casefold()
        self.visible = [p for p in self.files if query in p.name.casefold()
                        and (not self.only_pending.get() or p.name not in self.reviewed)]
        self.file_list.delete(0, tk.END)
        for path in self.visible:
            state = self.reviewed.get(path.name)
            prefix = "✓ " if state == "auroral_vortex" else "○ " if state == "non_vortex" else "  "
            self.file_list.insert(tk.END, prefix+path.name)
        self.sync_selection()
        self.refresh_status()

    def sync_selection(self):
        self.file_list.selection_clear(0, tk.END)
        if self.frame and self.frame.path in self.visible:
            index = self.visible.index(self.frame.path)
            self.file_list.selection_set(index)
            self.file_list.see(index)

    def select_file(self, _event):
        indices = self.file_list.curselection()
        if indices:
            self.navigate(self.visible[indices[0]])

    def navigate(self, path):
        if not self.frame or path != self.frame.path:
            if not self.confirm_leave():
                self.sync_selection()
                return False
            if not self.load_frame(path):
                return False
        self.sync_selection()
        return True

    def step(self, delta):
        if not self.visible:
            return
        if self.frame and self.frame.path in self.visible:
            index = self.visible.index(self.frame.path)+delta
        elif self.frame:
            preceding = [p for p in self.visible if image_order(p) < image_order(self.frame.path)]
            index = len(preceding) if delta > 0 else len(preceding)-1
        else:
            index = 0
        if 0 <= index < len(self.visible):
            self.navigate(self.visible[index])
        else:
            self.status.set("已到当前筛选列表的末尾。" if delta > 0 else "已到当前筛选列表的开头。")

    def next_pending(self):
        available = [p for p in self.visible if p.name not in self.reviewed]
        if not available:
            self.status.set("当前筛选范围内已全部完成。可清除筛选查看其他图像。")
            return
        later = [p for p in available if not self.frame or image_order(p) > image_order(self.frame.path)]
        self.navigate(later[0] if later else available[0])

    def load_frame(self, path):
        try:
            frame = SourceFrame.read(path)
            record = load_annotation(frame, self.output)
            boxes = [tuple(r["bbox_xyxy_px"]) for r in record["regions"]] if record else []
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror("无法打开图像", str(exc), parent=self.root)
            return False
        self.frame, self.boxes, self.saved = frame, boxes, boxes.copy()
        self.verdict = ("auroral_vortex" if boxes else "non_vortex") if record else None
        self.saved_verdict = self.verdict
        self.selected = len(boxes)-1 if boxes else None
        self.start = self.pan_start = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.zoom, self.pan = 1., (0., 0.)
        self.redraw()
        self.update_regions()
        self.refresh_status()
        self.remember()
        return True

    def resize(self, _event):
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(70, self.finish_resize)

    def finish_resize(self):
        self.resize_job = None
        self.start = None
        self.redraw()

    def redraw(self):
        self.canvas.delete("all")
        if not self.frame:
            self.bounds = None
            return
        image = self.frame.pixels
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        fit = min(max(1, width-16)/image.width, max(1, height-16)/image.height)
        scale = min(8., max(.1, fit*self.zoom))
        dw, dh = max(1, round(image.width*scale)), max(1, round(image.height*scale))
        left = round((width-dw)/2+self.pan[0])
        top = round((height-dh)/2+self.pan[1])
        self.bounds = PreviewBounds(left, top, dw, dh)
        # Render only the visible viewport, keeping large zoom levels responsive.
        x1, y1 = max(0, -left), max(0, -top)
        x2, y2 = min(dw, width-left), min(dh, height-top)
        if x2 > x1 and y2 > y1:
            source_box = (x1*image.width/dw, y1*image.height/dh,
                          x2*image.width/dw, y2*image.height/dh)
            preview = image.convert("RGB").resize((x2-x1, y2-y1), Image.Resampling.BILINEAR, box=source_box)
            self.photo = ImageTk.PhotoImage(preview, master=self.root)
            self.canvas.create_image(left+x1, top+y1, image=self.photo, anchor="nw")
        self.draw_boxes()

    def draw_boxes(self):
        self.canvas.delete("box")
        if not self.frame or not self.bounds:
            return
        b = self.bounds
        sx, sy = b.width/self.frame.pixels.width, b.height/self.frame.pixels.height
        for index, (left, top, right, bottom) in enumerate(self.boxes):
            x1, y1, x2, y2 = b.left+left*sx, b.top+top*sy, b.left+right*sx, b.top+bottom*sy
            color = "#ffd466" if index == self.selected else "#59f1b5"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2, tags="box")
            self.canvas.create_text(x1+4, y1+3, text=str(index+1), fill=color, anchor="nw",
                                    font=("TkDefaultFont", 11, "bold"), tags="box")

    def begin_box(self, event):
        if self.bounds and self.bounds.contains((event.x, event.y)):
            self.start = (event.x, event.y)
            self.canvas.focus_set()

    def drag_box(self, event):
        self.canvas.delete("draft")
        if self.start and self.bounds:
            b = self.bounds
            x = min(max(event.x, b.left), b.left+b.width)
            y = min(max(event.y, b.top), b.top+b.height)
            self.canvas.create_rectangle(*self.start, x, y, outline="#ffd466", width=2,
                                         dash=(4, 3), tags="draft")

    def end_box(self, event):
        self.canvas.delete("draft")
        if not self.start or not self.bounds or not self.frame:
            return
        distance = math.hypot(event.x-self.start[0], event.y-self.start[1])
        if distance < 4:
            self.pick_box(event.x, event.y)
        else:
            box = self.bounds.to_box(self.start, (event.x, event.y), self.frame.pixels.size)
            if box and box not in self.boxes:
                self.checkpoint()
                self.boxes.append(box)
                self.verdict = "auroral_vortex"
                self.selected = len(self.boxes)-1
                self.changed()
        self.start = None

    def pick_box(self, x, y):
        b = self.bounds
        px = (x-b.left)*self.frame.pixels.width/b.width
        py = (y-b.top)*self.frame.pixels.height/b.height
        self.selected = next((i for i in reversed(range(len(self.boxes)))
                              if self.boxes[i][0] <= px < self.boxes[i][2]
                              and self.boxes[i][1] <= py < self.boxes[i][3]), None)
        self.draw_boxes()
        self.update_regions()

    def select_region(self, _event):
        indices = self.region_list.curselection()
        if indices:
            self.selected = indices[0]
            self.draw_boxes()
            self.update_preview()

    def update_regions(self):
        self.region_list.delete(0, tk.END)
        for i, (a, b, c, d) in enumerate(self.boxes, 1):
            self.region_list.insert(tk.END, f"{i}   [{a}, {b}, {c}, {d}]   {c-a}×{d-b}")
        if self.selected is not None and self.selected < len(self.boxes):
            self.region_list.selection_set(self.selected)
            self.region_list.see(self.selected)
        self.update_preview()

    def update_preview(self):
        self.crop_preview.configure(image="", height=1)
        self.crop_photo = None
        if self.frame and self.selected is not None and self.selected < len(self.boxes):
            a, b, c, d = self.boxes[self.selected]
            self.region_info.set(f"框 {self.selected+1}  原图尺寸 {c-a}×{d-b} 像素")
            crop = self.frame.pixels.crop((a, b, c, d)).convert("RGB")
            scale = min(280/crop.width, 140/crop.height, 4.)
            crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))),
                               Image.Resampling.NEAREST)
            self.crop_photo = ImageTk.PhotoImage(crop, master=self.root)
            self.crop_preview.configure(image=self.crop_photo, height=0)
        else:
            self.region_info.set("单击一个框，可预览裁图。")

    def checkpoint(self):
        self.undo_stack.append((self.boxes.copy(), self.verdict, self.selected))
        self.redo_stack.clear()

    def changed(self):
        self.draw_boxes()
        self.update_regions()
        self.refresh_status()
        self.remember()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append((self.boxes.copy(), self.verdict, self.selected))
            self.boxes, self.verdict, self.selected = self.undo_stack.pop()
            self.changed()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append((self.boxes.copy(), self.verdict, self.selected))
            self.boxes, self.verdict, self.selected = self.redo_stack.pop()
            self.changed()

    def delete_selected(self):
        if self.selected is not None and self.selected < len(self.boxes):
            self.checkpoint()
            self.boxes.pop(self.selected)
            self.selected = min(self.selected, len(self.boxes)-1) if self.boxes else None
            self.verdict = "auroral_vortex" if self.boxes else None
            self.changed()

    def clear(self):
        if self.boxes:
            self.checkpoint()
            self.boxes = []
            self.selected = None
            self.verdict = None
            self.changed()

    def cancel(self):
        self.start = None
        self.selected = None
        self.canvas.delete("draft")
        self.draw_boxes()
        self.update_regions()
        if self.root.focus_get() is self.search:
            self.query.set("")
        self.canvas.focus_set()

    def wheel(self, event):
        self.change_zoom(1.2 if event.delta > 0 else 1/1.2, event.x, event.y)
        return "break"

    def change_zoom(self, factor, x=None, y=None):
        if not self.frame or not self.bounds:
            return
        b = self.bounds
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        x = width/2 if x is None else x
        y = height/2 if y is None else y
        fit = min(max(1, width-16)/self.frame.pixels.width, max(1, height-16)/self.frame.pixels.height)
        zoom = min(8./fit, max(.25, self.zoom*factor))
        scale = min(8., max(.1, fit*zoom))
        dw, dh = round(self.frame.pixels.width*scale), round(self.frame.pixels.height*scale)
        left = x-(x-b.left)*dw/b.width
        top = y-(y-b.top)*dh/b.height
        self.pan = (left-(width-dw)/2, top-(height-dh)/2)
        self.zoom = zoom
        self.start = None
        self.redraw()
        self.refresh_status()

    def fit(self):
        self.zoom, self.pan = 1., (0., 0.)
        self.start = None
        self.redraw()
        self.refresh_status()

    def begin_pan(self, event):
        self.start = None
        self.pan_start = (event.x, event.y, self.pan)
        self.canvas.delete("draft")
        self.canvas.configure(cursor="fleur")

    def drag_pan(self, event):
        if self.pan_start:
            x, y, (px, py) = self.pan_start
            self.pan = (px+event.x-x, py+event.y-y)
            self.redraw()

    def end_pan(self, _event):
        self.pan_start = None
        self.canvas.configure(cursor="crosshair")

    def refresh_status(self):
        positives = sum(state == "auroral_vortex" for state in self.reviewed.values())
        negatives = sum(state == "non_vortex" for state in self.reviewed.values())
        self.progress.set(f"已完成 {positives+negatives}/{len(self.files)} 张 · 涡旋 {positives} · 非涡旋 {negatives}")
        if self.frame:
            state = "未保存修改" if self.dirty else "已完成" if self.verdict else "未完成"
            index = self.files.index(self.frame.path)+1
            self.status.set(f"{index}/{len(self.files)}  ·  {self.frame.path.name}  ·  {len(self.boxes)} 个涡旋框"
                            f"  ·  {state}  ·  当前筛选 {len(self.visible)} 张")

    def save(self):
        if not self.frame:
            return False
        if not self.boxes and self.verdict != "non_vortex":
            self.status.set("本图还没有框。有涡旋请先画框，没有涡旋请按 N。")
            return False
        try:
            save_sample(self.frame, self.boxes, self.output, self.verdict)
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存裁图失败", str(exc), parent=self.root)
            return False
        self.saved = self.boxes.copy()
        self.saved_verdict = self.verdict
        self.reviewed[self.frame.path.name] = self.verdict
        self.filter_files()
        self.remember()
        return True

    def save_next(self):
        if self.save():
            self.step(1)
            self.canvas.focus_set()

    def negative_next(self):
        if not self.frame:
            return
        if self.boxes and not messagebox.askyesno("确认标为非涡旋",
                "当前图有框。标为非涡旋会清空本图的框及已保存裁图，是否继续？", parent=self.root):
            return
        self.checkpoint()
        self.boxes = []
        self.selected = None
        self.verdict = "non_vortex"
        self.changed()
        if self.save():
            self.step(1)
            self.canvas.focus_set()


def main():
    parser = argparse.ArgumentParser(description="逐张手工框选全部涡旋，保存原图、无损裁图和标注进度。")
    parser.add_argument("--images", type=Path, default=HERE / "image", help="图像目录")
    parser.add_argument("--output", type=Path, default=HERE / "vortex_samples", help="输出目录")
    args = parser.parse_args()
    root = tk.Tk()
    app = Cropper(root, args.output.resolve())
    if args.images.is_dir():
        app.open_folder(args.images.resolve())
    root.mainloop()


if __name__ == "__main__":
    main()

