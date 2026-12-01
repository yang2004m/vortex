"""Render the proposed architecture and curriculum, never load image/model data."""
from __future__ import annotations

import hashlib
import html
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FONT = Path("C:/Windows/Fonts/msyh.ttc")
BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")
SCALE = 2


class Canvas:
    def __init__(self, width, height, title, subtitle):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width * SCALE, height * SCALE), "#ffffff")
        self.draw = ImageDraw.Draw(self.image)
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
        self.text_checks = []
        self.text(width / 2, 47, title, size=35, bold=True)
        self.text(width / 2, 92, subtitle, size=20, color="#617286")

    def text(self, cx, cy, value, size=25, color="#20334a", bold=False, width=None):
        lines = value.split("\n")
        font = ImageFont.truetype(str(BOLD if bold else FONT), round(size * SCALE))
        line_h = size * 1.5
        for i, line in enumerate(lines):
            text_width = font.getlength(line) / SCALE
            if width is not None and text_width > width:
                raise ValueError(f"Text overflow: {line} ({text_width:.1f}>{width})")
            self.text_checks.append({"text": line, "width": round(text_width, 2), "limit": width})
            y = cy + (i - (len(lines) - 1) / 2) * line_h
            self.draw.text((cx * SCALE, y * SCALE), line, fill=color, font=font, anchor="mm")
            weight = "700" if bold else "400"
            self.parts.append(f'<text x="{cx}" y="{y}" text-anchor="middle" dominant-baseline="central" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(line)}</text>')

    def box(self, x, y, w, h, label, fill="#edf4ff", stroke="#6686ad", size=25, bold=False):
        self.draw.rounded_rectangle(tuple(v * SCALE for v in (x, y, x + w, y + h)), radius=17 * SCALE, fill=fill, outline=stroke, width=2 * SCALE)
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="17" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        self.text(x + w / 2, y + h / 2, label, size=size, bold=bold, width=w - 28)

    def diamond(self, cx, cy, rx, ry, label):
        pts = [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]
        self.draw.polygon([(x * SCALE, y * SCALE) for x, y in pts], fill="#fff5e8")
        self.draw.line([(x * SCALE, y * SCALE) for x, y in pts + [pts[0]]], fill="#b18a51", width=2 * SCALE, joint="curve")
        points = " ".join(f"{x},{y}" for x, y in pts)
        self.parts.append(f'<polygon points="{points}" fill="#fff5e8" stroke="#b18a51" stroke-width="2"/>')
        self.text(cx, cy, label, size=25, width=rx * 1.45)

    def arrow(self, points, color="#405269", dash=None, width=3):
        for start, end in zip(points, points[1:]):
            x1, y1 = start
            x2, y2 = end
            distance = math.hypot(x2 - x1, y2 - y1)
            if not distance:
                continue
            if dash:
                on, off = dash
                position = 0
                while position < distance:
                    a, b = position / distance, min(position + on, distance) / distance
                    self.draw.line([(SCALE * (x1 + (x2 - x1) * a), SCALE * (y1 + (y2 - y1) * a)), (SCALE * (x1 + (x2 - x1) * b), SCALE * (y1 + (y2 - y1) * b))], fill=color, width=width * SCALE)
                    position += on + off
            else:
                self.draw.line([(x1 * SCALE, y1 * SCALE), (x2 * SCALE, y2 * SCALE)], fill=color, width=width * SCALE)
        a, b = points[-2], points[-1]
        angle = math.atan2(b[1] - a[1], b[0] - a[0])
        tip = [b, (b[0] - 13 * math.cos(angle) + 6 * math.sin(angle), b[1] - 13 * math.sin(angle) - 6 * math.cos(angle)), (b[0] - 13 * math.cos(angle) - 6 * math.sin(angle), b[1] - 13 * math.sin(angle) + 6 * math.cos(angle))]
        self.draw.polygon([(x * SCALE, y * SCALE) for x, y in tip], fill=color)
        ds = f' stroke-dasharray="{dash[0]} {dash[1]}"' if dash else ""
        self.parts.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="{width}"{ds}/>' )
        self.parts.append(f'<polygon points="{" ".join(f"{x},{y}" for x, y in tip)}" fill="{color}"/>')

    def save(self, name):
        png = OUT / f"{name}.png"
        svg = OUT / f"{name}.svg"
        self.image.save(png, dpi=(300, 300))
        svg.write_text("\n".join(self.parts + ["</svg>"]), encoding="utf-8")
        return {"name": name, "png": png.name, "svg": svg.name, "pixels": self.image.size, "dpi": 300, "text_width_checks": "PASS", "checked_text_lines": len(self.text_checks), "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (png, svg)}}


def architecture():
    c = Canvas(1280, 1170, "两阶段教师学生接力：几何知识 → 极光定位", "训练架构设计 · v3 · 最终部署仅使用学生S2")
    c.box(340, 130, 600, 90, "合成S形与螺旋数据\n自动框、中心线与形态真值", fill="#eaf7f2", stroke="#579483", size=26)
    c.box(340, 270, 600, 95, "几何教师 T1\n先用合成真值训练并独立验收", size=26)
    c.box(340, 425, 600, 100, "第一阶段学生 S1\n合成真值监督＋几何蒸馏，渐进训练", size=25)
    c.box(340, 590, 600, 75, "阶段验收后：冻结S1快照，作为教师T2", fill="#eef1f7", stroke="#7c879c", size=25)
    c.box(340, 770, 600, 120, "第二阶段学生 S2：独立可训练模型\n视觉特征＋形态辅助＋局部定位\n真实图像级任务，累计扩容", size=25)
    c.box(20, 780, 285, 100, "合成真值回放\n几何监督与知识保持", fill="#eaf7f2", stroke="#579483", size=23)
    c.box(975, 780, 285, 100, "真实训练图\n仅使用图像级标签", fill="#fff5e8", stroke="#b18a51", size=23)
    c.box(340, 1010, 600, 80, "目标框＋目标分数\n允许多实例或空输出", fill="#eaf7f2", stroke="#579483", size=26)
    c.arrow([(640, 220), (640, 270)])
    c.text(800, 244, "合成监督", size=21)
    c.arrow([(340, 175), (220, 175), (220, 475), (340, 475)])
    c.text(119, 328, "合成真值\n直接监督S1", size=22)
    c.arrow([(640, 365), (640, 425)], color="#2163a8", dash=(10, 6))
    c.text(815, 395, "蒸馏：教师停止梯度", size=21)
    c.arrow([(640, 525), (640, 590)])
    c.text(802, 557, "验收与封存", size=21)
    c.arrow([(640, 665), (640, 770)], color="#2163a8", dash=(10, 6))
    c.text(460, 713, "T2几何指导\n教师停止梯度", size=21)
    c.arrow([(940, 475), (1265, 475), (1265, 725), (800, 725), (800, 770)], color="#7f8998", dash=(3, 7))
    c.text(1096, 600, "继承S1权重\n建立独立参数副本", size=22)
    c.arrow([(305, 830), (340, 830)])
    c.arrow([(975, 830), (940, 830)])
    c.arrow([(640, 890), (640, 1010)])
    c.text(822, 951, "推理只运行S2", size=22)
    c.text(640, 1134, "实线：数据/真值/输出　蓝虚线：教师指导　灰点线：权重继承", size=20)
    return c.save("整体架构")


def curriculum():
    c = Canvas(1280, 1270, "渐进训练：小规模起步，验证后累计扩容", "两阶段共用控制逻辑 · 固定开发规则与阶段预算")
    c.box(280, 130, 700, 90, "按事件 / 父图 / 近重复分组\n固定训练、开发和封存测试来源", fill="#eef1f7", stroke="#7c879c", size=26)
    c.box(280, 280, 700, 100, "选择小规模训练池\n登记阶段门槛、检查频次和最大更新预算", size=25)
    c.box(280, 450, 700, 110, "继承当前权重训练\n混合当前数据与旧样本回放\n教师指导按对应阶段执行", size=25)
    c.diamond(630, 720, 220, 85, "开发规则通过\n且旧能力保留？")
    c.box(20, 650, 350, 150, "未过关\n预算内继续当前阶段\n达到上限：暂停扩容分析", fill="#fff5e8", stroke="#b18a51", size=22)
    c.diamond(630, 970, 220, 70, "已覆盖全部\n计划训练池？")
    c.box(960, 910, 300, 120, "累计加入新训练数据\n继承权重＋回放旧样本\n开发/测试来源保持固定", fill="#eaf7f2", stroke="#579483", size=20)
    c.box(280, 1110, 700, 90, "冻结最终权重与后处理\n此时才开启封存定位测试", fill="#eaf7f2", stroke="#579483", size=26)
    c.arrow([(630, 220), (630, 280)])
    c.arrow([(630, 380), (630, 450)])
    c.arrow([(630, 560), (630, 635)])
    c.arrow([(410, 720), (370, 720)])
    c.text(390, 680, "否", size=22)
    c.arrow([(195, 650), (195, 505), (280, 505)])
    c.text(130, 592, "仅预算内", size=20)
    c.arrow([(630, 805), (630, 900)])
    c.text(730, 850, "是", size=23)
    c.arrow([(850, 970), (960, 970)])
    c.text(903, 936, "否", size=22)
    c.arrow([(1110, 910), (1110, 505), (980, 505)])
    c.text(1160, 714, "下一阶段", size=21)
    c.arrow([(630, 1040), (630, 1110)])
    c.text(730, 1073, "是", size=23)
    c.text(640, 1235, "合成关卡用自动真框；真实关卡按固定开发监督；测试不参与扩容。", size=20)
    return c.save("渐进训练流程")


if __name__ == "__main__":
    reports = [architecture(), curriculum()]
    doc = (ROOT / "方案汇总.md").read_text(encoding="utf-8")
    mermaid = re.findall(r"```mermaid\n(.*?)```", doc, flags=re.S)
    for name, source in zip(("整体架构", "渐进训练流程"), mermaid):
        (OUT / f"{name}.mmd").write_text(source.strip() + "\n", encoding="utf-8")
    audit = {"purpose": "proposed methodology, no measured model results", "natural_language_output_branch": False, "model_or_data_loaded": False, "figures": reports, "mermaid_source_count": len(mermaid), "visual_review": "pending actual image inspection", "document_sha256": hashlib.sha256((ROOT / "方案汇总.md").read_bytes()).hexdigest()}
    (ROOT / "图表检查记录.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"figures": [{"name": r["name"], "pixels": r["pixels"]} for r in reports], "text_width_checks": "PASS", "mermaid_source_count": len(mermaid)}, ensure_ascii=False, indent=2))
