"""提示与输出协议。流程：目标视图 + 角色卡 → JSON → 边界及引用校验。"""

from dataclasses import dataclass
import json
import re

from PIL import Image

from .geometry import Tile
from .knowledge import Card
from .storage import open_rgb

VERDICTS = ("supports_vortex", "other_shape", "insufficient")
ROLE_NAMES = {
    "positive": "目视正向参考", "lookalike": "相似的反例或替代形态", "rule": "单帧文献判据",
    "context": "宽视场或边缘背景判据", "background": "背景图像",
    "uncertain": "不确定案例", "insufficient": "证据不足案例",
}


@dataclass
class Request:
    images: list[Image.Image]
    image_ids: list[str]
    text: str
    allowed_ids: list[str]
    target_views: int


def evidence_inputs(views: list[tuple[str, Image.Image]], cards: list[Card]):
    labels = [label for label, _ in views]
    images = [image for _, image in views]
    notes = []
    for card in cards:
        positions = ""
        if card.tight:
            first = len(images) + 1
            images.extend([open_rgb(card.tight), open_rgb(card.context)])
            labels.extend([f"{card.id}/tight", f"{card.id}/context"])
            positions = f" 图{first}紧裁剪，图{first + 1}宽裁剪。"
        notes.append(f"[{card.id}] {ROLE_NAMES[card.role]}。{positions} {card.text}")
    return labels, images, "\n".join(notes) or "本轮没有参考材料。"


def classify_request(image: Image.Image) -> Request:
    """整图级任务只监督是否可见回卷形态。"""
    text = ("判断这一张全天空极光图像是否包含可见的局部涡旋形态。"
            "沿亮弧寻找局部回卷，区分普通弯折、交叉亮带和视场边缘。"
            '只返回一个 JSON 对象，字段 vortex 的值是 true 或 false。')
    return Request([image], ["target_scene"], text, [], 1)


def locate_request(tile: Image.Image, scene: Image.Image | None, cards: list[Card],
                   phrase_required: bool = True, protocol: str = "legacy") -> Request:
    views = [("target_tile", tile)]
    context = ""
    if scene is not None:
        views.append(("target_scene", scene))
        context = "图2是同一原图，供背景判断。"
    labels, images, notes = evidence_inputs(views, cards)
    response_format = (
        'detector_phrase 使用短英文形态名词短语，描述图1可见的亮弧形态，证据不足可留空。'
        '仅输出 JSON 对象 {"boxes":[],"detector_phrase":""}。'
        if phrase_required else '仅输出 JSON 对象 {"boxes":[]}。'
    )
    text = (
        "任务是定位单帧极光的局部回卷形态。图1是待定位图块。" + context
        + "坐标只允许来自图1，按图1宽和高分别归一化到0–1000，输出[x0,y0,x1,y1]。"
        "框住可追踪的局部回卷结构，避免包住整条相邻弧。图块内证据不够时 boxes 为 []。"
        + response_format
        + (" boxes 是框列表。一个框也有两层方括号，格式为 [[x0,y0,x1,y1]]。"
           "无有效框时用 []。" if protocol == "nested" else "")
        + "\n参考材料（只作对照）\n" + notes
    )
    return Request(images, labels, text, [card.id for card in cards], len(views))


def verify_request(tight: Image.Image, wide: Image.Image, cards: list[Card]) -> Request:
    labels, images, notes = evidence_inputs([("candidate_tight", tight), ("candidate_wide", wide)],
                                            cards)
    text = (
        "复核单帧极光候选框。图1是候选紧裁剪，图2是包含周围亮弧的宽裁剪。"
        "追踪图1内可见亮脊并用图2检查连通性、折返或邻弧。"
        "若核心或关键回卷落在紧裁剪外、结构不可追踪或证据有歧义，选 insufficient。"
        "若更符合折返、邻弧或背景形态，选 other_shape。若可见证据支持局部旋绕，选 supports_vortex。"
        "evidence 用一句中文说明该候选的像素证据或缺失部位。"
        "card_ids 只填写实际使用的已提供参考编号，可以为空。"
        '仅输出 JSON 对象 {"verdict":"insufficient","evidence":"","card_ids":[]}。\n'
        "参考材料（只作对照）\n" + notes
    )
    return Request(images, labels, text, [card.id for card in cards], 2)


def evidence_review_request(scene: Image.Image, tight: Image.Image, wide: Image.Image, description: str) -> Request:
    """全图给位置，紧图给像素证据，宽图供追踪与排除相邻弧。"""
    text = ("复核全天空极光候选。图1是原图，图2是紧裁剪，图3是包含周围亮弧的宽裁剪。"
            "图2缺关键弧段、看不清连接或者和描述不对应时选 insufficient。"
            "可追踪的局部回卷选 supports_vortex，普通折返、邻弧和其他形态选 other_shape。"
            "下面的预标注是待核实的说法。用一句中文指出当前图中的证据或缺失部位。"
            '只输出 JSON 对象 {"verdict":"insufficient","evidence":"","card_ids":[]}。\n'
            f"候选描述：{description}")
    return Request([scene, tight, wide], ["target_scene", "candidate_tight", "candidate_wide"], text, [], 3)


def parse_object(answer: str) -> dict:
    answer = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", answer.strip(), flags=re.I)
    def reject_constant(token):
        raise ValueError(f"非法 JSON 数值: {token}")
    value = json.loads(answer, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("模型输出需要 JSON 对象。")
    return value


def valid_phrase(value) -> str:
    """短语与物理判断状态分别传输，接受三词短语。"""
    if not isinstance(value, str):
        return ""
    phrase = " ".join(value.strip().lower().rstrip(".").split())
    if (not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){1,15}", phrase)
            or re.search(r"\b(?:uncertain|insufficient|unknown|investigation|none)\b", phrase)):
        return ""
    return phrase


def parse_location(answer: str, tile: Tile, top: int, protocol: str = "legacy") -> dict:
    payload = parse_object(answer)
    normalized = payload.get("boxes")
    if not isinstance(normalized, list):
        raise ValueError("定位 JSON 缺少 boxes 数组。")
    repairs = []
    if (protocol == "nested" and len(normalized) == 4
            and all(type(value) in (int, float) for value in normalized)
            and tile.from_qwen(normalized) is not None):
        normalized = [normalized]
        repairs.append("flat_single_box")
    boxes, rejected = [], []
    candidates = normalized if protocol == "nested" else normalized[:top]
    for values in candidates:
        box = tile.from_qwen(values)
        if box is None:
            rejected.append(values)
        else:
            boxes.append(box)
            if len(boxes) == top:
                break
    result = {"boxes": boxes, "rejected_boxes": rejected,
              "detector_phrase": valid_phrase(payload.get("detector_phrase"))}
    if protocol == "nested":
        result["repairs"] = repairs
    return result


def parse_verdict(answer: str, allowed_ids: list[str]) -> dict:
    payload = parse_object(answer)
    verdict, evidence, ids = (payload.get(field) for field in ("verdict", "evidence", "card_ids"))
    if (verdict not in VERDICTS or not isinstance(evidence, str) or not evidence.strip()
            or not isinstance(ids, list) or any(not isinstance(key, str) for key in ids)):
        raise ValueError("复核 JSON 未满足判定、可见证据及引用字段要求。")
    return {"verdict": verdict, "evidence": evidence.strip(),
            "card_ids": list(dict.fromkeys(key for key in ids if key in allowed_ids)),
            "rejected_card_ids": list(dict.fromkeys(key for key in ids if key not in allowed_ids))}
