"""形态描述库：加载、校验与分组（方案 V1 §5；按 revise/003 修订）。

v2 结构（每个语义组）：
- ``main``：4 条，主评分用，组内必须描述同一种拓扑；
- ``heldout_paraphrase``：2 条，几何含义与 main 一致、只换说法，**Z3 只用它**；
- ``attribute_variation``：2 条，刻意改变圈数/紧密/长短/宽窄，只作稳健性诊断；
- ``compatible_groups``：该类图像可能同时合理匹配的其它组（多标签允许集合）；
- ``role``：目标/干扰角色，未确认前禁止计算 a/d。

硬规则（不满足即拒绝加载）：
- 描述不得含绝对亮度、位置、元信息、数字或运动词；
- ``dark`` 只允许出现在 ``dark_`` 类别（相对明暗是该结构的可见性本身）；
- 跨组不得出现重复描述。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MAIN_COUNT = 4
PARAPHRASE_COUNT = 2
ATTRIBUTE_COUNT = 2
ALLOWED_ROLES = {"target", "distractor", None}

# 绝对亮度：命中即拒绝。相对明暗（darker / darker than ...）不由这里拦，见 _check_text。
FORBIDDEN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("absolute_brightness", r"\bbright"),
    ("absolute_brightness", r"\bdim"),
    ("absolute_brightness", r"\bfaint"),
    ("absolute_brightness", r"\bdarken"),
    ("position", r"\bleft\b"),
    ("position", r"\bright\b"),
    ("position", r"\btop\b"),
    ("position", r"\bbottom\b"),
    ("position", r"\bupper\b"),
    ("position", r"\blower\b"),
    ("metadata", r"\bimage\b"),
    ("metadata", r"\bpixel"),
    ("metadata", r"\bbox\b"),
    ("metadata", r"\bfile\b"),
    ("motion", r"\brotat"),
    ("motion", r"\bspin"),
    ("motion", r"\bdrift"),
    ("motion", r"\bmov"),
)


class TextBankError(ValueError):
    """描述库不满足规范。"""


@dataclass(frozen=True)
class SemanticGroup:
    semantic_group_id: str
    name_zh: str
    definition_zh: str
    main: Tuple[str, ...]
    heldout_paraphrase: Tuple[str, ...]
    attribute_variation: Tuple[str, ...]
    compatible_groups: Tuple[str, ...] = ()
    role: Optional[str] = None

    def texts(self, purpose: str = "main") -> Tuple[str, ...]:
        if purpose == "main":
            return self.main
        if purpose in {"paraphrase", "heldout_paraphrase"}:
            return self.heldout_paraphrase
        if purpose in {"attribute", "attribute_variation"}:
            return self.attribute_variation
        raise TextBankError(f"未知用途: {purpose!r}")


@dataclass(frozen=True)
class TextBank:
    version: str
    language: str
    instruction: str
    groups: Tuple[SemanticGroup, ...]
    raw: Dict[str, object]

    def group_ids(self) -> List[str]:
        return [g.semantic_group_id for g in self.groups]

    def texts_by_purpose(self, purpose: str = "main") -> Dict[str, Tuple[str, ...]]:
        return {g.semantic_group_id: g.texts(purpose) for g in self.groups}

    def texts_for_z3(self) -> Dict[str, Tuple[str, ...]]:
        """Z3 只换说法、不换几何：必须使用 heldout_paraphrase。"""
        return self.texts_by_purpose("paraphrase")

    def all_texts(self) -> List[str]:
        out: List[str] = []
        for g in self.groups:
            out.extend(g.main)
            out.extend(g.heldout_paraphrase)
            out.extend(g.attribute_variation)
        return out

    def roles(self) -> Dict[str, Optional[str]]:
        return {g.semantic_group_id: g.role for g in self.groups}

    def compatible_map(self) -> Dict[str, Tuple[str, ...]]:
        return {g.semantic_group_id: g.compatible_groups for g in self.groups}

    def allowed_set(self, group_id: str) -> Tuple[str, ...]:
        """某类别图像的允许标签集合：自身 + 兼容组。"""
        g = next(x for x in self.groups if x.semantic_group_id == group_id)
        return tuple([group_id, *g.compatible_groups])

    def assert_roles_confirmed(self) -> None:
        """未确认目标/干扰角色前禁止计算 a/d（方案 V1 §2）。"""
        missing = [g.semantic_group_id for g in self.groups if g.role is None]
        if missing:
            raise TextBankError(f"以下语义组尚未确认目标/干扰角色，不能计算 a/d: {missing}")


def _check_text(text: str, group_id: str, where: str) -> List[str]:
    errors: List[str] = []
    if not isinstance(text, str) or not text.strip():
        return [f"{group_id}.{where}: 空描述"]
    if text != text.strip():
        errors.append(f"{group_id}.{where}: 首尾有空白")
    if re.search(r"\d", text):
        errors.append(f"{group_id}.{where}: 含数字")
    for kind, pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            errors.append(f"{group_id}.{where}: 命中禁用词[{kind}] {pattern}")
    if re.search(r"\bdark", text, flags=re.IGNORECASE) and not group_id.startswith("dark_"):
        errors.append(f"{group_id}.{where}: 非暗结构类别不得使用 dark")
    if not text.endswith("."):
        errors.append(f"{group_id}.{where}: 应以句号结尾")
    return errors


def load_text_bank(path: str | Path) -> TextBank:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    groups: List[SemanticGroup] = []
    for g in data.get("groups", []):
        groups.append(
            SemanticGroup(
                semantic_group_id=str(g["semantic_group_id"]),
                name_zh=str(g.get("name_zh", "")),
                definition_zh=str(g.get("definition_zh", "")),
                main=tuple(g.get("main", ())),
                heldout_paraphrase=tuple(g.get("heldout_paraphrase", ())),
                attribute_variation=tuple(g.get("attribute_variation", ())),
                compatible_groups=tuple(g.get("compatible_groups", ())),
                role=g.get("role"),
            )
        )
    bank = TextBank(
        version=str(data.get("version", "")),
        language=str(data.get("language", "")),
        instruction=str(data.get("instruction", "")),
        groups=tuple(groups),
        raw=data,
    )
    validate_text_bank(bank)
    return bank


def validate_text_bank(bank: TextBank) -> None:
    errors: List[str] = []
    if not bank.instruction.strip():
        errors.append("instruction 为空")
    elif not bank.instruction.strip().endswith("."):
        errors.append("instruction 应以句号结尾")
    if not bank.groups:
        errors.append("没有任何语义组")

    ids = {g.semantic_group_id for g in bank.groups}
    if len(ids) != len(bank.groups):
        errors.append("组 ID 存在重复")

    seen_text: Dict[str, str] = {}
    for g in bank.groups:
        gid = g.semantic_group_id
        if g.role not in ALLOWED_ROLES:
            errors.append(f"{gid}: role 非法 {g.role!r}")
        if not g.definition_zh.strip():
            errors.append(f"{gid}: 缺少 definition_zh")
        if len(g.main) != MAIN_COUNT:
            errors.append(f"{gid}: 主描述应为 {MAIN_COUNT} 条，实际 {len(g.main)}")
        if len(g.heldout_paraphrase) != PARAPHRASE_COUNT:
            errors.append(f"{gid}: 同义留出应为 {PARAPHRASE_COUNT} 条，实际 {len(g.heldout_paraphrase)}")
        if len(g.attribute_variation) != ATTRIBUTE_COUNT:
            errors.append(f"{gid}: 属性变体应为 {ATTRIBUTE_COUNT} 条，实际 {len(g.attribute_variation)}")

        for other in g.compatible_groups:
            if other == gid:
                errors.append(f"{gid}: compatible_groups 不应包含自身")
            elif other not in ids:
                errors.append(f"{gid}: compatible_groups 含未知组 {other!r}")

        for purpose, items in (
            ("main", g.main),
            ("paraphrase", g.heldout_paraphrase),
            ("attribute", g.attribute_variation),
        ):
            if len(set(items)) != len(items):
                errors.append(f"{gid}.{purpose}: 组内存在重复描述")
            for i, t in enumerate(items):
                errors.extend(_check_text(t, gid, f"{purpose}[{i}]"))

    for t in bank.all_texts():
        norm = t.strip().lower()
        if norm in seen_text:
            errors.append("跨组重复描述（内容相同）")
        seen_text[norm] = t.strip()

    if errors:
        raise TextBankError("描述库校验失败:\n- " + "\n- ".join(errors))

# ---------------------------------------------------------------------------
# 中文对照（仅供人工审查；实验编码仍用英文主库）
# ---------------------------------------------------------------------------

ZH_PURPOSES = ("main", "heldout_paraphrase", "attribute_variation")
_EN_PURPOSE = {"main": "main", "heldout_paraphrase": "paraphrase", "attribute_variation": "attribute"}


@dataclass(frozen=True)
class ZhTranslations:
    version: str
    groups: Dict[str, Dict[str, Tuple[str, ...]]]


def load_zh_translations(path: str | Path) -> ZhTranslations:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    groups: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for g in data.get("groups", []):
        groups[str(g["semantic_group_id"])] = {
            p: tuple(g.get(p, ())) for p in ZH_PURPOSES
        }
    return ZhTranslations(version=str(data.get("version", "")), groups=groups)


def validate_zh_alignment(bank: TextBank, zh: ZhTranslations) -> None:
    """中文译文必须与英文逐组、逐条对齐；不对齐即拒绝使用。"""
    errors: List[str] = []
    en_ids = set(bank.group_ids())
    zh_ids = set(zh.groups)
    for gid in sorted(en_ids - zh_ids):
        errors.append(f"{gid}: 缺少中文译文组")
    for gid in sorted(zh_ids - en_ids):
        errors.append(f"{gid}: 中文译文存在但英文主库没有该组")

    for g in bank.groups:
        gid = g.semantic_group_id
        if gid not in zh.groups:
            continue
        for zh_purpose in ZH_PURPOSES:
            en_items = g.texts(_EN_PURPOSE[zh_purpose])
            zh_items = zh.groups[gid][zh_purpose]
            if len(en_items) != len(zh_items):
                errors.append(
                    f"{gid}.{zh_purpose}: 英文 {len(en_items)} 条 vs 中文 {len(zh_items)} 条"
                )
            for i, t in enumerate(zh_items):
                if not t.strip():
                    errors.append(f"{gid}.{zh_purpose}[{i}]: 中文为空")

    if errors:
        raise TextBankError("中文对照校验失败:\n- " + "\n- ".join(errors))
